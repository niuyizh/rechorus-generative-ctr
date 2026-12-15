# -*- coding: UTF-8 -*-

"""Supervised Feature Generation models for CTR prediction.

This file implements the feature-generation paradigm from:
    From Feature Interaction to Feature Generation: A Generative Paradigm of
    CTR Prediction Models, Yin et al., ICML 2025.

The generator is inserted after the raw field embeddings and before an existing
CTR backbone. The final click label still supervises the whole network through
ReChorus' standard CTRRunner/BCE pipeline.
"""

import torch
import torch.nn as nn

from models.BaseContextModel import ContextCTRModel, ContextModel
from models.context.FM import FMBase
from models.context.WideDeep import WideDeepBase
from models.context.DCNv2 import DCNv2Base
from utils.layers import MLP_Block


class SFGGenerator(nn.Module):
	"""Generate field embeddings from raw field embeddings."""

	def __init__(self, field_num, emb_size, activation='relu', gamma=1.0,
				 concat=True, residual=False, batch_norm=False, layers=0,
				 dropout=0.0, exclude_self=False):
		super().__init__()
		self.field_num = field_num
		self.emb_size = emb_size
		self.concat = concat
		self.residual = residual
		self.gamma = gamma
		self.exclude_self = exclude_self
		flat_size = field_num * emb_size

		if concat:
			if layers > 0:
				hidden_units = [flat_size] * layers
				self.generator = MLP_Block(
					flat_size, hidden_units, hidden_activations='ReLU',
					batch_norm=True, norm_before_activation=True,
					dropout_rates=dropout, output_dim=flat_size
				)
			else:
				self.generator = nn.Linear(flat_size, flat_size, bias=False)
			self.register_buffer('exclude_mask', self._make_exclude_mask(field_num, emb_size), persistent=False)
		else:
			self.generator = nn.Parameter(torch.empty(field_num, emb_size, emb_size))
			nn.init.xavier_normal_(self.generator)

		self.batch_norm = nn.BatchNorm1d(flat_size) if batch_norm else None
		self.nonlinear = self._get_activation(activation)

	def _make_exclude_mask(self, field_num, emb_size):
		idx = torch.arange(field_num * emb_size)
		row_field = idx // emb_size
		col_field = idx // emb_size
		return row_field.unsqueeze(1) != col_field.unsqueeze(0)

	def _get_activation(self, activation):
		activation = activation.lower()
		if activation == 'relu':
			return nn.ReLU()
		if activation == 'tanh':
			return nn.Tanh()
		if activation == 'sigmoid':
			return nn.Sigmoid()
		if activation == 'prelu':
			return nn.PReLU()
		if activation == 'elu':
			return nn.ELU()
		if activation == 'silu':
			return nn.SiLU()
		if activation == 'linear':
			return nn.Identity()
		raise ValueError('Undefined SFG activation: {}'.format(activation))

	def forward(self, feature_emb):
		origin_shape = feature_emb.shape
		flat_emb = feature_emb.reshape(-1, self.field_num, self.emb_size)

		if self.concat:
			flat_input = flat_emb.flatten(start_dim=1)
			if isinstance(self.generator, nn.Linear) and self.exclude_self:
				weight = self.generator.weight * self.exclude_mask.to(flat_input.device)
				generated = flat_input.matmul(weight.t())
			else:
				generated = self.generator(flat_input)
			if self.batch_norm is not None:
				generated = self.batch_norm(generated)
			generated = generated.reshape_as(flat_emb)
		else:
			generated = torch.einsum('bfd,fde->bfe', flat_emb, self.generator)
			if self.batch_norm is not None:
				generated = self.batch_norm(generated.flatten(start_dim=1)).reshape_as(flat_emb)

		generated = self.nonlinear(generated) * self.gamma
		if self.residual:
			generated = generated + flat_emb
		return generated.reshape(origin_shape)


class SFGBase(object):
	@staticmethod
	def parse_model_args_SFG(parser):
		parser.add_argument('--sfg_activation', type=str, default='relu',
							help='Activation for generated embeddings.')
		parser.add_argument('--sfg_gamma', type=float, default=1.0,
							help='Scaling factor for generated embeddings.')
		parser.add_argument('--sfg_concat', type=int, default=1,
							help='Whether to generate each field from concatenated embeddings.')
		parser.add_argument('--sfg_residual', type=int, default=0,
							help='Whether to add raw embeddings to generated embeddings.')
		parser.add_argument('--sfg_batch_norm', type=int, default=0,
							help='Whether to apply batch normalization in the generator.')
		parser.add_argument('--sfg_layers', type=int, default=0,
							help='Number of hidden generator layers before projection.')
		parser.add_argument('--sfg_exclude_self', type=int, default=0,
							help='Whether a field excludes its own embedding block during generation.')
		return parser

	def _define_params_SFG(self):
		self.sfg_generator = SFGGenerator(
			field_num=len(self.context_features),
			emb_size=self.vec_size,
			activation=self.sfg_activation,
			gamma=self.sfg_gamma,
			concat=bool(self.sfg_concat),
			residual=bool(self.sfg_residual),
			batch_norm=bool(self.sfg_batch_norm),
			layers=self.sfg_layers,
			dropout=self.dropout,
			exclude_self=bool(self.sfg_exclude_self),
		)

	def _define_sfg_args(self, args):
		self.sfg_activation = args.sfg_activation
		self.sfg_gamma = args.sfg_gamma
		self.sfg_concat = args.sfg_concat
		self.sfg_residual = args.sfg_residual
		self.sfg_batch_norm = args.sfg_batch_norm
		self.sfg_layers = args.sfg_layers
		self.sfg_exclude_self = args.sfg_exclude_self

	def _embed_context_fields(self, feed_dict):
		item_ids = feed_dict['item_id']
		_, item_num = item_ids.shape
		context_vectors = [
			self.context_embedding[f](feed_dict[f]) if f.endswith('_c') or f.endswith('_id')
			else self.context_embedding[f](feed_dict[f].float().unsqueeze(-1))
			for f in self.context_features
		]
		context_vectors = torch.stack([
			v if len(v.shape) == 3 else v.unsqueeze(dim=-2).repeat(1, item_num, 1)
			for v in context_vectors
		], dim=-2)
		return context_vectors

	def _generate_context_fields(self, feed_dict):
		return self.sfg_generator(self._embed_context_fields(feed_dict))


class UtilitySFGGenerator(nn.Module):
	"""Blend raw and generated field embeddings with a lightweight gate."""

	def __init__(self, field_num, emb_size, base_generator, hidden_size=32):
		super().__init__()
		self.field_num = field_num
		self.emb_size = emb_size
		self.base_generator = base_generator
		self.gate = nn.Sequential(
			nn.Linear(emb_size * 2, hidden_size),
			nn.ReLU(),
			nn.Linear(hidden_size, 1),
			nn.Sigmoid(),
		)

	def forward(self, raw_emb):
		generated = self.base_generator(raw_emb)
		gate_input = torch.cat([raw_emb, generated], dim=-1)
		alpha = self.gate(gate_input)
		final_emb = (1.0 - alpha) * raw_emb + alpha * generated
		return final_emb


class UtilitySFGBase(SFGBase):
	@staticmethod
	def parse_model_args_UtilitySFG(parser):
		parser = SFGBase.parse_model_args_SFG(parser)
		parser.add_argument('--utility_gate_hidden', type=int, default=32,
							help='Hidden size of the utility-aware field gate.')
		return parser

	def _define_utility_sfg_args(self, args):
		self._define_sfg_args(args)
		self.utility_gate_hidden = args.utility_gate_hidden

	def _define_params_UtilitySFG(self):
		base_generator = SFGGenerator(
			field_num=len(self.context_features),
			emb_size=self.vec_size,
			activation=self.sfg_activation,
			gamma=self.sfg_gamma,
			concat=bool(self.sfg_concat),
			residual=bool(self.sfg_residual),
			batch_norm=bool(self.sfg_batch_norm),
			layers=self.sfg_layers,
			dropout=self.dropout,
			exclude_self=bool(self.sfg_exclude_self),
		)
		self.sfg_generator = UtilitySFGGenerator(
			field_num=len(self.context_features),
			emb_size=self.vec_size,
			base_generator=base_generator,
			hidden_size=self.utility_gate_hidden,
		)


class SFGFMBase(SFGBase, FMBase):
	def _define_init(self, args, corpus):
		self.vec_size = args.emb_size
		self._define_sfg_args(args)
		self._define_params_FM()
		self._define_params_SFG()
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		fm_vectors = self._generate_context_fields(feed_dict)
		_, linear_value = self._get_embeddings_FM(feed_dict)
		fm_vectors = 0.5 * (fm_vectors.sum(dim=-2).pow(2) - fm_vectors.pow(2).sum(dim=-2))
		predictions = linear_value + fm_vectors.sum(dim=-1)
		return {'prediction': predictions}


class SFGFMCTR(ContextCTRModel, SFGFMBase):
	reader, runner = 'ContextReader', 'CTRRunner'
	extra_log_args = [
		'emb_size', 'loss_n', 'sfg_activation', 'sfg_gamma',
		'sfg_concat', 'sfg_residual', 'sfg_layers'
	]

	@staticmethod
	def parse_model_args(parser):
		parser = FMBase.parse_model_args_FM(parser)
		parser = SFGBase.parse_model_args_SFG(parser)
		return ContextCTRModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		ContextCTRModel.__init__(self, args, corpus)
		self._define_init(args, corpus)

	def forward(self, feed_dict):
		out_dict = SFGFMBase.forward(self, feed_dict)
		out_dict['prediction'] = out_dict['prediction'].view(-1).sigmoid()
		out_dict['label'] = feed_dict['label'].view(-1)
		return out_dict


class SFGFMTopK(ContextModel, SFGFMBase):
	reader, runner = 'ContextReader', 'BaseRunner'
	extra_log_args = SFGFMCTR.extra_log_args

	@staticmethod
	def parse_model_args(parser):
		parser = FMBase.parse_model_args_FM(parser)
		parser = SFGBase.parse_model_args_SFG(parser)
		return ContextModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		ContextModel.__init__(self, args, corpus)
		self._define_init(args, corpus)

	def forward(self, feed_dict):
		return SFGFMBase.forward(self, feed_dict)


class SFGDeepFMBase(SFGFMBase):
	def _define_init(self, args, corpus):
		self.vec_size = args.emb_size
		self.layers = eval(args.layers)
		self._define_sfg_args(args)
		self._define_params_FM()
		self._define_params_SFG()
		pre_size = len(self.context_features) * self.vec_size
		self.deep_layers = MLP_Block(
			pre_size, self.layers, hidden_activations='ReLU',
			batch_norm=False, dropout_rates=self.dropout, output_dim=1
		)
		self.apply(self.init_weights)

	def forward(self, feed_dict):
		context_vectors = self._generate_context_fields(feed_dict)
		_, linear_vectors = self._get_embeddings_FM(feed_dict)
		fm_vectors = 0.5 * (context_vectors.sum(dim=-2).pow(2) - context_vectors.pow(2).sum(dim=-2))
		fm_prediction = fm_vectors.sum(dim=-1) + linear_vectors
		deep_prediction = self.deep_layers(context_vectors.flatten(start_dim=-2)).squeeze(dim=-1)
		return {'prediction': fm_prediction + deep_prediction}


class SFGDeepFMCTR(ContextCTRModel, SFGDeepFMBase):
	reader, runner = 'ContextReader', 'CTRRunner'
	extra_log_args = [
		'emb_size', 'layers', 'loss_n', 'sfg_activation',
		'sfg_gamma', 'sfg_concat', 'sfg_residual', 'sfg_layers'
	]

	@staticmethod
	def parse_model_args(parser):
		parser = WideDeepBase.parse_model_args_WD(parser)
		parser = SFGBase.parse_model_args_SFG(parser)
		return ContextCTRModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		ContextCTRModel.__init__(self, args, corpus)
		self._define_init(args, corpus)

	def forward(self, feed_dict):
		out_dict = SFGDeepFMBase.forward(self, feed_dict)
		out_dict['prediction'] = out_dict['prediction'].view(-1).sigmoid()
		out_dict['label'] = feed_dict['label'].view(-1)
		return out_dict


class SFGDeepFMTopK(ContextModel, SFGDeepFMBase):
	reader, runner = 'ContextReader', 'BaseRunner'
	extra_log_args = SFGDeepFMCTR.extra_log_args

	@staticmethod
	def parse_model_args(parser):
		parser = WideDeepBase.parse_model_args_WD(parser)
		parser = SFGBase.parse_model_args_SFG(parser)
		return ContextModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		ContextModel.__init__(self, args, corpus)
		self._define_init(args, corpus)

	def forward(self, feed_dict):
		return SFGDeepFMBase.forward(self, feed_dict)


class SFGDCNv2Base(SFGBase, DCNv2Base):
	def _define_init(self, args, corpus):
		DCNv2Base._define_init(self, args, corpus)
		self._define_sfg_args(args)
		self._define_params_SFG()
		self.sfg_generator.apply(self.init_weights)

	def forward(self, feed_dict):
		context_vectors = self._generate_context_fields(feed_dict)
		context_emb = context_vectors.flatten(start_dim=-2)

		if self.mixed:
			cross_output = self.cross_net_mix(context_emb)
		else:
			cross_output = self.cross_net_2(context_emb)
		batch_size, item_num, output_emb = cross_output.shape

		if self.structure == 'parallel':
			deep_output = context_emb.view(-1, output_emb)
			deep_output = self.deep_layers(deep_output).view(batch_size, item_num, self.layers[-1])
			output = self.predict_layer(torch.cat([cross_output, deep_output], dim=-1))
		elif self.structure == 'stacked':
			deep_output = cross_output.view(-1, output_emb)
			deep_output = self.deep_layers(deep_output).view(batch_size, item_num, self.layers[-1])
			output = self.predict_layer(deep_output)
		else:
			raise ValueError('Undefined DCNv2 structure: {}'.format(self.structure))

		return {'prediction': output.squeeze(dim=-1)}


class SFGDCNv2CTR(ContextCTRModel, SFGDCNv2Base):
	reader, runner = 'ContextReader', 'CTRRunner'
	extra_log_args = [
		'emb_size', 'loss_n', 'cross_layer_num', 'mixed',
		'structure', 'sfg_activation', 'sfg_gamma',
		'sfg_concat', 'sfg_residual', 'sfg_layers'
	]

	@staticmethod
	def parse_model_args(parser):
		parser = DCNv2Base.parse_model_args_DCNv2Base(parser)
		parser = SFGBase.parse_model_args_SFG(parser)
		return ContextCTRModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		ContextCTRModel.__init__(self, args, corpus)
		self._define_init(args, corpus)

	def forward(self, feed_dict):
		out_dict = SFGDCNv2Base.forward(self, feed_dict)
		out_dict['prediction'] = out_dict['prediction'].view(-1).sigmoid()
		out_dict['label'] = feed_dict['label'].view(-1)
		return out_dict

	def loss(self, out_dict: dict):
		loss = ContextCTRModel.loss(self, out_dict)
		if not self.mixed:
			return loss + self.reg_weight * DCNv2Base.l2_reg(self, self.cross_layer_w2)
		return loss


class SFGDCNv2TopK(ContextModel, SFGDCNv2Base):
	reader, runner = 'ContextReader', 'BaseRunner'
	extra_log_args = SFGDCNv2CTR.extra_log_args

	@staticmethod
	def parse_model_args(parser):
		parser = DCNv2Base.parse_model_args_DCNv2Base(parser)
		parser = SFGBase.parse_model_args_SFG(parser)
		return ContextModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		ContextModel.__init__(self, args, corpus)
		self._define_init(args, corpus)

	def forward(self, feed_dict):
		return SFGDCNv2Base.forward(self, feed_dict)

	def loss(self, out_dict: dict):
		loss = ContextModel.loss(self, out_dict)
		if not self.mixed:
			return loss + self.reg_weight * DCNv2Base.l2_reg(self, self.cross_layer_w2)
		return loss


class UtilitySFGFMBase(UtilitySFGBase, SFGFMBase):
	def _define_init(self, args, corpus):
		self.vec_size = args.emb_size
		self._define_utility_sfg_args(args)
		self._define_params_FM()
		self._define_params_UtilitySFG()
		self.apply(self.init_weights)


class UtilitySFGFMCTR(ContextCTRModel, UtilitySFGFMBase):
	reader, runner = 'ContextReader', 'CTRRunner'
	extra_log_args = SFGFMCTR.extra_log_args + ['utility_gate_hidden']

	@staticmethod
	def parse_model_args(parser):
		parser = FMBase.parse_model_args_FM(parser)
		parser = UtilitySFGBase.parse_model_args_UtilitySFG(parser)
		return ContextCTRModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		ContextCTRModel.__init__(self, args, corpus)
		self._define_init(args, corpus)

	def forward(self, feed_dict):
		out_dict = SFGFMBase.forward(self, feed_dict)
		out_dict['prediction'] = out_dict['prediction'].view(-1).sigmoid()
		out_dict['label'] = feed_dict['label'].view(-1)
		return out_dict


class UtilitySFGDeepFMBase(UtilitySFGBase, SFGDeepFMBase):
	def _define_init(self, args, corpus):
		self.vec_size = args.emb_size
		self.layers = eval(args.layers)
		self._define_utility_sfg_args(args)
		self._define_params_FM()
		self._define_params_UtilitySFG()
		pre_size = len(self.context_features) * self.vec_size
		self.deep_layers = MLP_Block(
			pre_size, self.layers, hidden_activations='ReLU',
			batch_norm=False, dropout_rates=self.dropout, output_dim=1
		)
		self.apply(self.init_weights)


class UtilitySFGDeepFMCTR(ContextCTRModel, UtilitySFGDeepFMBase):
	reader, runner = 'ContextReader', 'CTRRunner'
	extra_log_args = SFGDeepFMCTR.extra_log_args + ['utility_gate_hidden']

	@staticmethod
	def parse_model_args(parser):
		parser = WideDeepBase.parse_model_args_WD(parser)
		parser = UtilitySFGBase.parse_model_args_UtilitySFG(parser)
		return ContextCTRModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		ContextCTRModel.__init__(self, args, corpus)
		self._define_init(args, corpus)

	def forward(self, feed_dict):
		out_dict = SFGDeepFMBase.forward(self, feed_dict)
		out_dict['prediction'] = out_dict['prediction'].view(-1).sigmoid()
		out_dict['label'] = feed_dict['label'].view(-1)
		return out_dict


class UtilitySFGDCNv2Base(UtilitySFGBase, SFGDCNv2Base):
	def _define_init(self, args, corpus):
		DCNv2Base._define_init(self, args, corpus)
		self._define_utility_sfg_args(args)
		self._define_params_UtilitySFG()
		self.sfg_generator.apply(self.init_weights)


class UtilitySFGDCNv2CTR(ContextCTRModel, UtilitySFGDCNv2Base):
	reader, runner = 'ContextReader', 'CTRRunner'
	extra_log_args = SFGDCNv2CTR.extra_log_args + ['utility_gate_hidden']

	@staticmethod
	def parse_model_args(parser):
		parser = DCNv2Base.parse_model_args_DCNv2Base(parser)
		parser = UtilitySFGBase.parse_model_args_UtilitySFG(parser)
		return ContextCTRModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		ContextCTRModel.__init__(self, args, corpus)
		self._define_init(args, corpus)

	def forward(self, feed_dict):
		out_dict = SFGDCNv2Base.forward(self, feed_dict)
		out_dict['prediction'] = out_dict['prediction'].view(-1).sigmoid()
		out_dict['label'] = feed_dict['label'].view(-1)
		return out_dict

	def loss(self, out_dict: dict):
		loss = ContextCTRModel.loss(self, out_dict)
		if not self.mixed:
			return loss + self.reg_weight * DCNv2Base.l2_reg(self, self.cross_layer_w2)
		return loss
