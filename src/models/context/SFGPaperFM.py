"""ReChorus port of the asymmetric SFG FM decoder (GE4Rec)."""

import torch

from models.context.SFG import SFGFMCTR


def asymmetric_fm(generated, raw):
	# Each raw target j interacts with generated sources i < j.
	source_prefix = generated.cumsum(dim=-2)[..., :-1, :]
	return (source_prefix * raw[..., 1:, :]).sum(dim=(-2, -1))


class SFGPaperFMCTR(SFGFMCTR):
	def forward(self, feed_dict):
		raw, linear_value = self._get_embeddings_FM(feed_dict)
		generated = self.sfg_generator(raw)
		logits = linear_value + asymmetric_fm(generated, raw)
		return {'prediction': logits.reshape(-1).sigmoid(), 'label': feed_dict['label'].reshape(-1)}
