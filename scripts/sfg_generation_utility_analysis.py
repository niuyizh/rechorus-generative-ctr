#!/usr/bin/env python3
"""Evaluate field-level SFG utility and representation redundancy.

This script uses trained SFG checkpoints. For each batch it evaluates the full
SFG model and all single-field generation-disabled variants, then writes CSV
outputs under results/sfg_analysis/.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn import metrics as sk_metrics
from torch.utils.data import DataLoader
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from models.context.SFG import SFGDCNv2CTR, SFGDeepFMCTR, SFGFMCTR  # noqa: E402
from utils import utils  # noqa: E402


MODEL_CLASSES = {
    "SFGFM": SFGFMCTR,
    "SFGDeepFM": SFGDeepFMCTR,
    "SFGDCNv2": SFGDCNv2CTR,
}


def model_config(dataset: str, model: str) -> dict:
    base = {
        "model_name": model,
        "model_mode": "CTR",
        "dataset": dataset,
        "path": "../data/",
        "num_neg": 0,
        "dropout": 0.0,
        "test_all": 0,
        "loss_n": "BCE",
        "emb_size": 64,
        "sfg_activation": "relu",
        "sfg_gamma": 1.0,
        "sfg_concat": 1,
        "sfg_residual": 0,
        "sfg_batch_norm": 0,
        "sfg_layers": 0,
        "sfg_exclude_self": 0,
    }
    if dataset == "ML_1MCTR":
        base.update({"lr": 0.001, "l2": 0.0001})
        if model == "SFGDeepFM":
            base.update({"dropout": 0.2, "layers": "[512,128]"})
        if model == "SFGDCNv2":
            base.update(
                {
                    "layers": "[256,256,256]",
                    "cross_layer_num": 3,
                    "mixed": 0,
                    "structure": "parallel",
                    "low_rank": 64,
                    "expert_num": 1,
                    "reg_weight": 2.0,
                }
            )
    elif dataset == "MINDCTR":
        base.update({"lr": 0.0005, "l2": 0.0})
        if model == "SFGDeepFM":
            base.update({"dropout": 0.2, "layers": "[512,64]"})
        if model == "SFGDCNv2":
            base.update(
                {
                    "lr": 0.002,
                    "layers": "[256,256,256]",
                    "cross_layer_num": 3,
                    "mixed": 1,
                    "structure": "stacked",
                    "low_rank": 64,
                    "expert_num": 2,
                    "reg_weight": 2.0,
                }
            )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    if model == "SFGFM":
        base.setdefault("layers", "[64]")
        base.setdefault("cross_layer_num", 3)
        base.setdefault("mixed", 0)
        base.setdefault("structure", "parallel")
        base.setdefault("low_rank", 64)
        base.setdefault("expert_num", 1)
        base.setdefault("reg_weight", 2.0)
    if model == "SFGDeepFM":
        base.setdefault("cross_layer_num", 3)
        base.setdefault("mixed", 0)
        base.setdefault("structure", "parallel")
        base.setdefault("low_rank", 64)
        base.setdefault("expert_num", 1)
        base.setdefault("reg_weight", 2.0)
    return base


def checkpoint_path(dataset: str, model: str, seed: int, cfg: dict) -> Path:
    if model == "SFGFM":
        extra = [
            "emb_size",
            "loss_n",
            "sfg_activation",
            "sfg_gamma",
            "sfg_concat",
            "sfg_residual",
            "sfg_layers",
        ]
    elif model == "SFGDeepFM":
        extra = [
            "emb_size",
            "layers",
            "loss_n",
            "sfg_activation",
            "sfg_gamma",
            "sfg_concat",
            "sfg_residual",
            "sfg_layers",
        ]
    elif model == "SFGDCNv2":
        extra = [
            "emb_size",
            "loss_n",
            "cross_layer_num",
            "mixed",
            "structure",
            "sfg_activation",
            "sfg_gamma",
            "sfg_concat",
            "sfg_residual",
            "sfg_layers",
        ]
    else:
        raise ValueError(model)
    parts = [model + "CTR", f"{dataset}_context101", str(seed)]
    for key in ["lr", "l2"] + extra:
        parts.append(f"{key}={cfg[key]}")
    name = "__".join(parts).replace(" ", "__") + ".pt"
    return ROOT / "model" / (model + "CTR") / name


def make_args(dataset: str, model: str, seed: int, device: torch.device, batch_size: int) -> SimpleNamespace:
    cfg = model_config(dataset, model)
    ckpt = checkpoint_path(dataset, model, seed, cfg)
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    args = {
        **cfg,
        "random_seed": seed,
        "device": device,
        "model_path": str(ckpt),
        "buffer": 0,
        "batch_size": batch_size,
        "eval_batch_size": batch_size,
        "num_workers": 0,
        "pin_memory": 0,
    }
    return SimpleNamespace(**args)


def load_model(dataset: str, model: str, seed: int, device: torch.device, batch_size: int):
    args = make_args(dataset, model, seed, device, batch_size)
    corpus_path = ROOT / "data" / dataset / "ContextReader_context101.pkl"
    with corpus_path.open("rb") as f:
        corpus = pickle.load(f)
    model_cls = MODEL_CLASSES[model]
    net = model_cls(args, corpus).to(device)
    state = torch.load(args.model_path, map_location=device)
    net.load_state_dict(state)
    net.eval()
    net.phase = "eval"
    return args, corpus, net


def score_from_context(model, feed_dict: dict, context_vectors: torch.Tensor, return_backbone: bool = False):
    if isinstance(model, SFGFMCTR):
        _, linear_value = model._get_embeddings_FM(feed_dict)
        fm_vectors = 0.5 * (
            context_vectors.sum(dim=-2).pow(2) - context_vectors.pow(2).sum(dim=-2)
        )
        logits = linear_value + fm_vectors.sum(dim=-1)
        backbone = fm_vectors
    elif isinstance(model, SFGDeepFMCTR):
        _, linear_value = model._get_embeddings_FM(feed_dict)
        fm_vectors = 0.5 * (
            context_vectors.sum(dim=-2).pow(2) - context_vectors.pow(2).sum(dim=-2)
        )
        fm_prediction = fm_vectors.sum(dim=-1) + linear_value
        deep_input = context_vectors.flatten(start_dim=-2)
        deep_prediction = model.deep_layers(deep_input).squeeze(dim=-1)
        logits = fm_prediction + deep_prediction
        backbone = deep_input
    elif isinstance(model, SFGDCNv2CTR):
        context_emb = context_vectors.flatten(start_dim=-2)
        if model.mixed:
            cross_output = model.cross_net_mix(context_emb)
        else:
            cross_output = model.cross_net_2(context_emb)
        batch_size, item_num, output_emb = cross_output.shape
        if model.structure == "parallel":
            deep_output = context_emb.view(-1, output_emb)
            deep_output = model.deep_layers(deep_output).view(
                batch_size, item_num, model.layers[-1]
            )
            output = model.predict_layer(torch.cat([cross_output, deep_output], dim=-1))
            backbone = torch.cat([cross_output, deep_output], dim=-1)
        elif model.structure == "stacked":
            deep_output = cross_output.view(-1, output_emb)
            deep_output = model.deep_layers(deep_output).view(
                batch_size, item_num, model.layers[-1]
            )
            output = model.predict_layer(deep_output)
            backbone = deep_output
        else:
            raise ValueError(f"Undefined DCNv2 structure: {model.structure}")
        logits = output.squeeze(dim=-1)
    else:
        raise TypeError(type(model))
    pred = logits.view(-1).sigmoid()
    if return_backbone:
        return pred, backbone.reshape(backbone.shape[0] * backbone.shape[1], -1)
    return pred


def safe_metrics(pred: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    pred = pred.astype(np.float64)
    labels = labels.astype(np.float64)
    auc = sk_metrics.roc_auc_score(labels, pred)
    clipped = np.clip(pred, 1e-7, 1 - 1e-7)
    logloss = -(np.log(clipped) * labels + np.log(1 - clipped) * (1 - labels)).mean()
    return float(auc), float(logloss)


def cosine_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    mask = denom > 1e-12
    if not np.any(mask):
        return float("nan"), float("nan")
    cos = (a[mask] * b[mask]).sum(axis=1) / denom[mask]
    return float(np.mean(cos)), float(np.std(cos))


def pearson_flat(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    if af.std() < 1e-12 or bf.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(af, bf)[0, 1])


def effective_rank(x: np.ndarray, max_rows: int) -> tuple[float, str]:
    if x.shape[0] > max_rows:
        x = x[:max_rows]
    x = x.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(x, compute_uv=False)
    total = singular_values.sum()
    if total <= 1e-12:
        return 0.0, ""
    p = singular_values / total
    erank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    top = ",".join(f"{v:.6g}" for v in singular_values[:10])
    return erank, top


def append_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def existing_keys(path: Path, key_fields: list[str]) -> set[tuple[str, ...]]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {tuple(row[k] for k in key_fields) for row in reader}


def run_one(args, dataset: str, model_name: str, seed: int) -> None:
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    _, corpus, model = load_model(dataset, model_name, seed, device, args.batch_size)
    fields = model.context_features
    test_data = model.__class__.Dataset(model, corpus, "test")
    dl = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=test_data.collate_batch,
        pin_memory=False,
    )

    pred_store: dict[str, list[np.ndarray]] = defaultdict(list)
    labels_store: list[np.ndarray] = []
    repr_raw: list[np.ndarray] = []
    repr_gen: list[np.ndarray] = []
    repr_backbone: list[np.ndarray] = []
    repr_seen = 0

    desc = f"{dataset}/{model_name}/seed{seed}"
    with torch.no_grad():
        for batch in tqdm(dl, ncols=100, mininterval=1, desc=desc):
            batch = utils.batch_to_gpu(batch, device)
            raw = model._embed_context_fields(batch)
            gen = model.sfg_generator(raw)

            full_pred, backbone = score_from_context(model, batch, gen, return_backbone=True)
            pred_store["__full_sfg__"].append(full_pred.detach().cpu().numpy().astype(np.float32))
            labels_store.append(batch["label"].view(-1).detach().cpu().numpy().astype(np.float32))

            for field_idx, field_name in enumerate(fields):
                mixed = gen.clone()
                mixed[:, :, field_idx, :] = raw[:, :, field_idx, :]
                pred = score_from_context(model, batch, mixed)
                pred_store[field_name].append(pred.detach().cpu().numpy().astype(np.float32))

            if repr_seen < args.repr_max_samples:
                take = min(args.repr_max_samples - repr_seen, raw.shape[0] * raw.shape[1])
                raw_flat = raw.reshape(raw.shape[0] * raw.shape[1], raw.shape[2], raw.shape[3])[:take]
                gen_flat = gen.reshape(gen.shape[0] * gen.shape[1], gen.shape[2], gen.shape[3])[:take]
                repr_raw.append(raw_flat.detach().cpu().numpy().astype(np.float32))
                repr_gen.append(gen_flat.detach().cpu().numpy().astype(np.float32))
                repr_backbone.append(backbone[:take].detach().cpu().numpy().astype(np.float32))
                repr_seen += take

    labels = np.concatenate(labels_store)
    full_pred = np.concatenate(pred_store["__full_sfg__"])
    full_auc, full_logloss = safe_metrics(full_pred, labels)
    ablation_rows = [
        {
            "dataset": dataset,
            "model": model_name,
            "seed": seed,
            "field": "__full_sfg__",
            "field_index": -1,
            "test_auc": f"{full_auc:.8f}",
            "test_logloss": f"{full_logloss:.8f}",
            "disabled_minus_full_auc": "0.00000000",
            "full_minus_disabled_auc": "0.00000000",
            "disabled_minus_full_logloss": "0.00000000",
            "n_samples": len(labels),
        }
    ]
    for field_idx, field_name in enumerate(fields):
        pred = np.concatenate(pred_store[field_name])
        auc, logloss = safe_metrics(pred, labels)
        ablation_rows.append(
            {
                "dataset": dataset,
                "model": model_name,
                "seed": seed,
                "field": field_name,
                "field_index": field_idx,
                "test_auc": f"{auc:.8f}",
                "test_logloss": f"{logloss:.8f}",
                "disabled_minus_full_auc": f"{auc - full_auc:.8f}",
                "full_minus_disabled_auc": f"{full_auc - auc:.8f}",
                "disabled_minus_full_logloss": f"{logloss - full_logloss:.8f}",
                "n_samples": len(labels),
            }
        )

    append_csv(
        args.out_dir / "field_generation_ablation.csv",
        ablation_rows,
        [
            "dataset",
            "model",
            "seed",
            "field",
            "field_index",
            "test_auc",
            "test_logloss",
            "disabled_minus_full_auc",
            "full_minus_disabled_auc",
            "disabled_minus_full_logloss",
            "n_samples",
        ],
    )

    raw_arr = np.concatenate(repr_raw, axis=0)
    gen_arr = np.concatenate(repr_gen, axis=0)
    backbone_arr = np.concatenate(repr_backbone, axis=0)
    repr_rows = []

    raw_all = raw_arr.reshape(raw_arr.shape[0], -1)
    gen_all = gen_arr.reshape(gen_arr.shape[0], -1)
    cos_mean, cos_std = cosine_stats(raw_all, gen_all)
    raw_erank, raw_sing = effective_rank(raw_all, args.svd_max_samples)
    gen_erank, gen_sing = effective_rank(gen_all, args.svd_max_samples)
    back_erank, back_sing = effective_rank(backbone_arr, args.svd_max_samples)
    repr_rows.append(
        {
            "dataset": dataset,
            "model": model_name,
            "seed": seed,
            "scope": "all_fields",
            "field": "__all__",
            "raw_generated_cosine_mean": f"{cos_mean:.8f}",
            "raw_generated_cosine_std": f"{cos_std:.8f}",
            "raw_generated_pearson": f"{pearson_flat(raw_all, gen_all):.8f}",
            "raw_effective_rank": f"{raw_erank:.8f}",
            "generated_effective_rank": f"{gen_erank:.8f}",
            "backbone_effective_rank": f"{back_erank:.8f}",
            "raw_top_singular_values": raw_sing,
            "generated_top_singular_values": gen_sing,
            "backbone_top_singular_values": back_sing,
            "n_samples": raw_arr.shape[0],
        }
    )
    for field_idx, field_name in enumerate(fields):
        raw_field = raw_arr[:, field_idx, :]
        gen_field = gen_arr[:, field_idx, :]
        cos_mean, cos_std = cosine_stats(raw_field, gen_field)
        raw_erank, raw_sing = effective_rank(raw_field, args.svd_max_samples)
        gen_erank, gen_sing = effective_rank(gen_field, args.svd_max_samples)
        repr_rows.append(
            {
                "dataset": dataset,
                "model": model_name,
                "seed": seed,
                "scope": "field",
                "field": field_name,
                "raw_generated_cosine_mean": f"{cos_mean:.8f}",
                "raw_generated_cosine_std": f"{cos_std:.8f}",
                "raw_generated_pearson": f"{pearson_flat(raw_field, gen_field):.8f}",
                "raw_effective_rank": f"{raw_erank:.8f}",
                "generated_effective_rank": f"{gen_erank:.8f}",
                "backbone_effective_rank": "",
                "raw_top_singular_values": raw_sing,
                "generated_top_singular_values": gen_sing,
                "backbone_top_singular_values": "",
                "n_samples": raw_arr.shape[0],
            }
        )

    append_csv(
        args.out_dir / "representation_metrics.csv",
        repr_rows,
        [
            "dataset",
            "model",
            "seed",
            "scope",
            "field",
            "raw_generated_cosine_mean",
            "raw_generated_cosine_std",
            "raw_generated_pearson",
            "raw_effective_rank",
            "generated_effective_rank",
            "backbone_effective_rank",
            "raw_top_singular_values",
            "generated_top_singular_values",
            "backbone_top_singular_values",
            "n_samples",
        ],
    )


def parse_csv_list(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="ML_1MCTR,MINDCTR")
    parser.add_argument("--models", default="SFGFM,SFGDeepFM,SFGDCNv2")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--gpu", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--repr_max_samples", type=int, default=65536)
    parser.add_argument("--svd_max_samples", type=int, default=4096)
    parser.add_argument("--out_dir", type=Path, default=ROOT / "results" / "sfg_analysis")
    parser.add_argument("--skip_existing", type=int, default=1)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    args.gpu = 0 if torch.cuda.is_available() else -1

    ablation_path = args.out_dir / "field_generation_ablation.csv"
    done = existing_keys(ablation_path, ["dataset", "model", "seed", "field"])
    for dataset in parse_csv_list(args.datasets):
        for model in parse_csv_list(args.models):
            for seed_str in parse_csv_list(args.seeds):
                seed = int(seed_str)
                key = (dataset, model, str(seed), "__full_sfg__")
                if args.skip_existing and key in done:
                    print(f"Skip existing {dataset}/{model}/seed{seed}", flush=True)
                    continue
                print(f"Run {dataset}/{model}/seed{seed}", flush=True)
                run_one(args, dataset, model, seed)


if __name__ == "__main__":
    main()
