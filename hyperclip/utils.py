"""Shared helpers: config parsing, seeding, checkpoint I/O and feature extraction."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml


# ---------------------------------------------------------------------------
# Config: YAML file provides defaults, command-line flags override them
# ---------------------------------------------------------------------------
def parse_args_with_config(parser: argparse.ArgumentParser):
    """Parse ``--config file.yaml`` first, use it as defaults, then parse the CLI."""
    parser.add_argument("--config", type=str, default=None, help="YAML config file")

    pre_args, _ = parser.parse_known_args()
    if pre_args.config is not None:
        with open(pre_args.config, "r") as f:
            cfg = yaml.safe_load(f) or {}

        known = {a.dest for a in parser._actions}
        unknown = sorted(set(cfg) - known)
        if unknown:
            parser.error(f"Unknown keys in {pre_args.config}: {unknown}")
        parser.set_defaults(**cfg)

    return parser.parse_args()


def save_args(args, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "args.json", "w") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  f, indent=2)


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def load_checkpoint(path, map_location="cpu"):
    """Load a checkpoint dict.

    Tries the safe ``weights_only`` mode first. Older research checkpoints
    pickled a ``Config`` class from the training script; for those we fall back
    to a full load with a placeholder ``Config`` (only load files you trust).
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        import __main__
        if not hasattr(__main__, "Config"):
            __main__.Config = type("Config", (), {})
        return torch.load(path, map_location=map_location, weights_only=False)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def load_hyperclip(checkpoint=None, device="cpu"):
    """Build HyperCLIP and load pretrained weights.

    ``checkpoint=None`` returns a randomly initialized model (the
    "random initialization" row of the curriculum ablation, Table XII).
    """
    from .models import build_hyperclip

    model = build_hyperclip()
    if checkpoint is not None:
        state_dict = extract_state_dict(load_checkpoint(checkpoint))
        model.load_state_dict(state_dict, strict=True)
        print(f"Loaded weights from {checkpoint}")
    else:
        print("No checkpoint given: using a randomly initialized model")

    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Frozen spectral features for downstream tasks
# ---------------------------------------------------------------------------
FEATURE_TYPES = ("projected", "encoder")


@torch.inference_mode()
def encode_spectra(model, spectra, mask, feature="projected"):
    """Frozen, L2-normalized spectral features.

    feature="projected": 256-d embedding after the spectral projection head
                         (the shared spectral-language space).
    feature="encoder":   512-d CLS output of the spectral Transformer.
    """
    if feature == "projected":
        return model.encode_spectrum(spectra, mask)  # already L2-normalized
    if feature == "encoder":
        return F.normalize(model.spectral_encoder(spectra, mask), dim=-1)
    raise ValueError(f"feature must be one of {FEATURE_TYPES}, got {feature!r}")


def summarize_runs(results, metrics):
    """{ratio: [ {metric: value, ...}, ... ]} -> {ratio: {metric_mean, metric_std}}."""
    summary = {}
    for ratio, runs in results.items():
        summary[str(ratio)] = {}
        for m in metrics:
            values = [r[m] for r in runs]
            summary[str(ratio)][f"{m}_mean"] = float(np.mean(values))
            summary[str(ratio)][f"{m}_std"] = float(np.std(values))
    return summary


def save_results(out_dir, results, metrics):
    """Write per-run results (CSV) and mean/std per ratio (JSON)."""
    import csv

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ratio", "seed", *metrics])
        for ratio, runs in results.items():
            for r in runs:
                writer.writerow([ratio, r["seed"], *[r[m] for m in metrics]])

    summary = summarize_runs(results, metrics)
    with open(out_dir / "results.json", "w") as f:
        json.dump(summary, f, indent=4)

    print(f"\nSaved results to {out_dir}")
    for ratio, s in summary.items():
        line = "  ".join(f"{m}={s[f'{m}_mean']:.4f}±{s[f'{m}_std']:.4f}" for m in metrics)
        print(f"  ratio {ratio}: {line}")
    return summary
