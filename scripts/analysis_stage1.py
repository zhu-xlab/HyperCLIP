"""Stage-1 cross-modal alignment analysis (paper, Sec. IV-E2, Figs. 4-5).

Encodes pure library spectra and their descriptions with a checkpoint and
reports matched/mismatched cosine-similarity distributions, category
prototype similarities and retrieval metrics.

    python scripts/analysis_stage1.py --checkpoint checkpoints/stage1/checkpoint_epoch_1000.pt

Original notes:

This script assumes the project interfaces used by the original evaluation code:
``SpectralCLIP.encode_spectrum``, ``SpectralCLIP.encode_text`` and batches
created by ``spectral_clip_collate``.

The analysis intentionally evaluates the released/pretrained checkpoint only. It
does not claim that language *causes* downstream improvements; it measures
whether the checkpoint learned a useful joint spectral--text representation.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hyperclip.data import (  # noqa: E402
    ECOSTRESSDataset,
    USGSDataset,
    ConcatSpectralDataset,
    MultiViewSpectralWrapper,
    spectral_clip_collate,
)
from hyperclip.models import SpectralCLIP  # noqa: E402
from hyperclip.utils import load_hyperclip  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Stage-1 spectral--language alignment."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--usgs-spectra", type=Path, default=Path("data/usgs/ASCIIdata_splib07b_cvASD"))
    parser.add_argument("--usgs-prompts", type=Path, default=Path("data/usgs/prompts"))
    parser.add_argument("--eco-spectra", type=Path, default=Path("data/ecostress/ecospeclib-all"))
    parser.add_argument("--eco-prompts", type=Path, default=Path("data/ecostress/prompts"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/analysis_stage1"))
    parser.add_argument("--subset-size", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--similarity-plot-samples",
        type=int,
        default=200000,
        help="Maximum positive and negative pairs used in the distribution plot.",
    )
    parser.add_argument("--retrieval-examples", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataset(args: argparse.Namespace):
    usgs = USGSDataset(str(args.usgs_spectra), str(args.usgs_prompts))
    eco = ECOSTRESSDataset(str(args.eco_spectra), str(args.eco_prompts))
    merged = ConcatSpectralDataset([usgs, eco])
    # Evaluation should be deterministic. If the wrapper uses view_prob to apply
    # stochastic augmentation, set it to zero here.
    return MultiViewSpectralWrapper(
        merged,
        num_views=1,
        view_prob=0.0,
        prompt_mode="first",
    )


def build_loader(dataset, args: argparse.Namespace):
    if args.subset_size <= 0 or args.subset_size >= len(dataset):
        indices = list(range(len(dataset)))
    else:
        indices = random.Random(args.seed).sample(
            range(len(dataset)), args.subset_size
        )
        indices.sort()

    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
        collate_fn=spectral_clip_collate,
    )
    return loader, indices


def load_model(args: argparse.Namespace) -> SpectralCLIP:
    return load_hyperclip(args.checkpoint, args.device)


@torch.inference_mode()
def compute_embeddings(model, loader, device: str):
    spectral_embeddings: list[torch.Tensor] = []
    text_embeddings: list[torch.Tensor] = []
    spectra_for_plotting: list[torch.Tensor] = []
    texts: list[str] = []

    for batch in tqdm(loader, desc="Encoding", unit="batch"):
        spectra = batch["views"][0].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        batch_texts = list(batch["text"])

        spec = F.normalize(model.encode_spectrum(spectra, mask), dim=-1)
        text = F.normalize(model.encode_text(batch_texts), dim=-1)

        spectral_embeddings.append(spec.cpu())
        text_embeddings.append(text.cpu())
        texts.extend(batch_texts)

        # Preserve the evaluated spectra instead of calling dataset[index] again,
        # which could produce a different stochastic view.
        spectra_cpu = spectra.detach().cpu()
        mask_cpu = mask.detach().cpu().bool()
        for sample, valid in zip(spectra_cpu, mask_cpu):
            sample = sample.squeeze()
            valid = valid.squeeze()
            if sample.ndim == 1 and valid.shape == sample.shape:
                sample = sample[valid]
            spectra_for_plotting.append(sample)

    return (
        torch.cat(spectral_embeddings),
        torch.cat(text_embeddings),
        texts,
        spectra_for_plotting,
    )


def canonicalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def prompt_positive_mask(texts: Sequence[str]) -> torch.Tensor:
    """Treat identical prompts as multiple correct retrieval targets.

    Diagonal-only CLIP retrieval is misleading when many spectra share the same
    prompt. For stronger evaluation, replace this mask with stable material IDs
    supplied directly by the datasets.
    """
    canonical = [canonicalize_text(text) for text in texts]
    ids: dict[str, int] = {}
    encoded = []
    for text in canonical:
        if text not in ids:
            ids[text] = len(ids)
        encoded.append(ids[text])
    encoded_tensor = torch.tensor(encoded)
    return encoded_tensor[:, None].eq(encoded_tensor[None, :])


def retrieval_metrics(similarity: torch.Tensor, positives: torch.Tensor, ks=(1, 5, 10)):
    """Compute multi-positive retrieval metrics without tie-sensitive diagonals."""
    order = similarity.argsort(dim=1, descending=True)
    ranked_positive = positives.gather(1, order)
    first_positive_rank = ranked_positive.float().argmax(dim=1) + 1
    metrics = {f"R@{k}": ranked_positive[:, : min(k, similarity.shape[1])].any(1).float().mean().item() for k in ks}
    metrics["MRR"] = (1.0 / first_positive_rank.float()).mean().item()
    metrics["median_rank"] = first_positive_rank.float().median().item()
    return metrics


def alignment_statistics(similarity: torch.Tensor, positives: torch.Tensor):
    positive_values = similarity[positives]
    negative_values = similarity[~positives]
    return {
        "mean_positive_similarity": positive_values.mean().item(),
        "std_positive_similarity": positive_values.std().item(),
        "mean_negative_similarity": negative_values.mean().item(),
        "std_negative_similarity": negative_values.std().item(),
        "alignment_margin": (positive_values.mean() - negative_values.mean()).item(),
    }


def extract_semantic_label(text: str) -> str:
    """Fallback only; dataset-provided category IDs are strongly preferred."""
    text = text.lower()
    rules = (
        ("soil", ("soil",)),
        ("mineral", ("mineral",)),
        ("vegetation", ("vegetation", "leaf", "plant", "grass")),
        ("organic", ("organic",)),
        ("manmade", ("manmade", "man-made", "artificial")),
        ("rock", ("rock",)),
        ("water", ("water", "liquid")),
    )
    for label, keywords in rules:
        if any(keyword in text for keyword in keywords):
            return label
    return "other"


def plot_similarity_distributions(
    similarity: torch.Tensor,
    positives: torch.Tensor,
    output_path: Path,
    max_samples: int,
    seed: int,
) -> None:
    """Plot matched and mismatched cosine similarities in the original space.

    Exact summary statistics are computed from all pairs elsewhere. Sampling is
    used here only to keep histogram construction fast and memory-efficient.
    """
    positive_values = similarity[positives].float().cpu().numpy()
    negative_values = similarity[~positives].float().cpu().numpy()
    positive_mean = float(positive_values.mean())
    negative_mean = float(negative_values.mean())
    margin = positive_mean - negative_mean
    rng = np.random.default_rng(seed)

    if max_samples > 0 and positive_values.size > max_samples:
        positive_values = rng.choice(
            positive_values, size=max_samples, replace=False
        )
    if max_samples > 0 and negative_values.size > max_samples:
        negative_values = rng.choice(
            negative_values, size=max_samples, replace=False
        )

    combined = np.concatenate([positive_values, negative_values])
    lower, upper = np.quantile(combined, [0.001, 0.999])
    if np.isclose(lower, upper):
        lower, upper = float(combined.min()), float(combined.max()) + 1e-6
    bins = np.linspace(lower, upper, 81)

    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    ax.hist(
        negative_values,
        bins=bins,
        density=True,
        alpha=0.62,
        color="#4C78A8",
        label=f"Mismatched pairs ($\\mu={negative_mean:.3f}$)",
    )
    ax.hist(
        positive_values,
        bins=bins,
        density=True,
        alpha=0.66,
        color="#E45756",
        label=f"Matched pairs ($\\mu={positive_mean:.3f}$)",
    )
    ax.axvline(negative_mean, color="#2F5597", linestyle="--", linewidth=1.5)
    ax.axvline(positive_mean, color="#B52B2B", linestyle="--", linewidth=1.5)
    ax.text(
        0.98,
        0.95,
        f"Alignment margin = {margin:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
    )
    ax.set(
        title="Spectral--language alignment",
        xlabel="Cosine similarity",
        ylabel="Probability density",
    )
    # Use fixed, opposite corners so the legend cannot overlap the alignment
    # margin annotation when the distribution changes between checkpoints.
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        borderaxespad=0.0,
        frameon=False,
    )
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def plot_prototype_heatmap(spec_emb, text_emb, texts, output_path: Path):
    labels = [extract_semantic_label(text) for text in texts]
    classes = sorted(set(labels) - {"other"})
    if len(classes) < 2:
        return
    spec_prototypes, text_prototypes = [], []
    for label in classes:
        keep = torch.tensor([item == label for item in labels])
        spec_prototypes.append(F.normalize(spec_emb[keep].mean(0), dim=0))
        text_prototypes.append(F.normalize(text_emb[keep].mean(0), dim=0))
    matrix = torch.stack(spec_prototypes) @ torch.stack(text_prototypes).T

    fig, ax = plt.subplots(figsize=(7.2, 6.1))
    image = ax.imshow(matrix.numpy(), cmap="magma", vmin=-1, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="Text prototype", ylabel="Spectral prototype", title="Cross-modal prototype similarity")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if matrix[i, j] < 0.55 else "black")
    fig.colorbar(image, ax=ax, label="Cosine similarity")
    fig.tight_layout()
    fig.savefig(output_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def save_retrieval_examples(similarity, texts, spectra, output_dir: Path, number: int, top_k: int, seed: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    candidates = [i for i, text in enumerate(texts) if extract_semantic_label(text) != "other"]
    selected = rng.choice(candidates or range(len(texts)), size=min(number, len(candidates) or len(texts)), replace=False)

    for query_idx in selected:
        retrieved = similarity[:, query_idx].argsort(descending=True)[:top_k]
        fig, axes = plt.subplots(top_k, 1, figsize=(7.4, 2.15 * top_k), squeeze=False)
        for rank, result_idx in enumerate(retrieved.tolist()):
            spectrum = spectra[result_idx].float().numpy().squeeze()
            axes[rank, 0].plot(np.arange(spectrum.size), spectrum, linewidth=1.0)
            axes[rank, 0].set_title(
                f"Rank {rank + 1} | cosine={similarity[result_idx, query_idx]:.3f} | {texts[result_idx]}",
                fontsize=8,
            )
            axes[rank, 0].set(xlabel="Spectral band", ylabel="Reflectance")
        fig.suptitle(f'Text query: "{texts[query_idx]}"', fontsize=10, y=1.002)
        fig.tight_layout()
        fig.savefig(output_dir / f"text_query_{query_idx}.png", dpi=350, bbox_inches="tight")
        plt.close(fig)


def save_metrics(metrics: dict, output_dir: Path) -> None:
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for group, values in metrics.items():
            for name, value in values.items():
                writer.writerow([f"{group}/{name}", value])


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    dataset = build_dataset(args)
    loader, subset_indices = build_loader(dataset, args)
    model = load_model(args)
    spec_emb, text_emb, texts, spectra = compute_embeddings(model, loader, args.device)

    # Embeddings are normalized in compute_embeddings; temperature scaling does
    # not affect ranking, so cosine similarity is clearer for reporting.
    similarity = spec_emb @ text_emb.T
    positives = prompt_positive_mask(texts)
    metrics = {
        "spectrum_to_text": retrieval_metrics(similarity, positives),
        "text_to_spectrum": retrieval_metrics(similarity.T, positives.T),
        "alignment": alignment_statistics(similarity, positives),
        "dataset": {
            "total_size": len(dataset),
            "evaluated_size": len(texts),
            "unique_prompts": len({canonicalize_text(text) for text in texts}),
        },
    }
    save_metrics(metrics, args.output_dir)

    with (args.output_dir / "subset_indices.json").open("w", encoding="utf-8") as handle:
        json.dump(subset_indices, handle)

    plot_similarity_distributions(
        similarity,
        positives,
        args.output_dir / "positive_negative_similarity_distribution.png",
        args.similarity_plot_samples,
        args.seed,
    )
    plot_prototype_heatmap(
        spec_emb, text_emb, texts,
        args.output_dir / "prototype_similarity_heatmap.png",
    )
    save_retrieval_examples(
        similarity, texts, spectra,
        args.output_dir / "retrieval_examples",
        args.retrieval_examples, args.top_k, args.seed,
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved analysis to: {args.output_dir}")


if __name__ == "__main__":
    main()

