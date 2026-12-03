"""Stage-2 compositional alignment analysis (paper, Sec. IV-E2, Figs. 6-7, Table XIII).

Run it with the Stage-1 checkpoint (Fig. 6) and the final Stage-2 checkpoint
(Fig. 7) on the same fixed set of 5,000 synthetic mixtures:

    python scripts/analysis_stage2.py --checkpoint checkpoints/stage1/checkpoint_epoch_1000.pt --output-dir outputs/analysis_stage2/stage1
    python scripts/analysis_stage2.py --checkpoint checkpoints/stage2/checkpoint_epoch_200.pt  --output-dir outputs/analysis_stage2/stage2


Stage 2 continues training the Stage-1 model on synthetic mixtures constructed
from pure library spectra and on corresponding compositional prompts. This
script evaluates whether the resulting checkpoint aligns mixture spectra with
the correct *set of semantic components*.

It reuses the stable encoding, checkpoint loading, distribution plotting and
retrieval visualization utilities from ``analysis_stage1.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hyperclip.data import (  # noqa: E402
    ECOSTRESSDataset,
    SyntheticMixtureDataset,
    USGSDataset,
    ConcatSpectralDataset,
    MultiViewSpectralWrapper,
    spectral_clip_collate,
)
from analysis_stage1 import (  # noqa: E402
    alignment_statistics,
    canonicalize_text,
    compute_embeddings,
    load_model,
    plot_similarity_distributions,
    retrieval_metrics,
    save_metrics,
    save_retrieval_examples,
    seed_everything,
    seed_worker,
)




@dataclass(frozen=True)
class Composition:
    """Structured mixture metadata recovered from the generated prompt."""

    components: tuple[str, ...]
    abundances: tuple[float, ...]

    @property
    def signature(self) -> tuple[str, ...]:
        return tuple(sorted(self.components))

    @property
    def component_count(self) -> int:
        return len(self.components)

    @property
    def dominant_component(self) -> str:
        return self.components[int(np.argmax(self.abundances))]

    @property
    def normalized_entropy(self) -> float:
        if self.component_count <= 1:
            return 0.0
        weights = np.asarray(self.abundances, dtype=np.float64)
        weights = weights / weights.sum()
        entropy = -float(np.sum(weights * np.log(np.clip(weights, 1e-12, None))))
        return entropy / math.log(self.component_count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Stage-2 compositional spectral--language alignment."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--usgs-spectra", type=Path, default=Path("data/usgs/ASCIIdata_splib07b_cvASD"))
    parser.add_argument("--usgs-prompts", type=Path, default=Path("data/usgs/prompts"))
    parser.add_argument("--eco-spectra", type=Path, default=Path("data/ecostress/ecospeclib-all"))
    parser.add_argument("--eco-prompts", type=Path, default=Path("data/ecostress/prompts"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/analysis_stage2"))
    parser.add_argument("--max-components", type=int, default=4)
    parser.add_argument("--dirichlet-alpha", type=float, default=1.0)
    parser.add_argument(
        "--minimum-evaluation-abundance",
        type=float,
        default=0.005,
        help="Ignore prompt constituents below this abundance during evaluation.",
    )
    parser.add_argument("--subset-size", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--similarity-plot-samples", type=int, default=200000)
    parser.add_argument("--retrieval-examples", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def build_dataset(args: argparse.Namespace):
    usgs = USGSDataset(str(args.usgs_spectra), str(args.usgs_prompts))
    eco = ECOSTRESSDataset(str(args.eco_spectra), str(args.eco_prompts))
    pure_dataset = ConcatSpectralDataset([usgs, eco])
    mixtures = SyntheticMixtureDataset(
        pure_dataset,
        max_k=args.max_components,
        alpha=args.dirichlet_alpha,
    )
    # Disable evaluation-time view augmentation. The mixture itself remains
    # stochastic but is generated only once and cached during embedding.
    return MultiViewSpectralWrapper(
        mixtures,
        num_views=1,
        view_prob=0.0,
        prompt_mode="first",
    )


def build_loader(dataset, args: argparse.Namespace):
    size = len(dataset)
    if args.subset_size <= 0 or args.subset_size >= size:
        indices = list(range(size))
    else:
        indices = sorted(
            np.random.default_rng(args.seed).choice(
                size, size=args.subset_size, replace=False
            ).tolist()
        )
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


def canonicalize_material(name: str) -> str:
    return re.sub(r"\s+", " ", name.lower().strip()).strip(" .,+")


def parse_composition_prompt(text: str, minimum_abundance: float) -> Composition:
    """Parse prompts such as ``spectral mixture of 0.30 soil + 0.70 water``.

    Parsing the generator's explicit structure is substantially more reliable
    than attempting to infer thousands of USGS/ECOSTRESS material names with a
    hand-written semantic vocabulary.
    """
    body = re.sub(
        r"^\s*(?:a\s+)?spectral\s+mixture\s+of\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    parsed: list[tuple[str, float]] = []
    for term in re.split(r"\s+\+\s+", body.strip()):
        match = re.match(r"^\s*([0-9]*\.?[0-9]+)\s+(.+?)\s*$", term)
        if match is None:
            continue
        abundance = float(match.group(1))
        material = canonicalize_material(match.group(2))
        if material and abundance >= minimum_abundance:
            parsed.append((material, abundance))

    if not parsed:
        # This fallback makes failures visible in composition_parse_report.json.
        return Composition((f"unparsed:{canonicalize_text(text)}",), (1.0,))

    # Combine duplicate constituents, which can occur under random sampling.
    combined: dict[str, float] = {}
    for material, abundance in parsed:
        combined[material] = combined.get(material, 0.0) + abundance
    total = sum(combined.values())
    ordered = sorted(combined.items())
    return Composition(
        components=tuple(material for material, _ in ordered),
        abundances=tuple(abundance / total for _, abundance in ordered),
    )


def composition_positive_mask(compositions: Sequence[Composition]):
    signatures = [item.signature for item in compositions]
    ids: dict[tuple[str, ...], int] = {}
    encoded = []
    for signature in signatures:
        if signature not in ids:
            ids[signature] = len(ids)
        encoded.append(ids[signature])
    values = torch.tensor(encoded)
    return values[:, None].eq(values[None, :])


def signature_name(signature: tuple[str, ...]) -> str:
    return " + ".join(signature)


def compositional_top1_metrics(
    similarity: torch.Tensor,
    query_compositions: Sequence[Composition],
    candidate_compositions: Sequence[Composition],
    query_indices: Sequence[int] | None = None,
) -> dict[str, float]:
    """Measure exact, partial, abundance-aware and dominant-material recovery."""
    if query_indices is None:
        query_indices = list(range(len(query_compositions)))
    prediction = similarity.argmax(dim=1).tolist()
    exact, jaccard, precision, recall, f1 = [], [], [], [], []
    weighted_jaccard, dominant = [], []
    for local_idx, candidate_idx in enumerate(prediction):
        query_idx = query_indices[local_idx]
        target_composition = query_compositions[query_idx]
        predicted_composition = candidate_compositions[candidate_idx]
        target = set(target_composition.components)
        predicted = set(predicted_composition.components)
        intersection = len(target & predicted)
        union = len(target | predicted)
        p = intersection / max(1, len(predicted))
        r = intersection / max(1, len(target))
        exact.append(float(target == predicted))
        jaccard.append(intersection / max(1, union))
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
        target_weights = dict(
            zip(target_composition.components, target_composition.abundances)
        )
        predicted_weights = dict(
            zip(predicted_composition.components, predicted_composition.abundances)
        )
        materials = target | predicted
        numerator = sum(
            min(target_weights.get(item, 0.0), predicted_weights.get(item, 0.0))
            for item in materials
        )
        denominator = sum(
            max(target_weights.get(item, 0.0), predicted_weights.get(item, 0.0))
            for item in materials
        )
        weighted_jaccard.append(numerator / max(denominator, 1e-12))
        dominant.append(
            float(
                target_composition.dominant_component
                == predicted_composition.dominant_component
            )
        )
    return {
        "exact_composition_accuracy": float(np.mean(exact)),
        "component_jaccard": float(np.mean(jaccard)),
        "component_precision": float(np.mean(precision)),
        "component_recall": float(np.mean(recall)),
        "component_f1": float(np.mean(f1)),
        "abundance_weighted_jaccard": float(np.mean(weighted_jaccard)),
        "dominant_component_accuracy": float(np.mean(dominant)),
    }


def stratified_complexity_metrics(
    similarity: torch.Tensor,
    positives: torch.Tensor,
    compositions: Sequence[Composition],
) -> tuple[dict[str, dict], dict[str, dict]]:
    def evaluate(indices: list[int]) -> dict[str, float]:
        retrieval = retrieval_metrics(similarity[indices], positives[indices])
        composition = compositional_top1_metrics(
            similarity[indices], compositions, compositions, indices
        )
        return {"count": len(indices), **retrieval, **composition}

    by_count: dict[str, dict] = {}
    for count in sorted({item.component_count for item in compositions}):
        indices = [
            idx for idx, item in enumerate(compositions)
            if item.component_count == count
        ]
        if indices:
            by_count[str(count)] = evaluate(indices)

    entropy_groups = {
        "low": [idx for idx, item in enumerate(compositions) if item.normalized_entropy < 1 / 3],
        "medium": [idx for idx, item in enumerate(compositions) if 1 / 3 <= item.normalized_entropy < 2 / 3],
        "high": [idx for idx, item in enumerate(compositions) if item.normalized_entropy >= 2 / 3],
    }
    by_entropy = {
        name: evaluate(indices) for name, indices in entropy_groups.items() if indices
    }
    return by_count, by_entropy


def plot_complexity_robustness(
    by_count: dict[str, dict],
    by_entropy: dict[str, dict],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))

    counts = sorted(by_count, key=int)
    x = np.arange(len(counts))
    axes[0].plot(x, [by_count[key]["R@1"] for key in counts], marker="o", label="Exact R@1")
    axes[0].plot(x, [by_count[key]["R@5"] for key in counts], marker="s", label="Exact R@5")
    axes[0].plot(x, [by_count[key]["component_f1"] for key in counts], marker="^", label="Component F1")
    axes[0].plot(x, [by_count[key]["dominant_component_accuracy"] for key in counts], marker="D", label="Dominant accuracy")
    axes[0].set_xticks(x, counts)
    axes[0].set(
        xlabel="Number of mixture components",
        ylabel="Score",
        title="Performance versus compositional order",
        ylim=(0, 1.02),
    )

    entropy_order = [key for key in ("low", "medium", "high") if key in by_entropy]
    x_entropy = np.arange(len(entropy_order))
    width = 0.2
    series = (
        ("R@1", "Exact R@1"),
        ("component_f1", "Component F1"),
        ("abundance_weighted_jaccard", "Weighted Jaccard"),
        ("dominant_component_accuracy", "Dominant accuracy"),
    )
    for offset, (metric, label) in enumerate(series):
        axes[1].bar(
            x_entropy + (offset - 1.5) * width,
            [by_entropy[key][metric] for key in entropy_order],
            width,
            label=label,
        )
    axes[1].set_xticks(x_entropy, entropy_order)
    axes[1].set(
        xlabel="Normalized abundance entropy",
        ylabel="Score",
        title="Performance versus mixture balance",
        ylim=(0, 1.02),
    )
    axes[0].legend(fontsize=8, frameon=False, loc="best")
    axes[1].legend(fontsize=8, frameon=False, loc="best")
    axes[0].grid(axis="y", alpha=0.2)
    axes[1].grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def save_composition_retrieval_text(
    similarity: torch.Tensor,
    texts: Sequence[str],
    compositions: Sequence[Composition],
    output_path: Path,
    number: int,
    top_k: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(texts), size=min(number, len(texts)), replace=False)
    with output_path.open("w", encoding="utf-8") as handle:
        for query_idx in selected:
            retrieved = similarity[query_idx].argsort(descending=True)[:top_k]
            handle.write("\n" + "=" * 80 + "\n")
            handle.write(f"Mixture query: {texts[query_idx]}\n")
            handle.write(
                f"Components: {signature_name(compositions[query_idx].signature)}\n"
            )
            for rank, result_idx in enumerate(retrieved.tolist(), start=1):
                handle.write(
                    f"{rank}. score={similarity[query_idx, result_idx]:.4f} | "
                    f"components={signature_name(compositions[result_idx].signature)} | "
                    f"{texts[result_idx]}\n"
                )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    dataset = build_dataset(args)
    loader, subset_indices = build_loader(dataset, args)
    model = load_model(args)
    spec_emb, text_emb, texts, spectra = compute_embeddings(
        model, loader, args.device
    )

    similarity = spec_emb @ text_emb.T
    compositions = [
        parse_composition_prompt(text, args.minimum_evaluation_abundance)
        for text in texts
    ]
    positives = composition_positive_mask(compositions)
    by_count, by_entropy = stratified_complexity_metrics(
        similarity, positives, compositions
    )
    metrics = {
        "mixture_to_text": retrieval_metrics(similarity, positives),
        "text_to_mixture": retrieval_metrics(similarity.T, positives.T),
        "mixture_to_text_composition": compositional_top1_metrics(
            similarity, compositions, compositions
        ),
        "text_to_mixture_composition": compositional_top1_metrics(
            similarity.T, compositions, compositions
        ),
        "alignment": alignment_statistics(similarity, positives),
        "by_component_count": by_count,
        "by_abundance_entropy": by_entropy,
        "dataset": {
            "total_size": len(dataset),
            "evaluated_size": len(texts),
            "unique_prompts": len({canonicalize_text(text) for text in texts}),
            "unique_compositions": len(
                {item.signature for item in compositions}
            ),
            "max_components": args.max_components,
            "dirichlet_alpha": args.dirichlet_alpha,
            "minimum_evaluation_abundance": args.minimum_evaluation_abundance,
            "unparsed_prompts": sum(
                item.components[0].startswith("unparsed:")
                for item in compositions
            ),
        },
    }
    save_metrics(metrics, args.output_dir)
    with (args.output_dir / "subset_indices.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(subset_indices, handle)
    with (args.output_dir / "composition_parse_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "component_count_distribution": dict(
                    sorted(Counter(item.component_count for item in compositions).items())
                ),
                "unparsed_prompts": [
                    texts[idx]
                    for idx, item in enumerate(compositions)
                    if item.components[0].startswith("unparsed:")
                ][:100],
            },
            handle,
            indent=2,
        )

    plot_similarity_distributions(
        similarity,
        positives,
        args.output_dir / "positive_negative_compositional_similarity.png",
        args.similarity_plot_samples,
        args.seed,
    )
    plot_complexity_robustness(
        by_count,
        by_entropy,
        args.output_dir / "mixture_complexity_robustness.png",
    )
    save_retrieval_examples(
        similarity,
        texts,
        spectra,
        args.output_dir / "retrieval_examples",
        args.retrieval_examples,
        args.top_k,
        args.seed,
    )
    save_composition_retrieval_text(
        similarity,
        texts,
        compositions,
        args.output_dir / "mixture_to_text_retrieval.txt",
        args.retrieval_examples,
        args.top_k,
        args.seed,
    )

    print(json.dumps(metrics, indent=2))
    print(f"Saved Stage-2 analysis to: {args.output_dir}")


if __name__ == "__main__":
    main()
