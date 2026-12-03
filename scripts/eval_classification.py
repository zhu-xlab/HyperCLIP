"""Few-shot classification with frozen HyperCLIP features (paper, Tables III-V).

For each class, a prototype is the mean of its L2-normalized support
embeddings; each query is assigned to the most similar prototype.
Reports OA, AA and kappa over five random support splits.

    python scripts/eval_classification.py --config configs/classification.yaml \
        --dataset toulouse --checkpoint checkpoints/hyperclip.pt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperclip.data import CLASSIFICATION_DATASETS, build_classification_dataset  # noqa: E402
from hyperclip.utils import (  # noqa: E402
    FEATURE_TYPES,
    default_device,
    encode_spectra,
    load_hyperclip,
    parse_args_with_config,
    save_args,
    save_results,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(CLASSIFICATION_DATASETS), required=True)
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Pretrained HyperCLIP weights (omit for random initialization).")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--output_dir", type=str, default="outputs/classification")
    p.add_argument("--feature", choices=FEATURE_TYPES, default="projected")
    p.add_argument("--ratios", type=float, nargs="+", default=[0.01, 0.05, 0.10])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", type=str, default=default_device())
    return parse_args_with_config(p)


@torch.inference_mode()
def extract_embeddings(model, loader, device, feature):
    embeddings, labels = [], []
    for batch in tqdm(loader, desc="Extracting embeddings"):
        z = encode_spectra(model, batch["spectrum"].to(device), batch["mask"].to(device), feature)
        embeddings.append(z.cpu())
        labels.append(batch["label"].long())
    return torch.cat(embeddings), torch.cat(labels)


def few_shot_split(labels, num_classes, ratio, seed):
    """Per-class split: ``ratio`` of each class as support (at least one), the rest as queries."""
    rng = np.random.default_rng(seed)
    support, query = [], []
    for c in range(num_classes):
        idx = rng.permutation(np.where(labels == c)[0])
        n_support = max(1, int(len(idx) * ratio))
        support.extend(idx[:n_support].tolist())
        query.extend(idx[n_support:].tolist())
    return support, query


@torch.inference_mode()
def prototype_classify(embeddings, labels, support, query, num_classes, device):
    z_s = embeddings[support].to(device)
    y_s = labels[support].to(device)
    prototypes = torch.stack([
        F.normalize(z_s[y_s == c].mean(dim=0), dim=0) for c in range(num_classes)
    ])

    preds = []
    for idx in torch.as_tensor(query).split(65536):
        preds.append((embeddings[idx].to(device) @ prototypes.T).argmax(dim=1).cpu())
    preds = torch.cat(preds).numpy()
    y_q = labels[query].numpy()

    return {
        "OA": accuracy_score(y_q, preds),
        "AA": recall_score(y_q, preds, average="macro", zero_division=0),
        "Kappa": cohen_kappa_score(y_q, preds),
    }


def main():
    args = parse_args()
    out_dir = Path(args.output_dir) / args.dataset
    save_args(args, out_dir)

    dataset = build_classification_dataset(args.dataset, args.data_root)
    model = load_hyperclip(args.checkpoint, args.device)

    # keep order fixed: embedding i must correspond to dataset.labels[i]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    embeddings, labels = extract_embeddings(model, loader, args.device, args.feature)
    print(f"Embeddings: {tuple(embeddings.shape)}")

    results = {}
    for ratio in args.ratios:
        results[ratio] = []
        for seed in args.seeds:
            support, query = few_shot_split(np.asarray(dataset.labels), dataset.num_classes, ratio, seed)
            metrics = prototype_classify(embeddings, labels, support, query, dataset.num_classes, args.device)
            metrics["seed"] = seed
            print(f"ratio {ratio} seed {seed}: OA {metrics['OA']:.4f} AA {metrics['AA']:.4f} "
                  f"Kappa {metrics['Kappa']:.4f}")
            results[ratio].append(metrics)

    save_results(out_dir, results, ["OA", "AA", "Kappa"])


if __name__ == "__main__":
    main()
