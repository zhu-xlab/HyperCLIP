"""Low-label change detection with frozen HyperCLIP features (paper, Tables IX-XI).

Pre- and post-change spectra are encoded separately; the change feature is
[z_pre, z_post, |z_post - z_pre|] (L2-normalized), classified by an MLP
(256 hidden units, ReLU, dropout 0.2). The checkpoint with the best
validation OA is kept. Reports OA, precision, recall, F1 and kappa.

    python scripts/eval_change_detection.py --config configs/change_detection.yaml \
        --dataset santa_barbara --checkpoint checkpoints/hyperclip.pt
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperclip.data import CHANGE_DETECTION_DATASETS, build_change_detection_dataset  # noqa: E402
from hyperclip.utils import (  # noqa: E402
    FEATURE_TYPES,
    default_device,
    encode_spectra,
    load_hyperclip,
    parse_args_with_config,
    save_args,
    save_results,
    set_seed,
)

METRICS = ["OA", "Precision", "Recall", "F1", "Kappa"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(CHANGE_DETECTION_DATASETS), required=True)
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Pretrained HyperCLIP weights (omit for random initialization).")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--output_dir", type=str, default="outputs/change_detection")
    p.add_argument("--feature", choices=FEATURE_TYPES, default="projected")
    p.add_argument("--ratios", type=float, nargs="+", default=[0.01, 0.05, 0.10])
    p.add_argument("--val_ratio", type=float, default=0.05)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=50, help="Early-stopping patience in epochs.")
    p.add_argument("--eval_interval", type=int, default=1, help="Validate every N epochs.")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", type=str, default=default_device())
    return parse_args_with_config(p)


@torch.inference_mode()
def build_change_features(model, loader, device, feature):
    feats, labels = [], []
    for batch in tqdm(loader, desc="Encoding"):
        z_pre = encode_spectra(model, batch["spectrum_pre"].to(device), batch["mask_pre"].to(device), feature)
        z_post = encode_spectra(model, batch["spectrum_post"].to(device), batch["mask_post"].to(device), feature)
        feat = F.normalize(torch.cat([z_pre, z_post, torch.abs(z_post - z_pre)], dim=-1), dim=-1)
        feats.append(feat.cpu())
        labels.append(batch["label"])
    return torch.cat(feats), torch.cat(labels)


def stratified_split(strat_labels, train_ratio, val_ratio, seed):
    indices = np.arange(len(strat_labels))
    train_idx, rest = train_test_split(indices, train_size=train_ratio,
                                       stratify=strat_labels, random_state=seed)
    val_idx, test_idx = train_test_split(rest, train_size=val_ratio / (1 - train_ratio),
                                         stratify=strat_labels[rest], random_state=seed)
    return train_idx, val_idx, test_idx


class MLPProbe(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_probe(X_tr, y_tr, X_val, y_val, num_classes, args):
    clf = MLPProbe(X_tr.shape[1], num_classes).to(args.device)
    opt_cls = torch.optim.Adam if args.optimizer == "adam" else torch.optim.AdamW
    optimizer = opt_cls(clf.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_acc, best_epoch = -1.0, 0
    best_state = copy.deepcopy(clf.state_dict())
    for epoch in range(args.epochs):
        clf.train()
        loss = criterion(clf(X_tr), y_tr)  # full-batch training
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % args.eval_interval == 0:
            clf.eval()
            with torch.no_grad():
                acc = (clf(X_val).argmax(1) == y_val).float().mean().item()
            if acc > best_acc:
                best_acc, best_epoch = acc, epoch
                best_state = copy.deepcopy(clf.state_dict())
            elif epoch - best_epoch >= args.patience:
                break

    clf.load_state_dict(best_state)
    return clf


@torch.no_grad()
def evaluate(clf, X, y):
    clf.eval()
    preds = clf(X).argmax(1).cpu().numpy()
    y = y.cpu().numpy()
    return {
        "OA": accuracy_score(y, preds),
        "Precision": precision_score(y, preds, average="macro", zero_division=0),
        "Recall": recall_score(y, preds, average="macro", zero_division=0),
        "F1": f1_score(y, preds, average="macro", zero_division=0),
        "Kappa": cohen_kappa_score(y, preds),
    }


def main():
    args = parse_args()
    out_dir = Path(args.output_dir) / args.dataset
    save_args(args, out_dir)

    dataset = build_change_detection_dataset(args.dataset, args.data_root)
    model = load_hyperclip(args.checkpoint, args.device)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    X_all, y_all = build_change_features(model, loader, args.device, args.feature)
    num_classes = dataset.num_classes

    results = {}
    for ratio in args.ratios:
        results[ratio] = []
        for seed in args.seeds:
            set_seed(seed, deterministic=True)
            tr, va, te = stratified_split(dataset.stratify_labels, ratio, args.val_ratio, seed)
            dev = args.device
            clf = train_probe(X_all[tr].to(dev), y_all[tr].to(dev),
                              X_all[va].to(dev), y_all[va].to(dev), num_classes, args)
            metrics = evaluate(clf, X_all[te].to(dev), y_all[te])
            metrics["seed"] = seed
            print(f"ratio {ratio} seed {seed}: OA {metrics['OA']:.4f} F1 {metrics['F1']:.4f}")
            results[ratio].append(metrics)

    save_results(out_dir, results, METRICS)


if __name__ == "__main__":
    main()
