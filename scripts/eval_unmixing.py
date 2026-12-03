"""Low-label spectral unmixing with frozen HyperCLIP features (paper, Tables VI-VIII).

A single affine layer followed by softmax (non-negative, sum-to-one
abundances) is trained on the frozen embeddings with an L1 loss and early
stopping on a 5% validation split. Reports aRMSE and MAE over five splits.

    python scripts/eval_unmixing.py --config configs/unmixing.yaml \
        --dataset urban --checkpoint checkpoints/hyperclip.pt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperclip.data import UNMIXING_DATASETS, build_unmixing_dataset  # noqa: E402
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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(UNMIXING_DATASETS), required=True)
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Pretrained HyperCLIP weights (omit for random initialization).")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--output_dir", type=str, default="outputs/unmixing")
    p.add_argument("--feature", choices=FEATURE_TYPES, default="projected")
    p.add_argument("--ratios", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    p.add_argument("--val_ratio", type=float, default=0.05)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--device", type=str, default=default_device())
    return parse_args_with_config(p)


@torch.inference_mode()
def encode_pixels(model, dataset, args):
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    out = []
    for batch in tqdm(loader, desc="Encoding pixels"):
        out.append(encode_spectra(model, batch["spectrum"].to(args.device),
                                  batch["mask"].float().to(args.device), args.feature).cpu())
    return torch.cat(out).float()


def random_split(n, train_ratio, val_ratio, seed):
    idx = np.random.default_rng(seed).permutation(n)
    n_train = max(1, int(train_ratio * n))
    n_val = max(1, int(val_ratio * n))
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


class LinearUnmixingHead(nn.Module):
    """Affine map from embedding to endmember logits; softmax gives abundances on the simplex."""

    def __init__(self, emb_dim, num_endmembers):
        super().__init__()
        self.linear = nn.Linear(emb_dim, num_endmembers)

    def forward(self, z):
        return torch.softmax(self.linear(z), dim=-1)


def train_head(head, X_tr, Y_tr, X_val, Y_val, args):
    opt_cls = torch.optim.Adam if args.optimizer == "adam" else torch.optim.AdamW
    optimizer = opt_cls(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.L1Loss()

    best_loss, best_state, bad = float("inf"), None, 0
    for _ in range(args.epochs):
        head.train()
        loss = loss_fn(head(X_tr), Y_tr)  # full-batch training
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        head.eval()
        with torch.no_grad():
            val_loss = loss_fn(head(X_val), Y_val).item()

        if val_loss < best_loss:
            best_loss, bad = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    head.load_state_dict(best_state)
    return head


@torch.no_grad()
def evaluate(head, X, Y):
    pred = head(X).cpu().numpy()
    gt = Y.cpu().numpy()
    return {"aRMSE": float(np.sqrt(np.mean((gt - pred) ** 2))),
            "MAE": float(np.mean(np.abs(gt - pred)))}


def main():
    args = parse_args()
    out_dir = Path(args.output_dir) / args.dataset
    save_args(args, out_dir)

    dataset = build_unmixing_dataset(args.dataset, args.data_root)
    model = load_hyperclip(args.checkpoint, args.device)
    X_all = encode_pixels(model, dataset, args)
    Y_all = torch.from_numpy(dataset.abundances).float()

    results = {}
    for ratio in args.ratios:
        results[ratio] = []
        for seed in args.seeds:
            set_seed(seed)
            tr, va, te = random_split(len(X_all), ratio, args.val_ratio, seed)
            dev = args.device
            head = LinearUnmixingHead(X_all.shape[1], Y_all.shape[1]).to(dev)
            head = train_head(head, X_all[tr].to(dev), Y_all[tr].to(dev),
                              X_all[va].to(dev), Y_all[va].to(dev), args)
            metrics = evaluate(head, X_all[te].to(dev), Y_all[te])
            metrics["seed"] = seed
            print(f"ratio {ratio} seed {seed}: aRMSE {metrics['aRMSE']:.6f} MAE {metrics['MAE']:.6f}")
            results[ratio].append(metrics)

    save_results(out_dir, results, ["aRMSE", "MAE"])


if __name__ == "__main__":
    main()
