"""HyperCLIP curriculum pretraining.

Stage 1  material-level alignment on pure library spectra (USGS + ECOSTRESS).
Stage 2  compositional alignment on synthetic mixtures, initialized from Stage 1.

    python scripts/pretrain.py --config configs/pretrain_stage1.yaml
    python scripts/pretrain.py --config configs/pretrain_stage2.yaml \
        --init_checkpoint checkpoints/stage1/checkpoint_epoch_1000.pt
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperclip.data import (  # noqa: E402
    ConcatSpectralDataset,
    ECOSTRESSDataset,
    MultiViewSpectralWrapper,
    SyntheticMixtureDataset,
    USGSDataset,
    spectral_clip_collate,
)
from hyperclip.models import build_hyperclip  # noqa: E402
from hyperclip.utils import (  # noqa: E402
    default_device,
    extract_state_dict,
    load_checkpoint,
    parse_args_with_config,
    save_args,
    set_seed,
)

logger = logging.getLogger("pretrain")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, choices=[1, 2], default=1)
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--output_dir", type=str, default="checkpoints/stage1")
    p.add_argument("--init_checkpoint", type=str, default=None,
                   help="Weights to start from (Stage 2: the Stage-1 checkpoint).")

    # optimization (paper, Sec. IV-C)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--steps_per_epoch", type=int, default=None,
                   help="Fixed number of steps per epoch (Stage 2: mixtures are sampled on the fly). "
                        "If unset, one epoch is one pass over the dataset.")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--num_views", type=int, default=3)
    p.add_argument("--max_components", type=int, default=4, help="Stage 2: k in {2..max_components}")
    p.add_argument("--dirichlet_alpha", type=float, default=1.0)

    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--save_every", type=int, default=50, help="Save a checkpoint every N epochs.")
    p.add_argument("--log_every", type=int, default=50, help="Stage 2: log every N steps.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=default_device())
    return parse_args_with_config(p)


def build_dataset(args):
    root = Path(args.data_root)
    usgs = USGSDataset(root / "usgs/ASCIIdata_splib07b_cvASD", root / "usgs/prompts")
    eco = ECOSTRESSDataset(root / "ecostress/ecospeclib-all", root / "ecostress/prompts")
    dataset = ConcatSpectralDataset([usgs, eco])
    print(f"Pure library spectra: {len(dataset)}")

    if args.stage == 2:
        dataset = SyntheticMixtureDataset(dataset, max_k=args.max_components, alpha=args.dirichlet_alpha)

    return MultiViewSpectralWrapper(dataset, num_views=args.num_views, view_prob=1.0)


def batches(loader, steps_per_epoch):
    """One epoch of batches: a full pass, or a fixed number of steps (re-iterating if needed)."""
    if steps_per_epoch is None:
        yield from loader
        return
    step = 0
    while True:
        for batch in loader:
            if step == steps_per_epoch:
                return
            yield batch
            step += 1


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    save_args(args, out_dir)

    loader = DataLoader(
        build_dataset(args),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        drop_last=True,
        collate_fn=spectral_clip_collate,
    )

    model = build_hyperclip().to(args.device)
    if args.init_checkpoint:
        model.load_state_dict(extract_state_dict(load_checkpoint(args.init_checkpoint)))
        logger.info(f"Initialized from {args.init_checkpoint}")
    elif args.stage == 2:
        logger.warning("Stage 2 without --init_checkpoint: the paper initializes Stage 2 from Stage 1.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_amp = args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(1, args.epochs + 1):
        model.train()
        model.text_encoder.eval()  # frozen CLIP text encoder
        running_loss, num_steps = 0.0, 0

        for step, batch in enumerate(batches(loader, args.steps_per_epoch), start=1):
            views = [v.to(args.device) for v in batch["views"]]  # V x [B, 211]
            mask = batch["mask"].to(args.device)                   # [B, 211]
            texts = batch["text"]                                  # B prompts
            V, B = len(views), mask.shape[0]

            # all views in one batch; every view of sample i is a positive for text i
            spectra = torch.cat(views, dim=0)                       # [V*B, 211]
            masks = mask.repeat(V, 1)                               # [V*B, 211]
            view_ids = torch.arange(B, device=args.device).repeat(V)

            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss, _, _, _ = model(spectra, masks, texts, view_ids)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            num_steps += 1

            if args.steps_per_epoch is not None and step % args.log_every == 0:
                logger.info(f"Epoch {epoch}/{args.epochs} step {step}/{args.steps_per_epoch} "
                            f"loss {running_loss / num_steps:.6f}")

        avg_loss = running_loss / max(num_steps, 1)
        logger.info(f"Epoch {epoch}/{args.epochs}  loss {avg_loss:.6f}")

        if epoch % args.save_every == 0 or epoch == args.epochs:
            path = out_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save({
                "epoch": epoch,
                "stage": args.stage,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "avg_loss": avg_loss,
            }, path)
            logger.info(f"Saved {path}")


if __name__ == "__main__":
    main()
