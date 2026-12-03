"""Strip a training checkpoint down to model weights for release.

Removes optimizer/scaler states and pickled config objects, so the result
loads with ``torch.load(..., weights_only=True)``.

    python tools/export_weights.py checkpoints/stage2/checkpoint_epoch_200.pt hyperclip_vitb32.pt
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperclip.utils import extract_state_dict, load_checkpoint  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()

    state_dict = extract_state_dict(load_checkpoint(args.checkpoint))
    state_dict = {k: v.detach().cpu() for k, v in state_dict.items()}
    torch.save({"model_state_dict": state_dict}, args.output)

    n_params = sum(v.numel() for v in state_dict.values())
    print(f"Saved {len(state_dict)} tensors ({n_params / 1e6:.1f}M values) to {args.output}")


if __name__ == "__main__":
    main()
