"""ECOSTRESS Spectral Library (ecospeclib-all)."""

from pathlib import Path
from typing import List

import torch
from torch.utils.data import Dataset

from .preprocessing import resample_to_10nm_grid

MIN_WL, MAX_WL = 0.4, 2.5
HEADER_LINES = 21


def parse_ecostress_spectrum(filepath):
    """Parse one ECOSTRESS file and return (spectrum [211], mask [211]) or None."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        return None

    wavelengths, reflectance = [], []

    for line in lines[HEADER_LINES:]:
        parts = line.strip().split()
        if len(parts) < 2:
            break

        try:
            wl = float(parts[0])
            refl = float(parts[1])
        except ValueError:
            break

        if MIN_WL <= wl <= MAX_WL:
            wavelengths.append(wl)
            reflectance.append(refl)

    if len(wavelengths) < 2:
        return None

    wl = torch.tensor(wavelengths)
    refl = torch.tensor(reflectance)

    # sort by wavelength (some files are stored in descending order)
    idx = torch.argsort(wl)
    wl, refl = wl[idx], refl[idx]

    return resample_to_10nm_grid(wl, refl)


def load_prompt_file(prompt_path) -> List[str]:
    """Read a prompt file where prompts are separated by 'Prompt X:' lines."""
    prompts = []
    current = []

    with open(prompt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line.startswith("Prompt"):
                if current:
                    prompts.append(" ".join(current))
                    current = []
                continue

            if line:
                current.append(line)

    if current:
        prompts.append(" ".join(current))

    return prompts


class ECOSTRESSDataset(Dataset):
    """Pure-material spectra and text prompts from the ECOSTRESS library.

    Args:
        spectra_dir: path to ``ecospeclib-all``.
        prompts_dir: output folder of ``tools/generate_prompts_ecostress.py``.

    Returns dicts with ``spectrum`` [211], ``mask`` [211] and ``prompts`` (list of str).
    """

    def __init__(self, spectra_dir, prompts_dir):
        self.samples = self._match_files(Path(spectra_dir), Path(prompts_dir))
        print(f"[ECOSTRESS] Loaded samples: {len(self.samples)}")

    @staticmethod
    def _match_files(spectra_dir, prompts_dir):
        samples = []

        for spec_file in sorted(spectra_dir.glob("*.txt")):
            prompt_file = prompts_dir / f"{spec_file.stem}_prompts.txt"

            if not prompt_file.exists():
                continue

            if parse_ecostress_spectrum(spec_file) is None:
                continue  # skip files without usable 0.4-2.5 um data

            samples.append((spec_file, prompt_file))

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        spec_path, prompt_path = self.samples[idx]

        spectrum, mask = parse_ecostress_spectrum(spec_path)
        prompts = load_prompt_file(prompt_path)

        return {
            "spectrum": spectrum,
            "mask": mask,
            "prompts": prompts,
        }
