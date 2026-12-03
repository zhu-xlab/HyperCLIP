"""USGS Spectral Library Version 7 (splib07b, convolved to ASD resolution)."""

import os
from pathlib import Path

import numpy as np
import torch
from scipy.signal import savgol_filter
from torch.utils.data import Dataset

from .preprocessing import TARGET_WAVELENGTHS

# Wavelength file shipped with ASCIIdata_splib07b_cvASD; shared by all spectra.
USGS_WAVELENGTH_FILE = "s07_ASD_Wavelengths_ASD_0.35-2.5_microns_2151_ch.txt"


def apply_savgol_smoothing(spectrum, mask, window_length=5, polyorder=2):
    spectrum_np = spectrum.numpy().copy()
    mask_np = mask.numpy().astype(bool)

    if mask_np.sum() < window_length:
        return spectrum

    smoothed_full = savgol_filter(spectrum_np, window_length, polyorder)

    out = spectrum_np.copy()
    out[mask_np] = smoothed_full[mask_np]

    return torch.from_numpy(out).float()


def _read_usgs_column(filepath):
    """Read a single-column USGS ASCII file (first line is a header)."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    return torch.tensor([float(x) for x in lines[2:-1]])


def parse_usgs_spectrum(filepath, wavelengths_path):
    """Return (wavelengths [um], reflectance) for one USGS spectrum file."""
    spectrum = _read_usgs_column(filepath)
    wavelengths = _read_usgs_column(wavelengths_path)
    return wavelengths, spectrum


def resample_with_mask(wl, refl):
    target = TARGET_WAVELENGTHS.numpy()

    resampled = torch.from_numpy(np.interp(target, wl.numpy(), refl.numpy())).float()

    mask = torch.zeros_like(TARGET_WAVELENGTHS)
    mask[(TARGET_WAVELENGTHS >= wl.min()) & (TARGET_WAVELENGTHS <= wl.max())] = 1.0

    return resampled, mask


def normalize_valid(x, mask):
    valid = x[mask.bool()]
    if len(valid) < 2:
        return x

    return (x - valid.mean()) / (valid.std() + 1e-8)


class USGSDataset(Dataset):
    """Pure-material spectra and text prompts from the USGS library.

    Args:
        spectra_dir: path to ``ASCIIdata_splib07b_cvASD`` (contains the
            ``ChapterX_...`` folders and the ASD wavelength file).
        prompts_dir: output folder of ``tools/generate_prompts_usgs.py``.

    Returns dicts with ``spectrum`` [211], ``mask`` [211] and ``prompts`` (list of str).
    """

    def __init__(self, spectra_dir, prompts_dir):
        self.wavelengths_path = Path(spectra_dir) / USGS_WAVELENGTH_FILE
        if not self.wavelengths_path.exists():
            raise FileNotFoundError(
                f"USGS wavelength file not found: {self.wavelengths_path}"
            )

        self.samples = []

        for class_name in sorted(os.listdir(spectra_dir)):
            class_spec_dir = Path(spectra_dir) / class_name
            class_prompt_dir = Path(prompts_dir) / class_name

            if not class_prompt_dir.exists():
                continue

            for file in sorted(class_spec_dir.glob("*.txt")):
                prompt_file = class_prompt_dir / f"{file.stem}_prompts.txt"

                if not prompt_file.exists():
                    continue

                self.samples.append((file, prompt_file))

        print(f"[USGS] Loaded samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        spec_path, prompt_path = self.samples[idx]

        wl, refl = parse_usgs_spectrum(spec_path, self.wavelengths_path)

        spectrum, mask = resample_with_mask(wl, refl)
        spectrum = apply_savgol_smoothing(spectrum, mask)
        spectrum = normalize_valid(spectrum, mask)

        with open(prompt_path, "r") as f:
            prompt_list = [line.strip().split(": ", 1)[-1] for line in f.readlines()]

        return {
            "spectrum": spectrum,
            "mask": mask,
            "prompts": prompt_list,
        }
