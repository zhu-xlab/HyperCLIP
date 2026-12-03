"""Spectral harmonization shared by all datasets.

Every spectrum is resampled to a common 10 nm grid (400-2500 nm, 211 bands),
smoothed with a Savitzky-Golay filter, and standardized (mean-std) over its
valid bands. A binary band mask marks which grid positions are covered by the
sensor, so that unavailable bands are excluded from self-attention.
"""

import numpy as np
import torch
from scipy.signal import savgol_filter

# Fixed spectral grid: 0.4-2.5 um, step 0.01 um (10 nm) -> 211 bands
TARGET_WAVELENGTHS = torch.arange(0.4, 2.5 + 1e-6, 0.01)
NUM_BANDS = len(TARGET_WAVELENGTHS)


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def apply_savgol_smoothing(spectrum, mask, window_length=5, polyorder=2):
    """Apply Savitzky-Golay smoothing, replacing values only on valid bands."""
    valid_idx = mask.astype(bool)

    if valid_idx.sum() < window_length:
        return spectrum  # not enough data to smooth

    smoothed = spectrum.copy()
    smoothed_full = savgol_filter(spectrum, window_length, polyorder)
    smoothed[valid_idx] = smoothed_full[valid_idx]

    return smoothed


def resample_to_10nm_grid(wavelengths, reflectance):
    """Resample, smooth and standardize one spectrum.

    Args:
        wavelengths: band centres in micrometres (array or tensor, ascending).
        reflectance: reflectance values for these bands (array or tensor).

    Returns:
        spectrum: float tensor [211], standardized over valid bands.
        mask:     float tensor [211], 1 where the band is covered by the sensor.
    """
    target = TARGET_WAVELENGTHS.numpy()
    wl = _to_numpy(wavelengths)
    refl = _to_numpy(reflectance)

    resampled = np.interp(target, wl, refl)

    # validity mask: grid positions inside the sensor's spectral range
    mask = np.zeros_like(target, dtype=np.float32)
    mask[(target >= wl.min()) & (target <= wl.max())] = 1.0

    resampled = apply_savgol_smoothing(resampled, mask)

    # standardize using valid bands only
    valid_vals = resampled[mask == 1]
    if len(valid_vals) > 1:
        mean = valid_vals.mean()
        std = valid_vals.std() + 1e-8
        resampled = (resampled - mean) / std
    else:
        resampled = resampled * 0  # fallback safety

    return torch.from_numpy(resampled).float(), torch.from_numpy(mask).float()
