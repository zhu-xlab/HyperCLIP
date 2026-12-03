"""Spectral augmentations used to create multiple views of each spectrum.

Simulates illumination scaling, sensor noise, brightness shifts, structured
band dropout and mild spectral smoothing (paper, Sec. IV-A).
"""

import torch
import torch.nn.functional as F


def add_gaussian_noise(x, sigma=0.01):
    """
    Simulates sensor noise.
    sigma ~ 0.005–0.02 typical for reflectance data
    """
    noise = torch.randn_like(x) * sigma
    return x + noise


def illumination_scaling(x, scale_range=(0.9, 1.1)):
    """
    Simulates solar illumination / albedo variation.
    Keeps spectral shape but changes amplitude.
    """
    scale = torch.empty(1, device=x.device).uniform_(*scale_range)
    return x * scale


def brightness_shift(x, shift_range=(-0.02, 0.02)):
    """
    Simulates atmospheric path radiance / baseline offset.
    """
    shift = torch.empty(1, device=x.device).uniform_(*shift_range)
    return x + shift


def spectral_smoothing(x, kernel_size=5, sigma=1.0):
    """
    Simulates lower spectral resolution / atmospheric smoothing
    using 1D Gaussian convolution.

    Supports:
        x shape [N]
        x shape [B, N]
    """

    # ---- ensure batched shape ----
    single_sample = False
    if x.dim() == 1:
        x = x.unsqueeze(0)   # -> [1, N]
        single_sample = True

    B, N = x.shape
    device = x.device

    # kernel must be odd
    if kernel_size % 2 == 0:
        kernel_size += 1

    half = kernel_size // 2

    # if spectrum shorter than kernel, shrink kernel safely
    if N <= kernel_size:
        kernel_size = max(3, N // 2 * 2 + 1)
        half = kernel_size // 2

    # ---- build gaussian kernel ----
    grid = torch.arange(kernel_size, device=device).float() - half
    kernel = torch.exp(-(grid ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1, 1, -1)  # [1,1,K]

    # ---- apply convolution ----
    x_ = x.unsqueeze(1)             # [B,1,N]
    x_ = F.pad(x_, (half, half), mode="reflect")
    x_ = F.conv1d(x_, kernel)       # [B,1,N]
    x_ = x_.squeeze(1)              # [B,N]

    # ---- restore original shape ----
    if single_sample:
        x_ = x_.squeeze(0)

    return x_


def band_dropout(x, drop_prob=0.1, structured=True):
    """
    Simulates missing / unreliable spectral bands.

    Supports:
        x shape [N]   → single spectrum
        x shape [B,N] → batch of spectra

    structured=True → contiguous band dropout (sensor-like)
    """

    # --- ensure batched shape ---
    single_sample = False
    if x.dim() == 1:
        x = x.unsqueeze(0)   # [1, N]
        single_sample = True

    B, N = x.shape
    out = x.clone()

    if structured:
        for i in range(B):
            if torch.rand(1) < drop_prob:
                # choose realistic contiguous band gap
                max_len = min(20, N // 4)
                min_len = min(5, max_len)

                length = torch.randint(min_len, max_len + 1, (1,)).item()
                start = torch.randint(0, N - length, (1,)).item()

                out[i, start:start + length] = 0.0

    else:
        mask = (torch.rand_like(out) > drop_prob).float()
        out = out * mask

    # --- restore original shape ---
    if single_sample:
        out = out.squeeze(0)

    return out


def augment_spectrum(x):
    """
    Main augmentation function used in dataset.
    Produces one augmented view.
    """

    x = x.clone()

    # --- physical invariances ---
    x = illumination_scaling(x, (0.95, 1.05))  # slightly reduced
    x = add_gaussian_noise(x, sigma=0.005)  # reduced noise
    x = brightness_shift(x, (-0.005, 0.005))  # reduced shift

    # --- structural robustness ---
    x = band_dropout(x, drop_prob=0.03, structured=True)

    # --- mild spectral smoothing ---
    x = spectral_smoothing(x, kernel_size=5, sigma=0.8)

    return x
