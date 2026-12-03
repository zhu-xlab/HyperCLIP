"""Hyperspectral change detection benchmarks (paper, Table II):
Santa Barbara, Bay Area (AVIRIS) and Hermiston (EO-1 Hyperion).

Each item is one labelled pixel with its pre- and post-change spectra,
harmonized separately to the common 10 nm grid.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset

from .preprocessing import resample_to_10nm_grid


class BiTemporalPixelDataset(Dataset):
    """Labelled pixels of a bi-temporal scene.

    Args:
        spectra_pre, spectra_post: (H, W, B) cubes.
        labels: (H, W) map; pixels with label 0 are unlabelled and dropped.
        targets: per-valid-pixel class index (0..K-1), in ``np.argwhere`` order.
        wavelengths: (B,) band centres in micrometres.
        stratify_labels: labels used to stratify the train/val/test split
            (defaults to ``targets``).
    """

    def __init__(self, spectra_pre, spectra_post, labels, targets, wavelengths, name,
                 stratify_labels=None):
        super().__init__()
        self.spectra_pre = spectra_pre
        self.spectra_post = spectra_post
        self.wavelengths = wavelengths
        self.valid_pixels = np.argwhere(labels > 0)
        self.targets = np.asarray(targets, dtype=np.int64)
        self.stratify_labels = self.targets if stratify_labels is None else np.asarray(stratify_labels)

        self.num_classes = len(np.unique(self.targets))
        self.classes = [f"class_{i}" for i in range(self.num_classes)]

        h, w = labels.shape[:2]
        print(f"{name}: {len(self.valid_pixels)} / {h * w} labelled pixels, "
              f"{self.num_classes} classes")

    def __len__(self):
        return len(self.valid_pixels)

    def __getitem__(self, idx):
        x, y = self.valid_pixels[idx]

        raw_pre = torch.from_numpy(self.spectra_pre[x, y, :]).float()
        raw_post = torch.from_numpy(self.spectra_post[x, y, :]).float()

        spectrum_pre, mask_pre = resample_to_10nm_grid(self.wavelengths, raw_pre)
        spectrum_post, mask_post = resample_to_10nm_grid(self.wavelengths, raw_post)

        return {
            "spectrum_pre": spectrum_pre,
            "mask_pre": mask_pre,
            "spectrum_post": spectrum_post,
            "mask_post": mask_post,
            "label": int(self.targets[idx]),
        }


class AVIRISChangeDataset(BiTemporalPixelDataset):
    """Santa Barbara / Bay Area: 224 AVIRIS bands, ground truth stored under 'HypeRvieW'."""

    def __init__(self, spectra_pre_path, spectra_post_path, labels_path, name="AVIRIS"):
        spectra_pre = loadmat(spectra_pre_path)["HypeRvieW"]
        spectra_post = loadmat(spectra_post_path)["HypeRvieW"]
        labels = loadmat(labels_path)["HypeRvieW"]
        wavelengths = np.linspace(400, 2500, 224, dtype=np.float32) / 1000

        targets = labels[labels > 0] - 1  # shift labels to 0..K-1
        super().__init__(spectra_pre, spectra_post, labels, targets, wavelengths, name)


class HermistonDataset(BiTemporalPixelDataset):
    """Hermiston (EO-1 Hyperion). The 5-class ground truth is converted to
    binary change / no-change.

    Bands B008-B224 are read from the cube; only the 198 radiometrically
    calibrated bands (B008-B057, B077-B224) are kept, and they are sorted by
    wavelength because the VNIR and SWIR detectors overlap around 900 nm.
    """

    def __init__(self, spectra_pre_path, spectra_post_path, labels_path, wavelengths_path):
        bands = pd.read_csv(wavelengths_path)  # rows: B008..B224
        keep = bands["Calibrated"].values.astype(bool)
        order = np.argsort(bands["Wavelength_nm"].values[keep], kind="stable")
        band_idx = np.flatnonzero(keep)[order]
        wavelengths = bands["Wavelength_nm"].values[band_idx] / 1000

        spectra_pre = loadmat(spectra_pre_path)["HypeRvieW"][:, :, 7:224][:, :, band_idx]
        spectra_post = loadmat(spectra_post_path)["HypeRvieW"][:, :, 7:224][:, :, band_idx]
        labels = loadmat(labels_path)["gt5clasesHermiston"]

        class_labels = labels[labels > 0] - 1
        targets = (class_labels > 0).astype(np.int64)
        # splits are stratified on the original 5 classes
        super().__init__(spectra_pre, spectra_post, labels, targets, wavelengths, "Hermiston",
                         stratify_labels=class_labels)


# File locations relative to <data_root>/.
# The Hyperion band table for Hermiston is shipped with this repository (resources/).
_REPO_ROOT = Path(__file__).resolve().parents[2]
HERMISTON_WAVELENGTHS = _REPO_ROOT / "resources" / "hyperion_band_wavelengths_B008_B224.csv"

CHANGE_DETECTION_DATASETS = {
    "santa_barbara": lambda root: AVIRISChangeDataset(
        root / "santa_barbara/barbara_2013.mat",
        root / "santa_barbara/barbara_2014.mat",
        root / "santa_barbara/barbara_gtChanges.mat",
        name="Santa Barbara",
    ),
    "bay_area": lambda root: AVIRISChangeDataset(
        root / "bay_area/Bay_Area_2013.mat",
        root / "bay_area/Bay_Area_2015.mat",
        root / "bay_area/bayArea_gtChanges2.mat",
        name="Bay Area",
    ),
    "hermiston": lambda root: HermistonDataset(
        root / "hermiston/hermiston2004.mat",
        root / "hermiston/hermiston2007.mat",
        root / "hermiston/rdChangesHermiston_5classes.mat",
        HERMISTON_WAVELENGTHS,
    ),
}


def build_change_detection_dataset(name, data_root):
    return CHANGE_DETECTION_DATASETS[name](Path(data_root))
