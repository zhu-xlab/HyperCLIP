"""Hyperspectral classification benchmarks (paper, Table II).

Toulouse, Pavia Center, Salinas, Kennedy Space Center (KSC) and Botswana.
Each item is one labelled pixel harmonized to the common 10 nm grid.
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset

from .preprocessing import resample_to_10nm_grid


# ---------------------------------------------------------------------------
# Generic labelled-pixel dataset for .mat scenes
# ---------------------------------------------------------------------------
class MatPixelDataset(Dataset):
    """Labelled pixels from a (H, W, B) .mat cube; unlabelled pixels (0) are dropped."""

    def __init__(self, spectra_path, labels_path, spectra_key, labels_key, wavelengths):
        super().__init__()
        print(f"Loading {Path(spectra_path).name} ...")

        self.spectra = loadmat(spectra_path)[spectra_key]
        self.labels = loadmat(labels_path)[labels_key]
        self.wavelengths = wavelengths

        self.height, self.width, self.num_bands = self.spectra.shape
        if self.num_bands != len(self.wavelengths):
            raise ValueError(
                f"{spectra_key}: cube has {self.num_bands} bands but "
                f"{len(self.wavelengths)} wavelengths are defined"
            )

        valid_mask = self.labels != 0
        self.spectra = self.spectra[valid_mask]
        self.labels = self.labels[valid_mask] - 1

        self.num_classes = len(np.unique(self.labels))
        self.classes = [f"class_{i}" for i in range(self.num_classes)]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        spectrum, mask = resample_to_10nm_grid(self.wavelengths, self.spectra[idx])
        return {"spectrum": spectrum, "mask": mask, "label": int(self.labels[idx])}


def _linspace_um(start_nm, end_nm, n):
    return np.linspace(start_nm, end_nm, n, dtype=np.float32) / 1000


class PaviaCenterDataset(MatPixelDataset):
    """ROSIS, 102 bands, 430-860 nm."""

    def __init__(self, spectra_path, labels_path):
        super().__init__(spectra_path, labels_path, "pavia", "pavia_gt",
                         _linspace_um(430, 860, 102))


class SalinasDataset(MatPixelDataset):
    """AVIRIS, corrected cube (204 of 224 bands; water-absorption bands removed)."""

    def __init__(self, spectra_path, labels_path):
        raw = _linspace_um(400, 2500, 224)
        keep = np.ones_like(raw, dtype=bool)
        keep[list(range(107, 113)) + list(range(154, 168))] = False
        super().__init__(spectra_path, labels_path, "salinas_corrected", "salinas_gt", raw[keep])


class KSCDataset(MatPixelDataset):
    """AVIRIS, 176 of 224 bands retained."""

    def __init__(self, spectra_path, labels_path):
        raw = _linspace_um(400, 2500, 224)
        keep = np.concatenate([np.arange(4, 103), np.arange(113, 152), np.arange(167, 205)])
        super().__init__(spectra_path, labels_path, "KSC", "KSC_gt", raw[keep])


class BotswanaDataset(MatPixelDataset):
    """EO-1 Hyperion, 145 of 242 bands retained."""

    def __init__(self, spectra_path, labels_path):
        raw = _linspace_um(400, 2500, 242)
        keep = np.zeros_like(raw, dtype=bool)
        keep[list(range(10, 56)) + list(range(82, 98)) + list(range(102, 120))
             + list(range(134, 165)) + list(range(187, 221))] = True
        super().__init__(spectra_path, labels_path, "Botswana", "Botswana_gt", raw[keep])


# ---------------------------------------------------------------------------
# Toulouse
# ---------------------------------------------------------------------------
TOULOUSE_LABELS_RAW = {
    1: "orange tile", 2: "dark tile", 3: "slate", 4: "clear fiber cement",
    5: "dark fiber cement", 6: "dark sheet metal", 7: "clear painted sheet metal",
    8: "dark asphalt", 9: "red asphalt", 10: "beige asphalt",
    11: "green painted asphalt", 12: "white road marking", 13: "cement",
    14: "brown paving stone", 15: "clear paving stone", 16: "clear plastic cover",
    17: "synthetic track", 18: "synthetic grass", 19: "healthy grass",
    20: "stressed grass", 21: "tree", 22: "bare soil", 23: "gravels", 24: "rocks",
    25: "green porous concrete", 26: "red porous concrete", 27: "seaweed",
    28: "water swimming pool", 29: "water", 30: "sorgho", 31: "wheat",
    32: "field bean",
}
TOULOUSE_ID_TO_INDEX = {label_id: i for i, label_id in enumerate(sorted(TOULOUSE_LABELS_RAW))}
TOULOUSE_CLASSES = [TOULOUSE_LABELS_RAW[label_id] for label_id in sorted(TOULOUSE_LABELS_RAW)]
TOULOUSE_IGNORE_LABEL = 40


def load_toulouse_wavelengths(metadata_path):
    """Wavelengths (um) of the bands kept in the Toulouse pixel files."""
    df = pd.read_csv(metadata_path, sep=r"\s+", engine="python")
    good_bands = df[df["BadBandList"] == True]  # noqa: E712
    return torch.tensor(good_bands["Wavelength"].values).float()


class ToulouseDataset(Dataset):
    """Toulouse Hyperspectral Data Set (AisaFENIX), labelled pixels.

    Expects the pixel HDF5 files exported with the dataset's official toolkit
    (``data`` arrays of shape [N, 1, B] and [N, 1]) and ``tlse_metadata.txt``.
    """

    def __init__(self, spectra_hdf5, labels_hdf5, metadata_txt):
        super().__init__()
        print("Loading Toulouse HDF5 files ...")

        with h5py.File(spectra_hdf5, "r") as f:
            raw_spectra = f["data"][:].squeeze(1)
        with h5py.File(labels_hdf5, "r") as f:
            labels = f["data"][:].squeeze(1)

        valid = labels != TOULOUSE_IGNORE_LABEL
        self.raw_spectra = raw_spectra[valid]
        self.labels = np.array([TOULOUSE_ID_TO_INDEX[int(v)] for v in labels[valid]])

        self.classes = TOULOUSE_CLASSES
        self.num_classes = len(self.classes)
        self.wavelengths = load_toulouse_wavelengths(metadata_txt)

        print(f"Toulouse pixels loaded: {len(self.raw_spectra)} ({self.num_classes} classes)")

    def __len__(self):
        return len(self.raw_spectra)

    def __getitem__(self, idx):
        raw_spec = torch.from_numpy(self.raw_spectra[idx]).float()
        spectrum, mask = resample_to_10nm_grid(self.wavelengths, raw_spec)
        return {"spectrum": spectrum, "mask": mask, "label": int(self.labels[idx])}


# ---------------------------------------------------------------------------
# Registry: file locations relative to <data_root>/
# ---------------------------------------------------------------------------
CLASSIFICATION_DATASETS = {
    "toulouse": (ToulouseDataset, [
        "toulouse/data_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5",
        "toulouse/labels_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5",
        "toulouse/tlse_metadata.txt",
    ]),
    "pavia_center": (PaviaCenterDataset, ["pavia_center/Pavia.mat", "pavia_center/Pavia_gt.mat"]),
    "salinas": (SalinasDataset, ["salinas/Salinas_corrected.mat", "salinas/Salinas_gt.mat"]),
    "ksc": (KSCDataset, ["ksc/KSC.mat", "ksc/KSC_gt.mat"]),
    "botswana": (BotswanaDataset, ["botswana/Botswana.mat", "botswana/Botswana_gt.mat"]),
}


def build_classification_dataset(name, data_root):
    cls, files = CLASSIFICATION_DATASETS[name]
    return cls(*[str(Path(data_root) / f) for f in files])
