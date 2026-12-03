"""Stage-2 synthetic mixtures: k in {2,3,4} pure spectra linearly mixed with
Dirichlet(1) abundances, paired with compositional text prompts."""

import random
import re
import numpy as np
import torch
from torch.utils.data import Dataset


# =====================================================
# text parsing helpers
# =====================================================

def _last_word(text):
    words = re.findall(r"[A-Za-z\-]+", text.lower())
    return " ".join(words[4:]) if len(words) > 0 else None


def _second_last_word(text):
    words = re.findall(r"[A-Za-z\-]+", text.lower())
    return " ".join(words[4:-1]) if len(words) >= 2 else None


# =====================================================
# extract metadata from Stage-1 prompts (USGS + ECOSTRESS)
# =====================================================

def extract_material_metadata(prompt_list):
    """
    Extract material metadata from Stage-1 prompts.

    USGS → 7 prompts
    ECOSTRESS → 8 prompts
    """

    n = len(prompt_list)

    meta = {
        "name": None,
        "class": None,
        "type": None,
    }

    # ---------------- USGS ----------------
    if n == 7:
        meta["class"] = _last_word(prompt_list[0])
        meta["name"] = _last_word(prompt_list[2])
        meta["type"] = meta["class"]

    # ---------------- ECOSTRESS ----------------
    elif n == 8:
        meta["class"] = _second_last_word(prompt_list[0])
        meta["type"] = _last_word(prompt_list[2])
        meta["name"] = _last_word(prompt_list[4])

    # fallback safety
    else:
        meta["name"] = _last_word(prompt_list[0])
        meta["class"] = meta["name"]
        meta["type"] = meta["name"]

    if meta["name"] is None:
        meta["name"] = "material"
    if meta["class"] is None:
        meta["class"] = meta["name"]
    if meta["type"] is None:
        meta["type"] = meta["class"]

    return meta


# =====================================================
# spectrum mixing utilities
# =====================================================
def sample_abundances(k, alpha=1.0):
    if isinstance(alpha, (int, float)):
        alpha = np.ones(k) * alpha
    return np.random.dirichlet(alpha)


def mix_spectra(spectra_list, abundances):
    mixed = np.zeros_like(spectra_list[0], dtype=np.float32)
    for s, a in zip(spectra_list, abundances):
        mixed += a * s
    return mixed


def mix_masks(mask_list):
    """Intersection of valid spectral bands"""
    mixed_mask = np.ones_like(mask_list[0])
    for m in mask_list:
        mixed_mask = mixed_mask * m
    return mixed_mask


# =====================================================
# mixture prompt generator (minimal version)
# =====================================================

class SimpleMixturePromptGenerator:

    def _names(self, metas):
        return [m["name"] for m in metas]

    def _classes(self, metas):
        return [m["class"] for m in metas]

    def quantitative(self, metas, abund):
        names = self._names(metas)
        parts = [f"{a:.2f} {n}" for n, a in zip(names, abund)]
        return "spectral mixture of " + " + ".join(parts)

    def compositional(self, metas):
        names = self._names(metas)
        if len(names) == 2:
            return f"{names[0]} mixed with {names[1]}"
        return "mixed materials: " + ", ".join(names)

    def class_level(self, metas):
        classes = self._classes(metas)
        return "mixture of " + ", ".join(classes)

    def natural(self, metas):
        names = self._names(metas)
        return "hyperspectral pixel containing " + ", ".join(names)

    def generate(self, metas, abundances):
        return [
            self.quantitative(metas, abundances),
            self.compositional(metas),
            self.class_level(metas),
            self.natural(metas),
        ]


# =====================================================
# synthetic mixture dataset
# =====================================================

class SyntheticMixtureDataset(Dataset):
    """
    Direct sampling from merged dataset (no bank).

    Returns:
        {
            "spectrum": Tensor[bands],
            "mask": Tensor[bands],
            "prompts": List[str]
        }
    """

    def __init__(self, merged_dataset, max_k=4, alpha=1.0):
        self.dataset = merged_dataset
        self.max_k = max_k
        self.alpha = alpha
        self.prompt_gen = SimpleMixturePromptGenerator()

    def __len__(self):
        return 10**7

    def __getitem__(self, idx):

        # ---------------- sample random materials ----------------
        k = random.randint(2, self.max_k)

        indices = random.sample(range(len(self.dataset)), k)
        samples = [self.dataset[i] for i in indices]

        spectra_list = [s["spectrum"].numpy() for s in samples]
        mask_list = [s["mask"].numpy() for s in samples]
        prompts_list = [s["prompts"] for s in samples]

        # extract metadata from original prompts
        metas = [extract_material_metadata(p) for p in prompts_list]

        # ---------------- mixing ----------------
        abundances = sample_abundances(k, self.alpha)
        mixed_spec = mix_spectra(spectra_list, abundances)
        mixed_mask = mix_masks(mask_list)

        # ---------------- prompts ----------------
        prompts = self.prompt_gen.generate(metas, abundances)

        return {
            "spectrum": torch.tensor(mixed_spec, dtype=torch.float32),
            "mask": torch.tensor(mixed_mask, dtype=torch.float32),
            "prompts": prompts
        }
