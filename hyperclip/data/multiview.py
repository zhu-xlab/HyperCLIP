"""Dataset wrappers for contrastive spectral-language training."""

import random

import torch
from torch.utils.data import Dataset

from .augment import augment_spectrum


class ConcatSpectralDataset(Dataset):
    """
    Concatenate multiple spectral datasets (USGS, ECOSTRESS, ...)
    while keeping uniform sampling.
    """

    def __init__(self, datasets):
        self.datasets = datasets
        self.lengths = [len(d) for d in datasets]
        self.cum_lengths = []

        total = 0
        for length in self.lengths:
            total += length
            self.cum_lengths.append(total)

    def __len__(self):
        return self.cum_lengths[-1]

    def _get_dataset_index(self, idx):
        for dataset_idx, cum_len in enumerate(self.cum_lengths):
            if idx < cum_len:
                prev_cum = 0 if dataset_idx == 0 else self.cum_lengths[dataset_idx - 1]
                sample_idx = idx - prev_cum
                return dataset_idx, sample_idx

    def __getitem__(self, idx):
        dataset_idx, sample_idx = self._get_dataset_index(idx)
        return self.datasets[dataset_idx][sample_idx]


class MultiViewSpectralWrapper(Dataset):
    """
    Adds multi-view spectral augmentation for CLIP contrastive learning.
    Works on ANY spectral dataset returning:
        {
            "spectrum": Tensor [bands]
            "mask": Tensor [bands]
            "prompts": List[str]
        }
    """

    def __init__(self, base_dataset, num_views=2, view_prob=1.0, prompt_mode="random"):
        self.base = base_dataset
        self.num_views = num_views
        self.view_prob = view_prob
        self.prompt_mode = prompt_mode

    def __len__(self):
        return len(self.base)

    def _make_views(self, spectrum):
        """
        Create multi-view spectra for contrastive learning.

        View 0  : clean anchor (no augmentation)
        View 1+ : augmented views
        """

        views = []

        # ---- 1) Clean anchor view ----
        views.append(spectrum.clone())

        # ---- 2) Augmented views ----
        for _ in range(self.num_views - 1):
            if random.random() < self.view_prob:
                v = augment_spectrum(spectrum)
            else:
                v = spectrum.clone()

            views.append(v)

        return views

    def _select_prompt(self, prompts):

        # --------------------------------
        # random prompt (training / retrieval)
        # --------------------------------
        if self.prompt_mode == "random":
            return random.choice(prompts)

        # --------------------------------
        # deterministic prompt
        # for visualization / reproducibility
        # --------------------------------
        elif self.prompt_mode == "first":
            return prompts[0]

        else:
            raise ValueError(
                f"Unknown prompt_mode: {self.prompt_mode}"
            )

    def __getitem__(self, idx):
        sample = self.base[idx]

        # skip broken samples
        if sample is None:
            return self.__getitem__(random.randint(0, len(self.base)-1))

        spectrum = sample["spectrum"]
        mask = sample["mask"]
        prompts = sample["prompts"]

        # --------------------------------
        # prompt selection
        # --------------------------------
        text = self._select_prompt(prompts)

        views = self._make_views(spectrum)

        return {
            "spectra": spectrum,   # anchor (optional)
            "views": views,        # augmented views for spectral encoder
            "mask": mask,
            "text": text
        }


def spectral_clip_collate(batch):
    """
    Batch is a list of dicts:
        {
            "spectra": Tensor [bands]
            "views": List[Tensor [bands]] length = V
            "mask": Tensor [bands]
            "text": str
        }
    """

    # remove failed samples if any
    batch = [b for b in batch if b is not None]

    spectra = torch.stack([b["spectra"] for b in batch])
    masks = torch.stack([b["mask"] for b in batch])
    texts = [b["text"] for b in batch]

    # ---- stack multi-views ----
    # batch["views"] is list of list → transpose it
    # from: [B][V][bands]
    # to:   [V][B][bands]
    num_views = len(batch[0]["views"])

    views = []
    for v in range(num_views):
        view_v = torch.stack([b["views"][v] for b in batch])
        views.append(view_v)

    return {
        "spectra": spectra,
        "views": views,     # List of tensors [B, bands]
        "mask": masks,
        "text": texts
    }
