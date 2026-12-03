# HyperCLIP: Spectral-Language Representation Learning for Hyperspectral Data

Official PyTorch implementation of

> **HyperCLIP: Spectral-Language Representation Learning for Hyperspectral Data**
> Xiangyu Zhao, Zhitong Xiong, Xiao Xiang Zhu
> *IEEE Transactions on Geoscience and Remote Sensing*, 2026. DOI: [10.1109/TGRS.2026.3756845](https://doi.org/10.1109/TGRS.2026.3756845)

HyperCLIP aligns hyperspectral spectra with natural-language descriptions in a shared embedding space. A Transformer spectral encoder with wavelength-based positional encoding is trained against a frozen CLIP ViT-B/32 text encoder using a two-stage curriculum:

1. **Stage 1 – material-level alignment** on pure spectra from the USGS and ECOSTRESS spectral libraries, paired with prompts generated from their metadata.
2. **Stage 2 – compositional alignment** on synthetic linear mixtures of 2–4 materials (Dirichlet abundances) paired with compositional prompts, initialized from Stage 1.

All spectra are harmonized to a common 10 nm grid (400–2500 nm, 211 bands) with a band mask, so one model handles sensors with different spectral coverage. The frozen embeddings are evaluated on few-shot classification, spectral unmixing and change detection.

## Repository structure

```
HyperCLIP/
├── hyperclip/                  # Python package
│   ├── models/                 # spectral encoder, HyperCLIP (spectral + CLIP text)
│   ├── data/                   # spectral libraries, synthetic mixtures, augmentation,
│   │                           # downstream datasets, 10 nm harmonization
│   └── utils.py                # config, checkpoints, feature extraction
├── scripts/
│   ├── pretrain.py             # Stage 1 / Stage 2 pretraining
│   ├── eval_classification.py  # Tables III–V
│   ├── eval_unmixing.py        # Tables VI–VIII
│   ├── eval_change_detection.py# Tables IX–XI
│   ├── analysis_stage1.py      # Figs. 4–5
│   └── analysis_stage2.py      # Figs. 6–7, Table XIII
├── tools/
│   ├── generate_prompts_usgs.py
│   ├── generate_prompts_ecostress.py
│   └── export_weights.py       # strip a training checkpoint to weights only
├── configs/                    # hyperparameters used in the paper
└── resources/                  # small auxiliary files (e.g. Hermiston wavelengths)
```

## Installation

```bash
git clone https://github.com/zhu-xlab/HyperCLIP.git
cd HyperCLIP
conda create -n hyperclip python=3.10 -y
conda activate hyperclip
pip install -r requirements.txt
```

The CLIP ViT-B/32 text encoder weights are downloaded automatically by `open_clip` on first use.

## Data

No data is redistributed in this repository. Download each dataset from its original source and place it under `data/` (or pass `--data_root`):

| Dataset | Used for | Source |
|---|---|---|
| USGS Spectral Library v7 (`ASCIIdata_splib07b_cvASD`) | Pretraining | [USGS data release](https://doi.org/10.5066/F7RR1WDJ) |
| ECOSTRESS Spectral Library v1.0 (all spectra) | Pretraining | [speclib.jpl.nasa.gov](https://speclib.jpl.nasa.gov/download) |
| Toulouse | Classification | [Toulouse Hyperspectral Data Set](https://www.toulouse-hyperspectral-data-set.com) |
| Pavia Center, Salinas, KSC, Botswana | Classification | [GIC, Univ. of the Basque Country](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) |
| Samson, Jasper Ridge, Urban | Unmixing | Ground truths by F. Zhu, e.g. via [rslab.ut.ac.ir/data](https://rslab.ut.ac.ir/data) |
| Santa Barbara, Bay Area, Hermiston | Change detection | [CiTIUS change detection datasets](https://citius.usc.es/t/17) |

Expected layout:

```
data/
├── usgs/
│   ├── ASCIIdata_splib07b_cvASD/     # ChapterX_* folders + s07_ASD_Wavelengths_*.txt
│   └── prompts/                      # generated, see below
├── ecostress/
│   ├── ecospeclib-all/               # *.txt spectra
│   └── prompts/                      # generated, see below
├── toulouse/
│   ├── data_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5
│   ├── labels_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5
│   └── tlse_metadata.txt
├── pavia_center/   Pavia.mat, Pavia_gt.mat
├── salinas/        Salinas_corrected.mat, Salinas_gt.mat
├── ksc/            KSC.mat, KSC_gt.mat
├── botswana/       Botswana.mat, Botswana_gt.mat
├── samson/         Data_Matlab/samson_1.mat, GroundTruth/end3.mat
├── jasper_ridge/   jasperRidge2_F224_2.mat, GroundTruth/end4.mat
├── urban/          Urban_R162.mat, groundTruth_Urban_end6/end6_groundTruth.mat
├── santa_barbara/  barbara_2013.mat, barbara_2014.mat, barbara_gtChanges.mat
├── bay_area/       Bay_Area_2013.mat, Bay_Area_2015.mat, bayArea_gtChanges2.mat
└── hermiston/      hermiston2004.mat, hermiston2007.mat, rdChangesHermiston_5classes.mat
```

**Toulouse:** the two pixel files `data_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5` and `labels_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5` can be downloaded directly from the authors' [Hugging Face repository](https://huggingface.co/datasets/Romain3Ch216/TlseHypDataSet/tree/main). `tlse_metadata.txt` lists the band wavelengths and the bad-band flags.

**Hermiston:** the Hyperion band wavelengths are provided in `resources/hyperion_band_wavelengths_B008_B224.csv`; only the 198 calibrated bands are used.

### Generate text prompts

```bash
python tools/generate_prompts_usgs.py
python tools/generate_prompts_ecostress.py
```

## Pretrained weights

| Model | Download |
|---|---|
| HyperCLIP (Stage 1 + Stage 2) | *coming soon* |

## Usage

### Pretraining

```bash
# Stage 1: pure library spectra, 1000 epochs
python scripts/pretrain.py --config configs/pretrain_stage1.yaml

# Stage 2: synthetic mixtures, 200 epochs x 1000 steps, initialized from Stage 1
python scripts/pretrain.py --config configs/pretrain_stage2.yaml \
    --init_checkpoint checkpoints/stage1/checkpoint_epoch_1000.pt
```

Any config value can be overridden on the command line, e.g. `--batch_size 64`.

### Downstream evaluation

All downstream tasks use the frozen spectral branch. Each experiment is repeated over five random splits and saves per-run results (`results.csv`) and mean ± std (`results.json`) to `outputs/<task>/<dataset>/`.

```bash
CKPT=checkpoints/stage2/checkpoint_epoch_200.pt

# Few-shot classification: toulouse | pavia_center | salinas | ksc | botswana
python scripts/eval_classification.py --config configs/classification.yaml --dataset toulouse --checkpoint $CKPT

# Unmixing: samson | jasper | urban
python scripts/eval_unmixing.py --config configs/unmixing.yaml --dataset urban --checkpoint $CKPT

# Change detection: santa_barbara | bay_area | hermiston
python scripts/eval_change_detection.py --config configs/change_detection.yaml --dataset santa_barbara --checkpoint $CKPT
```

Omitting `--checkpoint` evaluates a randomly initialized encoder (the first row of the curriculum ablation, Table XII). The "Stage 1 only" and "Stage 2 only" rows correspond to the Stage-1 checkpoint and to running Stage 2 without `--init_checkpoint`.

### Cross-modal analysis

```bash
# Stage 1 alignment on pure spectra (Figs. 4-5)
python scripts/analysis_stage1.py --checkpoint checkpoints/stage1/checkpoint_epoch_1000.pt

# Compositional alignment on synthetic mixtures (Figs. 6-7, Table XIII)
python scripts/analysis_stage2.py --checkpoint checkpoints/stage1/checkpoint_epoch_1000.pt --output-dir outputs/analysis_stage2/stage1
python scripts/analysis_stage2.py --checkpoint checkpoints/stage2/checkpoint_epoch_200.pt  --output-dir outputs/analysis_stage2/stage2
```

### Using HyperCLIP in your own code

```python
import torch
from hyperclip.data import resample_to_10nm_grid
from hyperclip.utils import load_hyperclip

model = load_hyperclip("hyperclip.pt", device="cuda")

# wavelengths in micrometres, reflectance of one pixel
spectrum, mask = resample_to_10nm_grid(wavelengths, reflectance)
spectrum, mask = spectrum[None].cuda(), mask[None].cuda()

with torch.no_grad():
    spec_emb = model.encode_spectrum(spectrum, mask)                 # [1, 256]
    text_emb = model.encode_text(["a spectral signature of water",
                                  "a spectral signature of vegetation"])  # [2, 256]
    similarity = spec_emb @ text_emb.T
```

## Citation

```bibtex
@article{zhao2026hyperclip,
  title   = {HyperCLIP: Spectral-Language Representation Learning for Hyperspectral Data},
  author  = {Zhao, Xiangyu and Xiong, Zhitong and Zhu, Xiao Xiang},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  doi     = {10.1109/TGRS.2026.3756845}
}
```

## Acknowledgements

The text encoder is taken from [OpenCLIP](https://github.com/mlfoundations/open_clip). We thank the providers of the USGS and ECOSTRESS spectral libraries and of the downstream benchmark datasets listed above.

## License

This code is released under the [MIT License](LICENSE). The datasets keep their original licenses.
