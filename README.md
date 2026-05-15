# avseg — Cross-dataset Semantic Segmentation for Autonomous Driving

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0a9.svg)](tests/)

This repository accompanies an academic research on **data-centric computer vision for autonomous driving**. It evaluates a Cityscapes-pretrained SegFormer-B1 model on driving datasets in the unified 19-class Cityscapes `trainId` label space.

| Dataset    | Domain                                        | Use here                    |
|------------|-----------------------------------------------|-----------------------------|
| Cityscapes | Daytime, fair weather, German cities          | Reference / in-domain val   |
| ACDC       | Adverse conditions: fog / night / rain / snow | OOD val + per-condition     |
| KITTI      | Urban driving scenes from KITTI benchmark     | Cross-dataset validation    |

The pipeline produces overall **mIoU**, **fwIoU**, **pixel accuracy**, per-class IoU, ACDC per-condition breakdowns, and report-ready CSV / LaTeX tables and PNG figures, all from a single config file.

> **Important.** This repository does **not** redistribute datasets or model checkpoints. Datasets and checkpoints must be obtained from their official sources. See [Datasets](#datasets) and [Checkpoints](#checkpoints).

---

## Table of Contents

- [Repository layout](#repository-layout)
- [Quickstart](#quickstart)
- [Reproducing the results](#reproducing-the-results)
  - [1. Create the environment](#1-create-the-environment)
  - [2. Install PyTorch and MMSegmentation](#2-install-pytorch-and-mmsegmentation)
  - [3. Install the avseg package](#3-install-the-avseg-package)
  - [4. Datasets](#4-datasets)
  - [5. Checkpoints](#5-checkpoints)
  - [6. Verify the install](#6-verify-the-install)
  - [7. Run the experiments](#7-run-the-experiments)
  - [8. Generate tables and figures](#8-generate-tables-and-figures)
- [BDD100K note](#bdd100k-note)
- [Outputs](#outputs)
- [Methodological notes](#methodological-notes)
- [Development](#development)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Repository layout

```text
avseg/
├── src/avseg/                # Installable package
│   ├── __init__.py
│   ├── labels.py             # 19-class trainId space + optional BDD remap
│   ├── metrics.py            # Streaming confusion-matrix, mIoU/fwIoU/pixel-acc
│   ├── datasets.py           # Image/label pairing, ACDC condition inference
│   ├── inference.py          # Thin wrapper around mmseg.apis
│   ├── io.py                 # Mask loading, prediction resizing
│   └── cli/
│       ├── evaluate.py       # python -m avseg.cli.evaluate ...
│       └── report.py         # python -m avseg.cli.report ...
├── config/
│   └── experiment.yaml       # Models, datasets, paths, devices
├── tests/                    # pytest suite
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart

To verify the metrics and dataset code works without downloading real datasets or installing PyTorch:

```bash
git clone <repo-url> avseg
cd avseg

python3.10 -m venv .venv
source .venv/bin/activate

pip install -e ".[report,dev]"
```

If both commands pass, the package is correctly installed. The full evaluation pipeline also needs PyTorch, MMCV, and MMSegmentation.

---

## Reproducing the results

The instructions below use Python 3.10, PyTorch 2.1.2 + CUDA 11.8, MMCV 2.1.0, MMSegmentation 1.2.2, and NumPy 1.x.

### 1. Create the environment

With `uv`:

```bash
uv python install 3.10
uv venv .venv --python 3.10
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Or with standard `venv`:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

### 2. Install PyTorch and MMSegmentation

```bash
pip install torch==2.1.2 torchvision==0.16.2 \
    --index-url https://download.pytorch.org/whl/cu118

pip install -U openmim
mim install mmengine
mim install "mmcv==2.1.0"
pip install "mmsegmentation==1.2.2"

pip install ftfy regex prettytable scipy scikit-image
pip install "numpy<2" --force-reinstall
```

For other CUDA versions, choose a compatible PyTorch/MMCV combination from the official OpenMMLab documentation.

### 3. Install the avseg package

```bash
pip install -e ".[report]"
```

For development tools:

```bash
pip install -e ".[report,dev]"
```

---

## 4. Datasets

Download each dataset from its official source and extract it under `data/`. Do **not** commit datasets to the repository.

Expected layout:

```text
data/
├── cityscapes/
│   ├── leftImg8bit/val/<city>/*_leftImg8bit.png
│   └── gtFine/val/<city>/*_gtFine_labelTrainIds.png
├── acdc/
│   ├── rgb_anon/<condition>/val/<sequence>/*_rgb_anon.png
│   └── gt/<condition>/val/<sequence>/*_gt_labelTrainIds.png
└── kitti/
    ├── training/
    │   ├── image_2/*.png
    │   ├── semantic/*.png
    │   └── semantic_trainid/*.png
    ├── testing/
    │   └── image_2/*.png
    └── devkit/
```

### Cityscapes

Source: https://www.cityscapes-dataset.com

Required files:

```text
leftImg8bit_trainvaltest.zip
gtFine_trainvaltest.zip
```

Only the validation split is used here. Use `*_gtFine_labelTrainIds.png` masks, not raw `*_labelIds.png` masks.

### ACDC

Source: https://acdc.vision.ee.ethz.ch

Required files:

```text
rgb_anon_trainvaltest.zip
gt_trainval.zip
```

Example extraction:

```bash
mkdir -p data/acdc
cd data/acdc
unzip ~/Downloads/rgb_anon_trainvaltest.zip
unzip ~/Downloads/gt_trainval.zip
cd ../..
```

The config uses only the validation split:

```yaml
acdc:
  image_glob: data/acdc/rgb_anon/*/val/*/*_rgb_anon.png
  label_glob: data/acdc/gt/*/val/*/*_gt_labelTrainIds.png
  remap_bdd: false
```

### KITTI semantic segmentation

Source: https://www.cvlibs.net/datasets/kitti/eval_semseg.php?benchmark=semantics2015

Required downloads:

```text
Download label for semantic and instance segmentation (314 MB)
Download development kit (1 MB)
```

The labelled KITTI split contains 200 training images and ground-truth semantic masks. The public testing split is not used for local evaluation because ground-truth labels are not provided.

After extracting the KITTI files, the project expects:

```text
data/kitti/training/image_2/*.png
data/kitti/training/semantic/*.png
```

The masks in `training/semantic` use Cityscapes-style label IDs, so they must be converted once into 19-class trainIds before evaluation.

Run this from the project root:

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
from PIL import Image

src_dir = Path("data/kitti/training/semantic")
out_dir = Path("data/kitti/training/semantic_trainid")
out_dir.mkdir(parents=True, exist_ok=True)

labelid_to_trainid = {
    7: 0,    # road
    8: 1,    # sidewalk
    11: 2,   # building
    12: 3,   # wall
    13: 4,   # fence
    17: 5,   # pole
    19: 6,   # traffic light
    20: 7,   # traffic sign
    21: 8,   # vegetation
    22: 9,   # terrain
    23: 10,  # sky
    24: 11,  # person
    25: 12,  # rider
    26: 13,  # car
    27: 14,  # truck
    28: 15,  # bus
    31: 16,  # train
    32: 17,  # motorcycle
    33: 18,  # bicycle
}

for path in sorted(src_dir.glob("*.png")):
    mask = np.array(Image.open(path))
    out = np.full(mask.shape, 255, dtype=np.uint8)
    for label_id, train_id in labelid_to_trainid.items():
        out[mask == label_id] = train_id
    Image.fromarray(out).save(out_dir / path.name)

print(f"Converted {len(list(src_dir.glob('*.png')))} masks to {out_dir}")
PY
```

Then verify:

```bash
find data/kitti/training/image_2 -name "*.png" | wc -l
find data/kitti/training/semantic_trainid -name "*.png" | wc -l
```

Expected result:

```text
200
200
```

The KITTI config block should be:

```yaml
kitti:
  image_glob: data/kitti/training/image_2/*.png
  label_glob: data/kitti/training/semantic_trainid/*.png
  remap_bdd: false
```

---

## 5. Checkpoints

Download checkpoints with `mim`. This fetches both the model config `*.py` and checkpoint `*.pth`.

```bash
mkdir -p checkpoints

mim download mmsegmentation \
  --config segformer_mit-b1_8xb1-160k_cityscapes-1024x1024 \
  --dest checkpoints/segformer_b1

mim download mmsegmentation \
  --config deeplabv3plus_r50-d8_4xb2-80k_cityscapes-512x1024 \
  --dest checkpoints/deeplabv3plus_r50
```

Verify:

```bash
find checkpoints -name "*.py"
find checkpoints -name "*.pth"
```

The SegFormer paths in `config/experiment.yaml` should match the files actually downloaded:

```yaml
models:
  segformer:
    config: checkpoints/segformer_b1/segformer_mit-b1_8xb1-160k_cityscapes-1024x1024.py
    checkpoint: checkpoints/segformer_b1/segformer_mit-b1_8x1_1024x1024_160k_cityscapes_20211208_064213-655c7b3f.pth
    device: cuda:0
```

---

## 6. Verify the install

```bash
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
python -c "import mmcv; print('mmcv', mmcv.__version__)"
python -c "import mmseg; print('mmseg', mmseg.__version__)"
python -c "import numpy; print('numpy', numpy.__version__)"
python -c "from mmseg.apis import init_model, inference_model; print('mmseg apis ok')"
pytest -q
```

NumPy must be 1.x for this MMCV setup.

---

## 7. Run the experiments

Single dataset/model:

```bash
python -m avseg.cli.evaluate \
  --config config/experiment.yaml \
  --model segformer \
  --dataset acdc
```

KITTI:

```bash
python -m avseg.cli.evaluate \
  --config config/experiment.yaml \
  --model segformer \
  --dataset kitti
```

Useful flags:

```text
--limit N          evaluate only first N image/label pairs
--output-dir PATH  override output directory
-v, --verbose      enable debug logging
```
---

## 8. Generate tables and figures

```bash
python -m avseg.cli.report --results results --out results
```

---

## BDD100K note

BDD100K was originally considered as the third dataset because it provides diverse real-world driving scenes and a semantic segmentation split. However, the official BDD100K documentation redirected downloads to:

```text
https://dl.cv.ethz.ch/bdd100k/data/
```

During setup, that host could not be resolved from the working machine or browser. The Berkeley BDD portal was also unavailable after repeated attempts, and an alternative public S3-style link returned `404 Not Found`. Because the official and mirror routes were not usable during the project period, BDD100K was replaced with KITTI semantic segmentation.

KITTI was selected because its semantic segmentation benchmark follows the Cityscapes-style format and provides labelled driving-scene images suitable for cross-dataset evaluation. The downloaded KITTI files were the semantic/instance segmentation labels and the development kit. The `training/semantic` masks were converted from Cityscapes label IDs to the 19-class Cityscapes `trainId` space before evaluation.

---

## Outputs

The evaluation CLI writes:

| Path                                           | Content                                                   |
|------------------------------------------------|-----------------------------------------------------------|
| `results/raw/<model>_<dataset>.json`           | mIoU, fwIoU, pixel accuracy, per-class IoU, provenance    |
| `results/raw/<model>_<dataset>_confusion.npy`  | Full 19×19 confusion matrix                               |

The reporting CLI writes:

| Path                                           | Content                                      |
|------------------------------------------------|----------------------------------------------|
| `results/tables/overall.csv`                   | One row per model/dataset                    |
| `results/tables/overall.tex`                   | LaTeX table                                  |
| `results/tables/per_class_iou.csv`             | Long-form per-class IoU                      |
| `results/tables/safety_class_iou.csv`          | Safety-relevant class subset                 |
| `results/tables/acdc_conditions.csv`           | mIoU per ACDC condition                      |
| `results/tables/miou_drop.csv`                 | Absolute and relative mIoU drop              |
| `results/figures/overall_miou.png`             | Overall mIoU bar chart                       |
| `results/figures/miou_drop.png`                | mIoU drop chart                              |
| `results/figures/acdc_conditions.png`          | ACDC condition chart                         |

---

## Methodological notes

- **Label space.** All datasets are evaluated in the 19-class Cityscapes `trainId` space. This matches the label space of the Cityscapes-pretrained models.
- **Ignore index.** Pixel value `255` is treated as void and excluded from the confusion matrix.
- **KITTI label conversion.** KITTI `training/semantic` masks use Cityscapes label IDs. They are converted to 19-class trainIds and saved under `training/semantic_trainid` before evaluation.
- **Resizing.** Predictions are resized to the ground-truth resolution with nearest-neighbour interpolation before metric computation.
- **ACDC per-condition analysis.** The condition for an image is inferred from path components: `fog`, `night`, `rain`, or `snow`.
- **Reproducibility.** The runner performs no random data augmentation. Variation between runs is limited to floating-point and CUDA-level non-determinism.

---

## Development

```bash
pip install -e ".[report,dev]"
pytest -q
ruff check .
```

The test suite is CPU-only and does not require OpenMMLab packages. The inference module imports MMSegmentation lazily.

---

## Troubleshooting

### `FileNotFoundError: No images matched: ...`

The path in `config/experiment.yaml` does not match the dataset location. Check the real files:

```bash
find data -type f | head -50
```

For KITTI, the correct paths in this project are:

```yaml
kitti:
  image_glob: data/kitti/training/image_2/*.png
  label_glob: data/kitti/training/semantic_trainid/*.png
  remap_bdd: false
```

### `Mask contains invalid trainIds: [...]`

The mask contains values outside `0..18` and `255`.

For KITTI, this means you are probably using:

```text
data/kitti/training/semantic/*.png
```

Use the converted masks instead:

```text
data/kitti/training/semantic_trainid/*.png
```

### Missing SegFormer config file

If you see:

```text
FileNotFoundError: checkpoints/segformer_b1/segformer_mit-b1_8xb1-160k_cityscapes-1024x1024.py
```

Run:

```bash
mkdir -p checkpoints/segformer_b1
mim download mmsegmentation \
  --config segformer_mit-b1_8xb1-160k_cityscapes-1024x1024 \
  --dest checkpoints/segformer_b1
```

Then update `config/experiment.yaml` if the downloaded filename differs.

### NumPy / MMCV import error

If you see NumPy ABI errors, force NumPy back to 1.x:

```bash
pip install "numpy<2" --force-reinstall
```

### `MMSegmentation is required for inference`

Install the OpenMMLab stack:

```bash
pip install -U openmim
mim install mmengine
mim install "mmcv==2.1.0"
pip install "mmsegmentation==1.2.2"
```

---

## License

MIT.

This repository does not redistribute Cityscapes, ACDC, KITTI, BDD100K, or any OpenMMLab model checkpoints. Use of those datasets and checkpoints is subject to their respective licenses.
