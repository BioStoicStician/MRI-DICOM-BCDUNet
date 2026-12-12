# MRI-DICOM-BCDUNet — Medical MRI DICOM Preprocessing & DenseNet201-BCDUNet 2D Segmentation Toolkit

[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Medical Imaging](https://img.shields.io/badge/Modality-MRI%20DICOM-indigo.svg)](#usage)

**MRI-DICOM-BCDUNet** pairs a clean OOP/CLI batch **DICOM-to-PNG** preprocessing & multi-organ mask extraction pipeline (designed for abdominal MRI corpora such as the **CHAOS** T1DUAL/T2SPIR challenge dataset) with a pretrained **DenseNet201-BCDUNet** 2D segmentation network featuring Bidirectional ConvLSTM skip-connections, dense bottlenecks, and optional deep supervision.

> **Free to Use:** Released under the [MIT License](LICENSE) — free to use, modify, and distribute.

---

## Installation

```bash
# Preprocessing tools only (lightweight)
pip install -e .

# With TensorFlow/Keras DenseNet201-BCDUNet support
pip install -e ".[model]"
```

## Usage

**Convert multi-scan DICOM volumes to normalized 8-bit PNG slices:**
```bash
mridicombcdunet convert \
  --scan-root /path/to/CHAOS/MR \
  --dicom-subpath T2SPIR/DICOM_anon \
  --output-dir /path/to/RawData/images \
  --format .png \
  --prefix-scan
```

**Collect ground-truth masks and extract binary liver masks (`label = 63`):**
```bash
mridicombcdunet masks \
  --scan-root /path/to/CHAOS/MR \
  --mask-subpath T2SPIR/Ground \
  --output-dir /path/to/RawData/masks \
  --extract-label 63
```

**Inspect the DenseNet201-BCDUNet architecture:**
```bash
mridicombcdunet model-summary --size 224 --width 32 --problem-type Classification --classes 2
```

## Associated Publication

This toolkit was used in the following peer-reviewed study:

- **Classification of glioma grade and Ki-67 level prediction in MRI data: A SHAP-driven interpretation**, *Computerized Medical Imaging and Graphics* (2025) — [ScienceDirect Article](https://www.sciencedirect.com/science/article/pii/S0895611125000874)

## License

MIT License — free to use, modify, and redistribute. See [LICENSE](LICENSE).
