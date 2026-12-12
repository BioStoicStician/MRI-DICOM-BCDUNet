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

## Citation & Associated Publication

This toolkit was used in the following peer-reviewed study. If you use this repository in your research, please cite:

> Bhuiyan, E. H., Khan, M. M., **Hossain, S. A.**, Rahman, R., Luo, Q., Hossain, M. F., Wang, K., Sumon, M. S. I., Khalid, S., Karaman, M., Zhang, J., Chowdhury, M. E. H., Zhu, W., & Zhou, X. J. (2025). Classification of glioma grade and Ki-67 level prediction in MRI data: A SHAP-driven interpretation. *Computerized Medical Imaging and Graphics*, 124, 102578. https://doi.org/10.1016/j.compmedimag.2025.102578 ([ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0895611125000874))

```bibtex
@article{bhuiyan2025glioma,
  author  = {Bhuiyan, E. H. and Khan, M. M. and Hossain, S. A. and Rahman, R. and Luo, Q. and Hossain, M. F. and Wang, K. and Sumon, M. S. I. and Khalid, S. and Karaman, M. and Zhang, J. and Chowdhury, M. E. H. and Zhu, W. and Zhou, X. J.},
  title   = {Classification of glioma grade and Ki-67 level prediction in MRI data: A SHAP-driven interpretation},
  journal = {Computerized Medical Imaging and Graphics},
  year    = {2025},
  volume  = {124},
  pages   = {102578},
  doi     = {10.1016/j.compmedimag.2025.102578}
}
```

## License

MIT License — free to use, modify, and redistribute. See [LICENSE](LICENSE).
