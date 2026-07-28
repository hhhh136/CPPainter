# Python Dependencies

CPPainter has been tested with Python 3.12 on Ubuntu 22.04 with CUDA 12.x, using an NVIDIA RTX 5090 GPU. The dependency stack is standard across the deep learning and bioinformatics ecosystem; version constraints below are intentionally loose to maximise portability.

---

## Installation

**Option 1: Conda (recommended)**

    conda env create -f ../environment.yml
    conda activate cppainter

**Option 2: pip**

    pip install -r ../requirements.txt

---

## Dependency Details

### Core deep learning

| Library           | Version constraint  | Purpose                                       |
|:------------------|:--------------------|:----------------------------------------------|
| `torch`           | `>=2.0, <3.0`       | Model inference and training backend          |
| `transformers`    | `>=4.30, <5.0`      | HuggingFace model loading (ESM-2, ProtBert)   |
| `tokenizers`      | `>=0.13`            | Fast tokenization backend                     |
| `safetensors`     | `>=0.4`             | Loading safetensor-format model weights       |
| `accelerate`      | `>=0.24`            | Multi-device / mixed precision helpers        |
| `huggingface-hub` | `>=0.20`            | Downloading PLM base models                   |

### Scientific computing

| Library         | Version constraint | Purpose                                    |
|:----------------|:-------------------|:-------------------------------------------|
| `numpy`         | `>=1.24, <2.0`     | Array operations                           |
| `pandas`        | `>=2.0`            | Reading/writing TSV, CSV data files        |
| `scipy`         | `>=1.10`           | Statistical functions                      |
| `scikit-learn`  | `>=1.3`            | Classifier metrics (MCC, AUROC, etc.)      |

### Visualization

| Library      | Version constraint | Purpose                              |
|:-------------|:-------------------|:-------------------------------------|
| `matplotlib` | `>=3.7`            | Base plotting for Figures 4-6        |
| `seaborn`    | `>=0.12`           | Statistical plot styling             |
| `logomaker`  | `>=0.8`            | Sequence logos for Figure 7          |

### Bioinformatics

| Library         | Version constraint | Purpose                                        |
|:----------------|:-------------------|:-----------------------------------------------|
| `biopython`     | `>=1.80`           | Sequence parsing (FASTA), physicochemical properties |
| `python-Levenshtein` | `>=0.20`      | Novelty computation via edit distance          |

### Utilities

| Library      | Version constraint | Purpose                              |
|:-------------|:-------------------|:-------------------------------------|
| `tqdm`       | `>=4.65`           | Progress bars                        |
| `pyyaml`     | `>=6.0`            | YAML config parsing                  |
| `tabulate`   | `>=0.9`            | Formatted table output               |
| `statsmodels` | `>=0.14`          | Statistical analysis (optional)      |
| `openpyxl`   | `>=3.1`            | Excel export (optional)              |

---

## GPU Requirements

CPPainter uses PyTorch. On CUDA-capable GPUs, install the matching PyTorch build:

**CUDA 12.x** (recommended):

    pip install torch --index-url https://download.pytorch.org/whl/cu121

**CPU-only** (inference only, very slow for large PLMs):

    pip install torch --index-url https://download.pytorch.org/whl/cpu

Minimum GPU VRAM:

- Bundled `esm2_t6_classifier.pt` inference: no GPU required
- Full 5-PLM ensemble inference: ~8 GB VRAM
- Classifier training from scratch: ~16 GB VRAM
- RL evolve: ~16 GB VRAM

---

## HuggingFace Model Downloads

The following pretrained models are downloaded from HuggingFace at first use. Total disk footprint: ~6 GB.

    huggingface-cli download facebook/esm2_t6_8M_UR50D    --local-dir external/hf_models/esm2_t6_8M_UR50D
    huggingface-cli download facebook/esm2_t12_35M_UR50D  --local-dir external/hf_models/esm2_t12_35M_UR50D
    huggingface-cli download facebook/esm2_t30_150M_UR50D --local-dir external/hf_models/esm2_t30_150M_UR50D
    huggingface-cli download Rostlab/prot_bert            --local-dir external/hf_models/Rostlab__prot_bert
    huggingface-cli download Rostlab/prot_bert_bfd        --local-dir external/hf_models/Rostlab__prot_bert_bfd

Only `facebook/esm2_t6_8M_UR50D` is required for the bundled quickstart example. The others are needed for full 5-PLM ensemble inference and for classifier training from scratch.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'torch'`**
Activate your conda environment (`conda activate cppainter`) or install torch via pip.

**`OSError: We couldn't connect to https://huggingface.co`**
Check network access. In restricted environments, download the models from a machine with network access and transfer them to `external/hf_models/` manually.

**Loading pretrained models fails with size mismatch**
Ensure your `transformers` version is `>=4.30`; earlier versions have incompatible weight layouts for ESM-2.

**Levenshtein import error**
Install as `pip install python-Levenshtein` (not just `Levenshtein`).

---

## Contact

For dependency issues not covered here, please open a GitHub issue: <https://github.com/hhhh136/CPPainter/issues>
