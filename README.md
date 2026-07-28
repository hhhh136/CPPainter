# CPPainter

**CPPainter: Painting Cell-Penetrating Peptides for Identification and Generation Through Reinforcement Learning**

An integrated deep learning framework that couples a protein-language-model (PLM) ensemble classifier with a reinforcement-learning (RL)-guided sequence generator for cell-penetrating peptide (CPP) identification and de novo generation.

---

## Overview

Cell-penetrating peptides (CPPs) are short peptides that translocate diverse molecular cargoes across the plasma membrane, offering a promising route for intracellular therapeutic delivery. This repository provides the complete code, precomputed results, and small model weights for **CPPainter**, an integrated framework that unifies CPP identification and generation within a single reward-guided pipeline.

**Key components:**

- **CPPainter-Classifier**: An ensemble of five protein language models (ESM-2 t6/t12/t30, ProtBert, ProtBert-BFD) trained for CPP identification. Achieves MCC of 0.9467, 0.9010, 0.9348, and 0.7339 on four independent benchmarks.
- **CPPainter-Generator**: A reinforcement-learning-guided sequence generator that uses the classifier's continuous CPP probability as a reward signal, coupled with a CPP-domain-adapted ESM-2 residue proposer. Generates 904 classifier-verified, strictly novel CPP candidates from three heterogeneous seed pools.

---

## Repository Structure

    CPPainter/
    +-- README.md                                (this file)
    +-- LICENSE                                  (MIT)
    +-- CITATION.cff
    +-- requirements.txt
    +-- environment.yml
    +-- .gitignore
    +-- CPPainter-Classifier/
    |   +-- scripts/                             training and evaluation scripts
    |   +-- data/README.md                       instructions to download benchmark datasets
    |   +-- models/esm2_t6_classifier.pt         bundled small classifier (29 MB)
    +-- CPPainter-Generator/
    |   +-- scripts/                             RL evolution and ablation scripts
    |   +-- data/README.md                       instructions to download seed pools
    |   +-- models/esm2_t6_8M_CPP_finetuned/     bundled CPP-FT ESM-2 (30 MB)
    +-- results/                                 precomputed outputs (~50 MB)
    |   +-- evaluation/novel_cpps_strict.tsv     the 904 novel CPP candidates
    |   +-- rlevolve_*/generated_seqs/           RL evolution trajectories
    |   +-- rlloop_known_seeds/                  RL loop baseline
    |   +-- ablation_inference*/                 component ablation
    +-- docs/
        +-- README.md                            reproduction guide + file description
        +-- requirements.md                      dependency notes

---

## What is included and what is not

**Bundled in this repository (~110 MB total):**

- All source code (Classifier + Generator)
- Small model weights: `esm2_t6_classifier.pt` (29 MB) and `esm2_t6_8M_CPP_finetuned/` (30 MB)
- All precomputed results, including the **904 classifier-verified, strictly novel CPP candidates** in `results/evaluation/novel_cpps_strict.tsv`
- All RL evolution trajectories and ablation outputs

**Must be downloaded separately:**

- **Four large classifier checkpoints** (128 MB / 566 MB / 1.6 GB / 1.6 GB) — hosted on GitHub Releases or Google Drive; see the "Downloading Large Checkpoints" section below.
- **Benchmark datasets** — five CPP identification benchmarks, released by their original authors. See `CPPainter-Classifier/data/README.md` for download instructions.
- **Seed pool sequences** — four sequence pools used by the generator. See `CPPainter-Generator/data/README.md` for download instructions and reconstruction procedures.
- **PLM base models** — five HuggingFace-hosted PLMs (see Installation below).

Construction procedures for the internal CPPainter-Bench and the random-seed pool are described in full in the associated manuscript's Methods section.

---

## Installation

**System requirements:**

- Python 3.10 or 3.12
- PyTorch >= 2.0 with CUDA 12.x (for GPU inference/training)
- ~16 GB GPU VRAM recommended for training; ~8 GB sufficient for inference

**Conda (recommended):**

    git clone https://github.com/hhhh136/CPPainter.git
    cd CPPainter
    conda env create -f environment.yml
    conda activate cppainter

**pip + venv:**

    git clone https://github.com/hhhh136/CPPainter.git
    cd CPPainter
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

**PLM base models from HuggingFace** (required only for training from scratch or for using classifier variants beyond `esm2_t6`):

    mkdir -p external/hf_models
    huggingface-cli download facebook/esm2_t6_8M_UR50D    --local-dir external/hf_models/esm2_t6_8M_UR50D
    huggingface-cli download facebook/esm2_t12_35M_UR50D  --local-dir external/hf_models/esm2_t12_35M_UR50D
    huggingface-cli download facebook/esm2_t30_150M_UR50D --local-dir external/hf_models/esm2_t30_150M_UR50D
    huggingface-cli download Rostlab/prot_bert            --local-dir external/hf_models/Rostlab__prot_bert
    huggingface-cli download Rostlab/prot_bert_bfd        --local-dir external/hf_models/Rostlab__prot_bert_bfd

---

## Downloading Large Checkpoints

Four classifier checkpoints exceed GitHub's 100 MB per-file limit and are hosted separately:

| File                          | Size    |
|:------------------------------|:--------|
| `classifier_esm2_t12.pt`      | 128 MB  |
| `classifier_esm2_t30.pt`      | 566 MB  |
| `classifier_protbert.pt`      | 1.6 GB  |
| `classifier_protbert_bfd.pt`  | 1.6 GB  |

**Option 1: GitHub Releases**

Visit <https://github.com/hhhh136/CPPainter/releases>, locate the release `v1.0-checkpoints`, and download each file from the Assets section. Place the four `.pt` files into `CPPainter-Classifier/models/`.

**Option 2: Google Drive (backup / for slow GitHub access)**

The same four checkpoints are also mirrored on Google Drive at https://drive.google.com/drive/folders/1CStsm2de6TSII6zUcA_ECceh0s49kUdN?hl=zh-cn. This mirror is intended for users experiencing slow connections to GitHub.

After downloading, verify the four files:

    ls -lh CPPainter-Classifier/models/classifier_*.pt

Expected output:

    128M  classifier_esm2_t12.pt
    566M  classifier_esm2_t30.pt
    1.6G  classifier_protbert.pt
    1.6G  classifier_protbert_bfd.pt

---

## Quickstart

The smallest classifier (`esm2_t6`, 29 MB) is bundled with this repository, so you can run inference immediately.

Score a peptide sequence for CPP probability:

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
    model = AutoModelForSequenceClassification.from_pretrained(
        "facebook/esm2_t6_8M_UR50D", num_labels=2
    )
    state_dict = torch.load(
        "CPPainter-Classifier/models/esm2_t6_classifier.pt",
        map_location="cpu"
    )
    model.load_state_dict(state_dict)
    model.eval()

    sequence = "YGRKKRRQRRR"   # TAT peptide from HIV
    inputs = tokenizer(sequence, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        p_cpp = torch.softmax(logits, dim=-1)[0, 1].item()
    print(f"P(CPP) = {p_cpp:.4f}")

For the full 5-PLM ensemble prediction, see `docs/README.md`.

---

## Reproducing Paper Results

See `docs/README.md` for step-by-step instructions to reproduce Tables 6-8 and Figures 4-7.

Briefly:

- **Table 6 (Classifier ablation)**: Run `CPPainter-Classifier/scripts/generate_tables_tau05.py` after downloading the four large classifier checkpoints.
- **Table 7 (Generator component ablation)**: Run `CPPainter-Generator/scripts/inference_ablation.py` and `inference_ablation_cppft.py`.
- **Table 8 (Verified & strict-novel candidate counts)**: Precomputed in `results/evaluation/novel_cpps_strict.tsv` (904 strictly novel candidates).
- **Figure 4 (RL evolution trajectories)**: Run `CPPainter-Generator/scripts/plot_figure4_complete.py` using precomputed trajectories in `results/rlevolve_*/generated_seqs/`.
- **Figures 5-7 (physicochemistry, sequence logos, t-SNE)**: Data files are in `results/evaluation/`; see `docs/README.md` for the plotting commands.

---

## Data and Software Availability

All code and precomputed results required to reproduce the findings reported in the associated manuscript are contained in this repository, in compliance with JCIM's Data and Software Availability requirements.

- **Source code**: All classifier and generator scripts are provided under `CPPainter-Classifier/scripts/` and `CPPainter-Generator/scripts/`.
- **Model weights**: The smallest classifier (`esm2_t6`) and the CPP-FT ESM-2 residue proposer are included in this repository. The four larger classifier checkpoints are hosted on GitHub Releases (and mirrored on Google Drive).
- **Precomputed results**: All RL evolution trajectories, per-sequence evaluation metrics, and the 904 classifier-verified strictly novel CPP candidates are provided under `results/`.
- **Benchmark datasets and seed pools**: These are third-party open-source datasets released by their original authors. Download instructions and citation details are provided in `CPPainter-Classifier/data/README.md` and `CPPainter-Generator/data/README.md`. The construction procedures for the internally-derived splits (CPPainter-Bench, random_seeds) are described in the manuscript's Methods section.

---

## Citation

If you use CPPainter in your research, please cite the associated manuscript (currently in review at Journal of Chemical Information and Modeling). A machine-readable version is provided in `CITATION.cff`.

    @article{cppainter2026,
      title   = {CPPainter: Painting Cell-Penetrating Peptides for Identification
                 and Generation Through Reinforcement Learning},
      author  = {[Anonymous during peer review]},
      journal = {Journal of Chemical Information and Modeling},
      year    = {2026},
      note    = {In review}
    }

---

## License

This project is released under the **MIT License**. See `LICENSE`.

Third-party benchmark data (CPPsite 3.0, CPPCGM-Bench, SiameseCPP-Bench, MLCPP2-Bench, SignalP) remains subject to their original licenses. See `CPPainter-Classifier/data/README.md` and `CPPainter-Generator/data/README.md` for original source citations.

---

## Acknowledgments

We acknowledge the methodological inspiration provided by the AMPainter framework (Dong et al., 2025) for peptide sequence evolution through reinforcement learning, and the CPPCGM framework (Chen et al., 2025) as a benchmark for CPP identification and generation. Reference implementations of AMPainter are available from the original authors and are not redistributed in this repository.

---

## Contact

For questions, issues, or bug reports, please open an issue on the GitHub issue tracker at <https://github.com/hhhh136/CPPainter/issues>.

Author identifiers and contact information will be provided after peer review, in accordance with journal policy.
