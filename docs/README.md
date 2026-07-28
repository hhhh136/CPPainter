# CPPainter Documentation

This document combines (i) a step-by-step guide to reproducing the tables and figures reported in the CPPainter manuscript, and (ii) a description of the files and directories in this repository.

---

## Part 1: Repository File Description

### Root-level files

| File                | Description                                                         |
|:--------------------|:--------------------------------------------------------------------|
| `README.md`         | Main project entry point (overview, install, quickstart)            |
| `LICENSE`           | MIT License                                                         |
| `CITATION.cff`      | Machine-readable citation metadata                                  |
| `requirements.txt`  | Python pip dependencies                                             |
| `environment.yml`   | Conda environment specification                                     |
| `.gitignore`        | Git ignore rules                                                    |

### CPPainter-Classifier/

Contains the 5-PLM ensemble classifier for CPP identification.

| Path                            | Description                                                  |
|:--------------------------------|:-------------------------------------------------------------|
| `scripts/*.py, *.sh`            | Training, evaluation, ensemble prediction, and analysis scripts |
| `data/README.md`                | Instructions for populating `data/` from open-source releases  |
| `models/esm2_t6_classifier.pt`  | Bundled small classifier (29 MB, ready to use)                |

Four larger classifier checkpoints (esm2_t12, esm2_t30, protbert, protbert_bfd) must be downloaded separately (see main `README.md` -> Downloading Large Checkpoints).

### CPPainter-Generator/

Contains the RL-guided sequence generator.

| Path                                        | Description                                                        |
|:--------------------------------------------|:-------------------------------------------------------------------|
| `scripts/*.py`                              | RL loop, RL evolve, ablation, seed preparation, evaluation scripts |
| `data/README.md`                            | Instructions for populating `data/` from open-source releases      |
| `models/esm2_t6_8M_CPP_finetuned/`          | Bundled CPP-domain-adapted ESM-2 residue proposer (30 MB)          |

### results/

Precomputed outputs used to generate the manuscript tables and figures. All files can be inspected directly without re-running any experiments.

| Path                                              | Description                                                 |
|:--------------------------------------------------|:------------------------------------------------------------|
| `evaluation/novel_cpps_strict.tsv`                | The **904 classifier-verified, strictly novel CPP candidates** reported in the manuscript |
| `evaluation/novel_cpps_loose.tsv`                 | Full novel-loose set (identity 0.60-0.90)                   |
| `evaluation/cellppd99_per_seq.tsv`                | Per-sequence metrics for CellPPD-99 seed pool               |
| `evaluation/signalp_per_seq.tsv`                  | Per-sequence metrics for SignalP-708 seed pool              |
| `evaluation/random200_negprot_per_seq.tsv`        | Per-sequence metrics for Random-200 seed pool               |
| `evaluation/figure8_classified_cpp_vs_bench.csv`  | Data for physicochemical property comparison plots          |
| `evaluation/figure8_physchem_data.csv`            | Amino acid composition data for figures                     |
| `evaluation/embeddings_for_tsne_v6.csv`           | PLM embeddings for t-SNE visualisation (41 MB)              |
| `evaluation/cross_experiment_table.csv`           | Master comparison across all evolve experiments             |
| `rlevolve_cellppd99/generated_seqs/step*.tsv`     | RL evolution trajectory (per step) for CellPPD-99 seed pool |
| `rlevolve_signalp/generated_seqs/step*.tsv`       | RL evolution trajectory for SignalP-708 seed pool           |
| `rlevolve_random200_negprot/generated_seqs/*.tsv` | RL evolution trajectory for Random-200 seed pool            |
| `rlloop_known_seeds/generated_seqs/*.tsv`         | RL loop trajectory (baseline experiment)                    |
| `ablation_inference*/`                            | Component ablation raw outputs                              |
| `iter_resolved_evolve/`                           | Iteration-resolved evolution data                           |

### docs/

| File                | Description                                                         |
|:--------------------|:--------------------------------------------------------------------|
| `README.md`         | This file (reproduction guide + file description)                   |
| `requirements.md`   | Detailed Python dependency notes                                    |

---

## Part 2: Reproduction Guide

### Prerequisites

1. Install dependencies (see main `README.md` -> Installation).
2. Download PLM base models from HuggingFace (see main `README.md`).
3. Download the four large classifier checkpoints (see main `README.md`).
4. Populate `CPPainter-Classifier/data/` and `CPPainter-Generator/data/` following each directory's `README.md`.

Set the project root once:

    export CPPAINTER_ROOT=$(pwd)

### Table 6 — Classifier Ablation on Four External Benchmarks

**Reports**: MCC of 0.9467 / 0.9010 / 0.9348 / 0.7339 on internal CPPainter-Bench + three external benchmarks (CPPCGM-Bench, SiameseCPP-Bench, MLCPP2-Bench).

**Requires**: All 5 classifier checkpoints (bundled esm2_t6 + 4 from GitHub Releases).

    cd $CPPAINTER_ROOT/CPPainter-Classifier
    python scripts/generate_tables_tau05.py \
        --checkpoints_dir ./models \
        --data_dir ./data \
        --output_dir ./results/table6

Wall-time: ~15-30 minutes on RTX 3090 / RTX 5090.

### Table 7 — Generator Component Ablation

**Reports**: Impact of removing individual generator components (CPP-FT fine-tuning, mutator policy, RL reward) on final CPP quality.

    cd $CPPAINTER_ROOT/CPPainter-Generator

    # 7a) Without CPP fine-tuning
    python scripts/inference_ablation.py \
        --classifier_dir ../CPPainter-Classifier/models \
        --output_dir ../results/table7_no_ft

    # 7b) With CPP-FT ESM-2 residue proposer
    python scripts/inference_ablation_cppft.py \
        --classifier_dir ../CPPainter-Classifier/models \
        --residue_proposer ./models/esm2_t6_8M_CPP_finetuned \
        --output_dir ../results/table7_with_ft

Wall-time: ~1-2 hours per configuration on RTX 3090 / RTX 5090.

### Table 8 — Verified & Strict-Novel Candidate Counts

**Reports**: 904 total classifier-verified, strictly novel CPP candidates across three seed pools.

| Seed pool           | Strictly novel |
|:--------------------|---------------:|
| CellPPD-99          |             72 |
| SignalP-708         |            695 |
| Random-200 (negprot) |          137 |
| **Total**           |        **904** |

**Precomputed output**: `results/evaluation/novel_cpps_strict.tsv`

To regenerate:

    cd $CPPAINTER_ROOT
    python CPPainter-Generator/scripts/analyze_novel_breakdown.py \
        --trajectories_dir ./results/rlevolve_cellppd99/generated_seqs \
                           ./results/rlevolve_signalp/generated_seqs \
                           ./results/rlevolve_random200_negprot/generated_seqs \
        --known_cpps ./CPPainter-Generator/data/rl_seeds_full.txt \
        --classifier_dir ./CPPainter-Classifier/models \
        --output ./results/evaluation/novel_cpps_strict.tsv

**Filter definition** (must satisfy all three):

1. `p_ensemble >= 0.5`
2. `novelty_category == "Novel-strict"` (Levenshtein identity to any known CPP < 0.60)
3. Not a substring or superstring of any known CPP

### Figure 4 — RL Evolution Trajectories

**Data**: `results/rlevolve_{cellppd99,signalp,random200_negprot}/generated_seqs/step*.tsv`

    cd $CPPAINTER_ROOT
    python CPPainter-Generator/scripts/plot_figure4_complete.py \
        --trajectories_dir ./results/rlevolve_cellppd99/generated_seqs \
                           ./results/rlevolve_signalp/generated_seqs \
                           ./results/rlevolve_random200_negprot/generated_seqs \
        --output ./results/figure4_evolution.pdf

### Figure 5 — Amino Acid Composition

**Data**: `results/evaluation/figure8_physchem_data.csv`

Plotting script: `CPPainter-Generator/scripts/prepare_figure8_data.py`

### Figure 6 — Physicochemical Property Distributions

**Data**: `results/evaluation/figure8_classified_cpp_vs_bench.csv`

Plotting commands: see the `prepare_figure8_data.py` script.

### Figure 7 — Sequence Logos

**Data**: `results/evaluation/high_confidence_subset/` (fasta files per seed pool)

    pip install logomaker
    python CPPainter-Generator/scripts/prepare_sequence_logo_data.py \
        --input_dir ./results/evaluation/high_confidence_subset \
        --output ./results/figure7_logos.pdf

### t-SNE Visualisation (Supplementary)

**Data**: `results/evaluation/embeddings_for_tsne_v6.csv` (bundled, 41 MB)

Use `sklearn.manifold.TSNE` on the embedding columns and colour by seed pool label.

---

## Sanity Check

Verify the bundled small classifier loads correctly using a known CPP (TAT peptide):

    cd $CPPAINTER_ROOT
    python -c "
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained('facebook/esm2_t6_8M_UR50D')
    m = AutoModelForSequenceClassification.from_pretrained(
        'facebook/esm2_t6_8M_UR50D', num_labels=2)
    m.load_state_dict(torch.load(
        'CPPainter-Classifier/models/esm2_t6_classifier.pt',
        map_location='cpu'))
    m.eval()
    with torch.no_grad():
        p = torch.softmax(
            m(**tok('YGRKKRRQRRR', return_tensors='pt')).logits, dim=-1
        )[0, 1].item()
    print(f'TAT peptide P(CPP) = {p:.4f} (expected > 0.9)')
    "

Expected output: `TAT peptide P(CPP) = 0.9XXX (expected > 0.9)`.

---

## Contact

For issues reproducing any result, please open a GitHub issue: <https://github.com/hhhh136/CPPainter/issues>
