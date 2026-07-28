#!/bin/bash

set -u

PROJECT="."
SCRIPT_DIR="${PROJECT}/CPPainter-Classifier/scripts"
LOG_DIR="${PROJECT}/CPPainter-Classifier/logs"
RUNS_DIR="${PROJECT}/CPPainter-Classifier/runs"
OUT_DIR="${PROJECT}/CPPainter-Classifier/day4_outputs"

mkdir -p "${LOG_DIR}" "${OUT_DIR}"

START_TIME=$(date +%s)
echo "================================================================="
echo "Day 4.5 v2: CPPCGM CPPSet1 Protocol (5-fold CV) + Classical Baselines"
echo "Started:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================="
echo ""

echo "================================================================="
echo "Part A: CPPCGM CPPSet1 protocol (5-fold CV) replication"
echo "  3 PLMs × 5 folds = 15 training tasks"
echo "  Each: lr=1e-4, last_epoch, 20 epochs"
echo "  Per PLM: select best inner-val MCC fold checkpoint"
echo "================================================================="
echo ""

CPPCGM_PLMS=("protbert" "protbert_bfd" "protelectra_bfd")
PARTA_DIR="${RUNS_DIR}/cppcgm_cv_protocol_on_cppainter_bench"
mkdir -p "${PARTA_DIR}"

echo "Cleaning old single-mode runs at ${RUNS_DIR}/cppcgm_protocol_on_cppainter_bench"
echo "(Keeping for posterity but won't be used)"
echo ""

N_TOTAL_A=$((${#CPPCGM_PLMS[@]} * 5))
N_DONE_A=0
N_OK_A=0
N_FAIL_A=0

for plm in "${CPPCGM_PLMS[@]}"; do
    for fold in 0 1 2 3 4; do
        N_DONE_A=$((N_DONE_A + 1))
        OUT="${PARTA_DIR}/${plm}/fold${fold}"
        rm -rf "${OUT}"

        echo "-----------------------------------------------------------------"
        echo "[Part A: ${N_DONE_A}/${N_TOTAL_A}] Training ${plm} fold${fold} (cv + lr=1e-4 + last_epoch)"
        echo "-----------------------------------------------------------------"

        cd "${PROJECT}"
        if python CPPainter-Classifier/scripts/train_plm.py \
            --plm "${plm}" \
            --dataset cppainter_bench \
            --mode cv --fold "${fold}" \
            --output-dir "${OUT}" \
            --lr-override 1e-4 \
            --strategy last_epoch 2>&1; then
            echo "✓ ${plm}/fold${fold} OK"
            N_OK_A=$((N_OK_A + 1))
        else
            echo "✗ ${plm}/fold${fold} FAILED"
            N_FAIL_A=$((N_FAIL_A + 1))
        fi
        echo ""
    done
done

echo "================================================================="
echo "Part A summary: ${N_OK_A}/${N_TOTAL_A} fold-models trained"
echo "================================================================="
echo ""

echo "================================================================="
echo "Part A.2: Best-fold selection + 3-PLM hard voting on external test"
echo "================================================================="
echo ""

python CPPainter-Classifier/scripts/eval_cppcgm_protocol_cv.py 2>&1
echo ""

echo "================================================================="
echo "Part B: Classical baselines (SVM / RF / MLP)"
echo "================================================================="
echo ""

python CPPainter-Classifier/scripts/train_classical_baselines.py 2>&1
echo ""

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================================================="
echo "Day 4.5 v2 baselines DONE"
echo "Total time: $((ELAPSED / 60))m $((ELAPSED % 60))s"
echo "================================================================="
echo ""
echo "Output files in: ${OUT_DIR}"
echo "  cppcgm_cv_protocol_results.json - CPPCGM CPPSet1 protocol replicated (5-fold)"
echo "  classical_baselines_results.csv  - SVM/RF/MLP on 4 datasets"
echo "================================================================="
