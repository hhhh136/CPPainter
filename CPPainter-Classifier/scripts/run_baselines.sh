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
echo "Day 4.5: Baselines for Table 1 Enhancement"
echo "Started:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================="
echo ""

echo "================================================================="
echo "Part A: CPPCGM protocol replication on CPPainter-Bench"
echo "  Training 3 PLMs (ProtBert / ProtBert-BFD / ProtElectra-BFD)"
echo "  Mode=single, lr=1e-4, strategy=last_epoch (CPPCGM original)"
echo "================================================================="
echo ""

CPPCGM_PLMS=("protbert" "protbert_bfd" "protelectra_bfd")
PARTA_DIR="${RUNS_DIR}/cppcgm_protocol_on_cppainter_bench"
mkdir -p "${PARTA_DIR}"

N_TOTAL_A=${#CPPCGM_PLMS[@]}
N_DONE_A=0
N_OK_A=0
N_FAIL_A=0

for plm in "${CPPCGM_PLMS[@]}"; do
    N_DONE_A=$((N_DONE_A + 1))
    OUT="${PARTA_DIR}/${plm}"
    rm -rf "${OUT}"

    echo "-----------------------------------------------------------------"
    echo "[Part A: ${N_DONE_A}/${N_TOTAL_A}] Training ${plm} on CPPainter-Bench (single + lr=1e-4 + last_epoch)"
    echo "-----------------------------------------------------------------"

    cd "${PROJECT}"
    if python CPPainter-Classifier/scripts/train_plm.py \
        --plm "${plm}" \
        --dataset cppainter_bench \
        --mode single \
        --output-dir "${OUT}" \
        --lr-override 1e-4 \
        --strategy last_epoch 2>&1; then
        echo "✓ ${plm} OK"
        N_OK_A=$((N_OK_A + 1))
    else
        echo "✗ ${plm} FAILED"
        N_FAIL_A=$((N_FAIL_A + 1))
    fi
    echo ""
done

echo "================================================================="
echo "Part A summary: ${N_OK_A}/${N_TOTAL_A} models trained"
echo "================================================================="
echo ""

echo "================================================================="
echo "Part A.2: CPPCGM hard voting evaluation on CPPainter-Bench-test"
echo "================================================================="
echo ""

python CPPainter-Classifier/scripts/eval_cppcgm_protocol.py 2>&1
echo ""

echo "================================================================="
echo "Part B: Classical baselines (SVM / RF / MLP)"
echo "  Features: AAC (20) + DPC (400) + 7 physico-chemical"
echo "  Datasets: cppainter, cppcgm, siamesecpp, mlcpp2"
echo "================================================================="
echo ""

python CPPainter-Classifier/scripts/train_classical_baselines.py 2>&1
echo ""

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================================================="
echo "Day 4.5 baselines DONE"
echo "Total time: $((ELAPSED / 60))m $((ELAPSED % 60))s"
echo "================================================================="
echo ""
echo "Output files in: ${OUT_DIR}"
echo "  cppcgm_protocol_results.json   - CPPCGM protocol on CPPainter-Bench (3-PLM hard voting)"
echo "  classical_baselines_results.csv - SVM/RF/MLP on 4 datasets"
echo "================================================================="
