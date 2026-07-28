#!/bin/bash

set -e   # 任一失败立即退出
set -u   # 未定义变量报错

PROJECT="."
SCRIPT="${PROJECT}/CPPainter-Classifier/scripts/train_plm.py"
LOG_DIR="${PROJECT}/CPPainter-Classifier/logs"
RUNS_DIR="${PROJECT}/CPPainter-Classifier/runs"
SANITY_DIR="${RUNS_DIR}/sanity_check"

mkdir -p "${LOG_DIR}" "${SANITY_DIR}"

DATASET="cppainter_bench"
MODE="cv"
FOLD=0
EPOCHS=3   # ★ 仅 sanity check, 不是真实训练

PLMS=(
    "esm2_t6"           # 最快,7.5M
    "protbert"          # 420M
    "protbert_bfd"      # 420M
    "protelectra_bfd"   # 681M (最大,最后跑)
)

echo "================================================================="
echo "CPPainter Day 2 — Sanity Check"
echo "================================================================="
echo "Project:    ${PROJECT}"
echo "Dataset:    ${DATASET}"
echo "Mode:       ${MODE}, fold ${FOLD}"
echo "Epochs:     ${EPOCHS} (sanity check, not full 20)"
echo "PLMs:       ${PLMS[*]}"
echo "Output:     ${SANITY_DIR}/"
echo "================================================================="
echo ""

START_TIME=$(date +%s)
N_OK=0
N_FAIL=0

for PLM in "${PLMS[@]}"; do
    echo "─────────────────────────────────────────────────────────────────"
    echo "[$(date +%H:%M:%S)] Running PLM: ${PLM}"
    echo "─────────────────────────────────────────────────────────────────"

    OUT_DIR="${SANITY_DIR}/${PLM}/fold${FOLD}"
    LOG_FILE="${LOG_DIR}/sanity_${PLM}_fold${FOLD}.log"

    rm -rf "${OUT_DIR}"
    rm -f "${LOG_FILE}"

    cd "${PROJECT}"
    if python "${SCRIPT}" \
        --plm "${PLM}" \
        --dataset "${DATASET}" \
        --mode "${MODE}" \
        --fold "${FOLD}" \
        --epochs "${EPOCHS}" \
        --output-dir "${OUT_DIR}" \
        2>&1 | tee "${LOG_FILE}"; then

        echo ""
        echo "✓ ${PLM} OK"
        N_OK=$((N_OK + 1))
    else
        echo ""
        echo "✗ ${PLM} FAILED"
        N_FAIL=$((N_FAIL + 1))
    fi

    echo ""
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================================================="
echo "Sanity Check Summary"
echo "================================================================="
echo "Total PLMs:    ${#PLMS[@]}"
echo "Passed:        ${N_OK}"
echo "Failed:        ${N_FAIL}"
echo "Total time:    ${ELAPSED}s ($((ELAPSED / 60))m $((ELAPSED % 60))s)"
echo ""
echo "Output dir:    ${SANITY_DIR}"
echo "Log dir:       ${LOG_DIR}/sanity_*.log"
echo "================================================================="

echo ""
echo "Per-PLM results:"
for PLM in "${PLMS[@]}"; do
    CONFIG="${SANITY_DIR}/${PLM}/fold${FOLD}/config.json"
    if [ -f "${CONFIG}" ]; then
        MCC=$(python3 -c "import json; print(json.load(open('${CONFIG}'))['results']['best_mcc'])" 2>/dev/null || echo "n/a")
        TIME=$(python3 -c "import json; print(json.load(open('${CONFIG}'))['training_time_sec'])" 2>/dev/null || echo "n/a")
        printf "  %-22s mcc=%s  time=%ss\n" "${PLM}" "${MCC}" "${TIME}"
    else
        printf "  %-22s FAILED (no config.json)\n" "${PLM}"
    fi
done
echo ""

if [ "${N_FAIL}" -eq 0 ]; then
    echo "All sanity checks PASSED. Ready for full Day 3-4 training."
    exit 0
else
    echo "${N_FAIL} sanity checks FAILED. Investigate logs before proceeding."
    exit 1
fi
