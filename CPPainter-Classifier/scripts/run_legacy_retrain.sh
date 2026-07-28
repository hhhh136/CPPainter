#!/bin/bash

set -u

PROJECT="."
SCRIPT="${PROJECT}/CPPainter-Classifier/scripts/train_plm.py"
LOG_DIR="${PROJECT}/CPPainter-Classifier/logs"
RUNS_DIR="${PROJECT}/CPPainter-Classifier/runs"

mkdir -p "${LOG_DIR}" "${RUNS_DIR}"

PLMS=(
    "esm2_t6"
    "protbert"
    "protbert_bfd"
    "protelectra_bfd"
)

LEGACY_DATASETS=(
    "cppcgm_bench"
    "siamesecpp_bench"
    "mlcpp2_bench"
)

START_TIME=$(date +%s)
echo "================================================================="
echo "CPPainter Day 3.5 — Legacy Benchmarks 重跑 (统一现代 lr)"
echo "Started:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================="
echo "Project:    ${PROJECT}"
echo "Datasets:   ${LEGACY_DATASETS[*]}"
echo "PLMs:       ${PLMS[*]}"
echo "Tasks:      12 (4 PLMs × 3 datasets)"
echo "Estimated:  ~30 minutes (RTX 5090)"
echo "================================================================="
echo ""

N_TOTAL=12
N_DONE=0
N_OK=0
N_FAIL=0
declare -a FAILED_TASKS=()

run_task() {
    local plm="$1"
    local dataset="$2"
    local task_label="${dataset}/${plm}/single"

    N_DONE=$((N_DONE + 1))
    local out_dir="${RUNS_DIR}/${task_label}"
    local log_file="${LOG_DIR}/$(echo "${task_label}" | tr '/' '_').log"

    echo "─────────────────────────────────────────────────────────────────"
    echo "[$(date +%H:%M:%S)] Task ${N_DONE}/${N_TOTAL}: ${task_label}"
    echo "─────────────────────────────────────────────────────────────────"

    rm -rf "${out_dir}"

    cd "${PROJECT}"
    if python "${SCRIPT}" \
        --plm "${plm}" \
        --dataset "${dataset}" \
        --mode single \
        --output-dir "${out_dir}" \
        2>&1 | tee "${log_file}"; then
        echo "✓ ${task_label} OK"
        N_OK=$((N_OK + 1))
    else
        echo "✗ ${task_label} FAILED"
        N_FAIL=$((N_FAIL + 1))
        FAILED_TASKS+=("${task_label}")
    fi

    local elapsed=$(($(date +%s) - START_TIME))
    local eta=""
    if [ "${N_DONE}" -gt 0 ]; then
        local avg=$((elapsed / N_DONE))
        local remaining=$(((N_TOTAL - N_DONE) * avg))
        eta=" | ETA: $((remaining / 60))m $((remaining % 60))s"
    fi
    echo "Progress: ${N_DONE}/${N_TOTAL} | OK=${N_OK} FAIL=${N_FAIL} | Elapsed: $((elapsed / 60))m${eta}"
    echo ""
}

for dataset in "${LEGACY_DATASETS[@]}"; do
    echo "=================================================================="
    echo "Dataset: ${dataset}"
    echo "=================================================================="
    for plm in "${PLMS[@]}"; do
        run_task "${plm}" "${dataset}"
    done
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================================================="
echo "Day 3.5 Legacy Retrain Summary"
echo "================================================================="
echo "Started:       $(date -d @${START_TIME} '+%Y-%m-%d %H:%M:%S')"
echo "Finished:      $(date -d @${END_TIME} '+%Y-%m-%d %H:%M:%S')"
echo "Total time:    $((ELAPSED / 60))m $((ELAPSED % 60))s"
echo ""
echo "Tasks total:   ${N_TOTAL}"
echo "Tasks passed:  ${N_OK}"
echo "Tasks failed:  ${N_FAIL}"

if [ "${#FAILED_TASKS[@]}" -gt 0 ]; then
    echo ""
    echo "Failed tasks:"
    for t in "${FAILED_TASKS[@]}"; do
        echo "  - ${t}"
    done
fi
echo "================================================================="
echo ""

echo "新结果 MCC 对比 (per task,与 Day 3 1e-4 旧结果对比):"
echo ""
printf "%-35s %-12s %-12s\n" "Task" "Day3 (1e-4)" "Day3.5 (2e-5/5e-5)"
echo "---------------------------------------------------------------"

declare -A OLD_MCC=(
    ["cppcgm_bench/esm2_t6/single"]="0.8957"
    ["cppcgm_bench/protbert/single"]="0.8395"
    ["cppcgm_bench/protbert_bfd/single"]="0.8391"
    ["cppcgm_bench/protelectra_bfd/single"]="0.9052"
    ["siamesecpp_bench/esm2_t6/single"]="0.7912"
    ["siamesecpp_bench/protbert/single"]="0.8049"
    ["siamesecpp_bench/protbert_bfd/single"]="0.8000"
    ["siamesecpp_bench/protelectra_bfd/single"]="0.7891"
    ["mlcpp2_bench/esm2_t6/single"]="0.5352"
    ["mlcpp2_bench/protbert/single"]="0.5659"
    ["mlcpp2_bench/protbert_bfd/single"]="0.3667"
    ["mlcpp2_bench/protelectra_bfd/single"]="0.5860"
)

for dataset in "${LEGACY_DATASETS[@]}"; do
    for plm in "${PLMS[@]}"; do
        TASK="${dataset}/${plm}/single"
        CONFIG="${RUNS_DIR}/${TASK}/config.json"
        if [ -f "${CONFIG}" ]; then
            NEW_MCC=$(python3 -c "import json; print(json.load(open('${CONFIG}'))['results']['best_mcc'])" 2>/dev/null || echo "n/a")
        else
            NEW_MCC="MISSING"
        fi
        printf "%-35s %-12s %-12s\n" "${TASK}" "${OLD_MCC[${TASK}]}" "${NEW_MCC}"
    done
done
echo ""

if [ "${N_FAIL}" -eq 0 ]; then
    echo "All ${N_TOTAL} legacy tasks PASSED. Ready for Day 4 (ensemble + evaluation)."
    exit 0
else
    echo "${N_FAIL} tasks FAILED. Check logs before proceeding."
    exit 1
fi
