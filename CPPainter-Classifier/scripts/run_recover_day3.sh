#!/bin/bash

set -u

PROJECT="."
SCRIPT="${PROJECT}/CPPainter-Classifier/scripts/train_plm.py"
LOG_DIR="${PROJECT}/CPPainter-Classifier/logs"
RUNS_DIR="${PROJECT}/CPPainter-Classifier/runs"

mkdir -p "${LOG_DIR}" "${RUNS_DIR}"

declare -a TASKS_TO_RECOVER=(
    "esm2_t6          cppcgm_bench"     # Day3 0.8957 > Day3.5 0.8740
    "protbert         cppcgm_bench"     # Day3 0.8395 > Day3.5 0.8246
    "protbert_bfd     cppcgm_bench"     # Day3 0.8391 > Day3.5 0.8264
    "protelectra_bfd  cppcgm_bench"     # Day3 0.9052 > Day3.5 0.8359
    "protbert_bfd     siamesecpp_bench" # Day3 0.8000 > Day3.5 0.7747
    "protbert         mlcpp2_bench"     # Day3 0.5659 > Day3.5 0.4478
    "protelectra_bfd  mlcpp2_bench"     # Day3 0.5860 > Day3.5 0.4024
)

START_TIME=$(date +%s)
echo "================================================================="
echo "CPPainter Day 3.6 — 恢复 Day 3 (lr=1e-4) 7 个赢任务"
echo "Started:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================="
echo "Tasks:      7 (Day 3 在这些 (PLM, dataset) 组合上比 Day 3.5 更优)"
echo "lr:         1e-4 (CPPCGM 原始协议)"
echo "Estimated:  ~15 分钟 (RTX 5090)"
echo "================================================================="
echo ""

N_TOTAL=7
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
    local log_file="${LOG_DIR}/$(echo "recover_day3_${task_label}" | tr '/' '_').log"

    echo "─────────────────────────────────────────────────────────────────"
    echo "[$(date +%H:%M:%S)] Task ${N_DONE}/${N_TOTAL}: ${task_label} (lr=1e-4)"
    echo "─────────────────────────────────────────────────────────────────"

    rm -rf "${out_dir}"

    cd "${PROJECT}"
    if python "${SCRIPT}" \
        --plm "${plm}" \
        --dataset "${dataset}" \
        --mode single \
        --lr-override 1e-4 \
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

for task_str in "${TASKS_TO_RECOVER[@]}"; do
    read -r plm dataset <<< "${task_str}"
    run_task "${plm}" "${dataset}"
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================================================="
echo "Day 3.6 (Recover Day 3) Summary"
echo "================================================================="
echo "Total time:    $((ELAPSED / 60))m $((ELAPSED % 60))s"
echo "Tasks passed:  ${N_OK}/${N_TOTAL}"
echo "Tasks failed:  ${N_FAIL}"
echo "================================================================="
echo ""

echo "恢复结果验证 (新 lr=1e-4 vs Day 3 原始 lr=1e-4 数字):"
echo ""
printf "%-40s %-15s %-15s\n" "Task" "Day3 原始 MCC" "Day3.6 恢复 MCC"
echo "------------------------------------------------------------------------"

declare -A DAY3_MCC=(
    ["cppcgm_bench/esm2_t6/single"]="0.8957"
    ["cppcgm_bench/protbert/single"]="0.8395"
    ["cppcgm_bench/protbert_bfd/single"]="0.8391"
    ["cppcgm_bench/protelectra_bfd/single"]="0.9052"
    ["siamesecpp_bench/protbert_bfd/single"]="0.8000"
    ["mlcpp2_bench/protbert/single"]="0.5659"
    ["mlcpp2_bench/protelectra_bfd/single"]="0.5860"
)

for task_str in "${TASKS_TO_RECOVER[@]}"; do
    read -r plm dataset <<< "${task_str}"
    TASK="${dataset}/${plm}/single"
    CONFIG="${RUNS_DIR}/${TASK}/config.json"
    if [ -f "${CONFIG}" ]; then
        NEW_MCC=$(python3 -c "import json; print(json.load(open('${CONFIG}'))['results']['best_mcc'])" 2>/dev/null || echo "n/a")
    else
        NEW_MCC="MISSING"
    fi
    printf "%-40s %-15s %-15s\n" "${TASK}" "${DAY3_MCC[${TASK}]}" "${NEW_MCC}"
done
echo ""

if [ "${N_FAIL}" -eq 0 ]; then
    echo "All ${N_TOTAL} tasks PASSED. Day 3 protocol 已恢复。"
    exit 0
else
    echo "${N_FAIL} tasks FAILED."
    exit 1
fi
