#!/bin/bash

set -u

PROJECT="."
SCRIPT="${PROJECT}/CPPainter-Classifier/scripts/train_plm.py"
LOG_DIR="${PROJECT}/CPPainter-Classifier/logs"
RUNS_DIR="${PROJECT}/CPPainter-Classifier/runs"

mkdir -p "${LOG_DIR}" "${RUNS_DIR}"

NEW_PLMS=("esm2_t12" "esm2_t30")
MAIN_DATASET="cppainter_bench"
LEGACY_DATASETS=("cppcgm_bench" "siamesecpp_bench" "mlcpp2_bench")

START_TIME=$(date +%s)
echo "================================================================="
echo "CPPainter Day 3.6 — ESM-2-t12 + t30 PLM 候选搜索"
echo "Started:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================="
echo "PLMs:       ${NEW_PLMS[*]}"
echo "Datasets:   ${MAIN_DATASET} (5-fold CV) + ${LEGACY_DATASETS[*]} (single)"
echo "Tasks:      16 (2 PLMs × 8 tasks each)"
echo "Estimated:  ~45 minutes (RTX 5090)"
echo "================================================================="
echo ""

N_TOTAL=16
N_DONE=0
N_OK=0
N_FAIL=0
declare -a FAILED_TASKS=()

run_task() {
    local plm="$1"
    local dataset="$2"
    local mode="$3"
    local fold="$4"
    local task_label="$5"

    N_DONE=$((N_DONE + 1))
    local out_dir="${RUNS_DIR}/${task_label}"
    local log_file="${LOG_DIR}/$(echo "esm2_search_${task_label}" | tr '/' '_').log"

    echo "─────────────────────────────────────────────────────────────────"
    echo "[$(date +%H:%M:%S)] Task ${N_DONE}/${N_TOTAL}: ${task_label}"
    echo "─────────────────────────────────────────────────────────────────"

    rm -rf "${out_dir}"

    cd "${PROJECT}"
    local cmd_args=(
        --plm "${plm}"
        --dataset "${dataset}"
        --mode "${mode}"
        --output-dir "${out_dir}"
    )
    if [ "${mode}" = "cv" ]; then
        cmd_args+=(--fold "${fold}")
    fi

    if python "${SCRIPT}" "${cmd_args[@]}" 2>&1 | tee "${log_file}"; then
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

for plm in "${NEW_PLMS[@]}"; do
    echo "=================================================================="
    echo "Phase: ${plm}"
    echo "=================================================================="

    for fold in 0 1 2 3 4; do
        run_task "${plm}" "${MAIN_DATASET}" "cv" "${fold}" \
            "${MAIN_DATASET}/${plm}/fold${fold}"
    done

    for dataset in "${LEGACY_DATASETS[@]}"; do
        run_task "${plm}" "${dataset}" "single" "-1" \
            "${dataset}/${plm}/single"
    done
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================================================="
echo "Day 3.6 (ESM-2 Search) Summary"
echo "================================================================="
echo "Total time:    $((ELAPSED / 60))m $((ELAPSED % 60))s"
echo "Tasks passed:  ${N_OK}/${N_TOTAL}"
echo "Tasks failed:  ${N_FAIL}"
echo "================================================================="
echo ""

echo "ESM-2 系列 vs ProtBert-BFD 性能对比 (per-task 最优 MCC):"
echo ""
printf "%-30s %-12s %-12s %-12s %-12s\n" "Task" "ProtBert-BFD" "ESM-2 t6" "ESM-2 t12" "ESM-2 t30"
echo "----------------------------------------------------------------------------------------"

declare -A BFD_MCC=(
    ["cppainter_bench_5fold"]="0.9279"
    ["cppcgm_bench/protbert_bfd/single"]="0.8391"
    ["siamesecpp_bench/protbert_bfd/single"]="0.8000"
    ["mlcpp2_bench/protbert_bfd/single"]="0.4477"
)

declare -A T6_MCC=(
    ["cppainter_bench_5fold"]="0.9313"
    ["cppcgm_bench/esm2_t6/single"]="0.8957"
    ["siamesecpp_bench/esm2_t6/single"]="0.8354"
    ["mlcpp2_bench/esm2_t6/single"]="0.5394"
)

get_5fold_mean() {
    local plm="$1"
    python3 -c "
import json
from pathlib import Path
mccs = []
for fold in range(5):
    cfg = Path('${RUNS_DIR}') / 'cppainter_bench' / '${plm}' / f'fold{fold}' / 'config.json'
    if cfg.exists():
        c = json.load(open(cfg))
        mccs.append(c['results']['best_mcc'])
if mccs:
    print(f'{sum(mccs)/len(mccs):.4f}')
else:
    print('MISSING')
" 2>/dev/null
}

get_single_mcc() {
    local task="$1"
    local cfg="${RUNS_DIR}/${task}/config.json"
    if [ -f "${cfg}" ]; then
        python3 -c "import json; print(f\"{json.load(open('${cfg}'))['results']['best_mcc']:.4f}\")" 2>/dev/null
    else
        echo "MISSING"
    fi
}

T12_CPP=$(get_5fold_mean "esm2_t12")
T30_CPP=$(get_5fold_mean "esm2_t30")
printf "%-30s %-12s %-12s %-12s %-12s\n" "CPPainter (5-fold mean)" "${BFD_MCC[cppainter_bench_5fold]}" "${T6_MCC[cppainter_bench_5fold]}" "${T12_CPP}" "${T30_CPP}"

for dataset in "${LEGACY_DATASETS[@]}"; do
    T12_MCC=$(get_single_mcc "${dataset}/esm2_t12/single")
    T30_MCC=$(get_single_mcc "${dataset}/esm2_t30/single")
    BFD_KEY="${dataset}/protbert_bfd/single"
    T6_KEY="${dataset}/esm2_t6/single"
    printf "%-30s %-12s %-12s %-12s %-12s\n" "${dataset}" "${BFD_MCC[${BFD_KEY}]}" "${T6_MCC[${T6_KEY}]}" "${T12_MCC}" "${T30_MCC}"
done
echo ""

if [ "${N_FAIL}" -eq 0 ]; then
    echo "All ${N_TOTAL} tasks PASSED."
    echo ""
    echo "Day 3.6 完成。请贴出上方对比表给 Claude 分析。"
    exit 0
else
    echo "${N_FAIL} tasks FAILED."
    exit 1
fi
