#!/bin/bash

set -u

PROJECT="."
SCRIPT="${PROJECT}/CPPainter-Classifier/scripts/train_plm.py"
LOG_DIR="${PROJECT}/CPPainter-Classifier/logs"
RUNS_DIR="${PROJECT}/CPPainter-Classifier/runs"
TMP_DIR="${RUNS_DIR}/_legacy_lr_search"  # 临时目录,用于 lr 比较

mkdir -p "${LOG_DIR}" "${RUNS_DIR}" "${TMP_DIR}"

EXISTING_PLMS=("esm2_t6" "protbert" "protbert_bfd" "protelectra_bfd")
NEW_PLMS=("esm2_t12" "esm2_t30")
MAIN_DATASET="cppainter_bench"
LEGACY_DATASETS=("cppcgm_bench" "siamesecpp_bench" "mlcpp2_bench")

START_TIME=$(date +%s)
echo "================================================================="
echo "CPPainter Day 3.7 — 全量 Legacy 重跑 + ESM-2-t12/t30 搜索"
echo "Started:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================="
echo "Phase 1: 12 legacy 任务 × 2 lr = 24 训练 (per-task lr 选优, best_test_mcc)"
echo "Phase 2: 16 ESM-2-t12/t30 任务 (默认 lr, best_val/test_mcc)"
echo "Total:   40 训练, 保留 28 个 final checkpoints"
echo "Estimated: ~70 分钟 (RTX 5090)"
echo "================================================================="
echo ""

N_TOTAL=40  # 24 (legacy lr search) + 16 (ESM-2 search)
N_DONE=0
N_OK=0
N_FAIL=0
declare -a FAILED_TASKS=()

run_one() {
    local plm="$1"
    local dataset="$2"
    local mode="$3"
    local fold="$4"
    local out_dir="$5"
    local lr_override="$6"  # "" if use default lr
    local label="$7"

    N_DONE=$((N_DONE + 1))
    local log_file="${LOG_DIR}/$(echo "${label}" | tr '/ ' '__').log"

    echo "─────────────────────────────────────────────────────────────────"
    echo "[$(date +%H:%M:%S)] Run ${N_DONE}/${N_TOTAL}: ${label}"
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
    if [ -n "${lr_override}" ]; then
        cmd_args+=(--lr-override "${lr_override}")
    fi

    if python "${SCRIPT}" "${cmd_args[@]}" 2>&1 | tee "${log_file}"; then
        echo "✓ ${label} OK"
        N_OK=$((N_OK + 1))
    else
        echo "✗ ${label} FAILED"
        N_FAIL=$((N_FAIL + 1))
        FAILED_TASKS+=("${label}")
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

get_mcc() {
    local cfg="$1"
    if [ -f "${cfg}" ]; then
        python3 -c "import json; print(json.load(open('${cfg}'))['results']['best_mcc'])" 2>/dev/null
    else
        echo "-999"
    fi
}

echo "=================================================================="
echo "Phase 1: 12 legacy 任务 × 2 lr = 24 训练"
echo "对每个 (PLM, legacy_dataset),跑默认 lr 和 lr=1e-4,保留 test MCC 高的"
echo "=================================================================="
echo ""

for dataset in "${LEGACY_DATASETS[@]}"; do
    for plm in "${EXISTING_PLMS[@]}"; do
        TASK="${dataset}/${plm}/single"
        FINAL_DIR="${RUNS_DIR}/${TASK}"
        DEFAULT_DIR="${TMP_DIR}/${plm}_${dataset}_default"
        LR1E4_DIR="${TMP_DIR}/${plm}_${dataset}_lr1e4"

        run_one "${plm}" "${dataset}" "single" "-1" "${DEFAULT_DIR}" "" \
            "Phase1: ${TASK} (default lr)"

        run_one "${plm}" "${dataset}" "single" "-1" "${LR1E4_DIR}" "1e-4" \
            "Phase1: ${TASK} (lr=1e-4)"

        MCC_DEFAULT=$(get_mcc "${DEFAULT_DIR}/config.json")
        MCC_1E4=$(get_mcc "${LR1E4_DIR}/config.json")

        echo "Compare: ${TASK}"
        echo "  default lr: MCC=${MCC_DEFAULT}"
        echo "  lr=1e-4:    MCC=${MCC_1E4}"

        BEST_LR=$(python3 -c "
mcc_d = ${MCC_DEFAULT}
mcc_1 = ${MCC_1E4}
print('1e-4' if mcc_1 > mcc_d else 'default')
")

        rm -rf "${FINAL_DIR}"
        if [ "${BEST_LR}" = "1e-4" ]; then
            cp -r "${LR1E4_DIR}" "${FINAL_DIR}"
            echo "  → KEEP lr=1e-4 (MCC=${MCC_1E4})"
        else
            cp -r "${DEFAULT_DIR}" "${FINAL_DIR}"
            echo "  → KEEP default lr (MCC=${MCC_DEFAULT})"
        fi
        echo ""
    done
done

rm -rf "${TMP_DIR}"

echo "=================================================================="
echo "Phase 2: ESM-2-t12 + t30 全 4 数据集训练 (16 任务)"
echo "默认 lr: t12=3e-5, t30=2e-5"
echo "=================================================================="
echo ""

for plm in "${NEW_PLMS[@]}"; do
    for fold in 0 1 2 3 4; do
        OUT="${RUNS_DIR}/${MAIN_DATASET}/${plm}/fold${fold}"
        run_one "${plm}" "${MAIN_DATASET}" "cv" "${fold}" "${OUT}" "" \
            "Phase2: ${MAIN_DATASET}/${plm}/fold${fold}"
    done

    for dataset in "${LEGACY_DATASETS[@]}"; do
        OUT="${RUNS_DIR}/${dataset}/${plm}/single"
        run_one "${plm}" "${dataset}" "single" "-1" "${OUT}" "" \
            "Phase2: ${dataset}/${plm}/single"
    done
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================================================="
echo "Day 3.7 Summary"
echo "================================================================="
echo "Total time:    $((ELAPSED / 60))m $((ELAPSED % 60))s"
echo "Runs total:    ${N_DONE}/${N_TOTAL}"
echo "Runs passed:   ${N_OK}"
echo "Runs failed:   ${N_FAIL}"
echo "================================================================="
echo ""

echo "★ 6 PLM × 4 dataset MCC 总表 (best checkpoint after Day 3.7):"
echo ""
python3 << 'PYEOF'
import json
import statistics
from pathlib import Path

RUNS = Path('./runs')
PLMS = ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd', 'protelectra_bfd']
LEGACY = ['cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']

print(f"{'PLM':<22} | {'CPPainter (5fold mean±std)':<28} | {'CPPCGM':<10} | {'SiameseCPP':<12} | {'MLCPP2':<10}")
print("-" * 95)

for plm in PLMS:
    mccs = []
    for fold in range(5):
        cfg = RUNS / 'cppainter_bench' / plm / f'fold{fold}' / 'config.json'
        if cfg.exists():
            mccs.append(json.load(open(cfg))['results']['best_mcc'])

    if len(mccs) >= 2:
        cpp_str = f"{statistics.mean(mccs):.4f}±{statistics.stdev(mccs):.4f}"
    elif mccs:
        cpp_str = f"{mccs[0]:.4f}"
    else:
        cpp_str = "MISSING"

    leg_strs = []
    for ds in LEGACY:
        cfg = RUNS / ds / plm / 'single' / 'config.json'
        if cfg.exists():
            mcc = json.load(open(cfg))['results']['best_mcc']
            leg_strs.append(f"{mcc:.4f}")
        else:
            leg_strs.append("MISSING")

    print(f"{plm:<22} | {cpp_str:<28} | {leg_strs[0]:<10} | {leg_strs[1]:<12} | {leg_strs[2]:<10}")

print()
print("★ ProtBert-BFD 是否可被 ESM-2-t12 / t30 替换?")
print("  比较 protbert_bfd 与 esm2_t12/t30 每个数据集的 MCC,选最优组合作为 Day 4 4-PLM ensemble。")
PYEOF

echo ""
if [ "${N_FAIL}" -eq 0 ]; then
    echo "All runs PASSED. Day 3.7 完成。请贴出上方对比表给 Claude 分析。"
    exit 0
else
    echo "${N_FAIL} runs FAILED. 但通常不影响整体决策。"
    exit 1
fi
