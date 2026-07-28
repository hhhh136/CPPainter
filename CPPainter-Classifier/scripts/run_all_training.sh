#!/bin/bash

set -u   # 未定义变量报错(但不 set -e,允许任务失败继续)

PROJECT="."
SCRIPT="${PROJECT}/CPPainter-Classifier/scripts/train_plm.py"
LOG_DIR="${PROJECT}/CPPainter-Classifier/logs"
RUNS_DIR="${PROJECT}/CPPainter-Classifier/runs"
SUMMARY_FILE="${RUNS_DIR}/ALL_RESULTS.json"

mkdir -p "${LOG_DIR}" "${RUNS_DIR}"

PLMS=(
    "esm2_t6"           # 最快,每折 ~30s,先跑能快速看到全貌
    "protbert"          # 419.9M
    "protbert_bfd"      # 419.9M
    "protelectra_bfd"   # 682.6M (最慢,最后跑)
)

START_TIME=$(date +%s)
echo "================================================================="
echo "CPPainter Day 3 — Full Training (32 tasks)"
echo "Started:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================="
echo "Project:    ${PROJECT}"
echo "Script:     ${SCRIPT}"
echo "Output dir: ${RUNS_DIR}/"
echo "Estimated:  ~5 hours total (RTX 5090)"
echo "================================================================="
echo ""

N_TOTAL=32
N_DONE=0
N_OK=0
N_FAIL=0
declare -a FAILED_TASKS=()

run_task() {
    local plm="$1"
    local dataset="$2"
    local mode="$3"
    local fold="$4"          # -1 if mode=single
    local task_label="$5"    # "cppainter_bench/protbert/fold0" etc.

    N_DONE=$((N_DONE + 1))
    local out_dir="${RUNS_DIR}/${task_label}"
    local log_file="${LOG_DIR}/$(echo "${task_label}" | tr '/' '_').log"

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

echo "=================================================================="
echo "Phase 1/4: CPPainter-Bench (5-fold CV, 20 tasks)"
echo "=================================================================="
for plm in "${PLMS[@]}"; do
    for fold in 0 1 2 3 4; do
        run_task "${plm}" "cppainter_bench" "cv" "${fold}" \
            "cppainter_bench/${plm}/fold${fold}"
    done
done

echo "=================================================================="
echo "Phase 2/4: CPPCGM-Bench (single, 4 tasks)"
echo "=================================================================="
for plm in "${PLMS[@]}"; do
    run_task "${plm}" "cppcgm_bench" "single" "-1" \
        "cppcgm_bench/${plm}/single"
done

echo "=================================================================="
echo "Phase 3/4: SiameseCPP-Bench (single, 4 tasks)"
echo "=================================================================="
for plm in "${PLMS[@]}"; do
    run_task "${plm}" "siamesecpp_bench" "single" "-1" \
        "siamesecpp_bench/${plm}/single"
done

echo "=================================================================="
echo "Phase 4/4: MLCPP2-Bench (single, 4 tasks)"
echo "=================================================================="
for plm in "${PLMS[@]}"; do
    run_task "${plm}" "mlcpp2_bench" "single" "-1" \
        "mlcpp2_bench/${plm}/single"
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================================================="
echo "Day 3 Training Summary"
echo "================================================================="
echo "Started:       $(date -d @${START_TIME} '+%Y-%m-%d %H:%M:%S')"
echo "Finished:      $(date -d @${END_TIME} '+%Y-%m-%d %H:%M:%S')"
echo "Total time:    $((ELAPSED / 3600))h $(((ELAPSED % 3600) / 60))m $((ELAPSED % 60))s"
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
echo "Aggregating per-task results into ${SUMMARY_FILE} ..."
python3 << PYEOF
import json
from pathlib import Path

runs_dir = Path("${RUNS_DIR}")
all_results = {
    "started":   $(date -d @${START_TIME} +%s),
    "finished":  $(date +%s),
    "elapsed_seconds": ${ELAPSED},
    "n_total":   ${N_TOTAL},
    "n_passed":  ${N_OK},
    "n_failed":  ${N_FAIL},
    "tasks": {},
}

for cfg_path in sorted(runs_dir.rglob("config.json")):
    if "sanity_check" in str(cfg_path):
        continue
    rel = str(cfg_path.parent.relative_to(runs_dir))
    with open(cfg_path) as f:
        cfg = json.load(f)
    all_results["tasks"][rel] = {
        "plm":       cfg["args"]["plm"],
        "dataset":   cfg["args"]["dataset"],
        "mode":      cfg["args"]["mode"],
        "fold":      cfg["args"]["fold"],
        "best_epoch":  cfg["results"]["best_epoch"],
        "best_mcc":    cfg["results"]["best_mcc"],
        "final_metrics": cfg["results"]["final_metrics"],
        "training_time_sec": cfg["training_time_sec"],
    }

with open("${SUMMARY_FILE}", "w") as f:
    json.dump(all_results, f, indent=2)

print(f"Wrote {len(all_results['tasks'])} task results.")
PYEOF

echo ""
echo "All-tasks summary: ${SUMMARY_FILE}"
echo ""

if [ "${N_FAIL}" -eq 0 ]; then
    echo "All ${N_TOTAL} tasks PASSED. Ready for Day 4 (ensemble + evaluation)."
    exit 0
else
    echo "${N_FAIL} tasks FAILED. Check logs in ${LOG_DIR}/ before Day 4."
    exit 1
fi
