#!/bin/bash

set -u
PROJECT="."
SCRIPT="${PROJECT}/CPPainter-Classifier/scripts/train_cppcgm_cv.py"
LOG_DIR="${PROJECT}/CPPainter-Classifier/logs"
mkdir -p "${LOG_DIR}"

cd "${PROJECT}"

echo "============================================================"
echo "[$(date)] 开始 seed=42(25 任务)"
echo "============================================================"
python "${SCRIPT}" --seed 42 2>&1 | tee "${LOG_DIR}/cppcgm_cv_seed42.log"

echo ""
echo "============================================================"
echo "[$(date)] 开始 seed=3407(25 任务)"
echo "============================================================"
python "${SCRIPT}" --seed 3407 2>&1 | tee "${LOG_DIR}/cppcgm_cv_seed3407.log"

echo ""
echo "============================================================"
echo "[$(date)] 全部完成"
echo "============================================================"
echo ""
echo "下一步: 跑 ensemble 评估"
echo "  python ${PROJECT}/CPPainter-Classifier/scripts/ensemble_eval_cppcgm_cv.py --seed 42"
echo "  python ${PROJECT}/CPPainter-Classifier/scripts/ensemble_eval_cppcgm_cv.py --seed 3407"
