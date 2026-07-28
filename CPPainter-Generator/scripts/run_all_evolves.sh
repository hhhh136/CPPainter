#!/bin/bash

set -e  # exit on error

ROOT="./CPPainter-Generator"
SCRIPTS="$ROOT/scripts"
DATA="$ROOT/data/evolve_inputs"
RESULTS="$ROOT/results"
LOGS="$ROOT/logs"
PRETRAINED="$RESULTS/rlloop_random_seeds/best_mutator.pt"

mkdir -p "$LOGS"

echo "======================================================================"
echo "CPPainter-Generator: Run all 3 RLevolve experiments"
echo "======================================================================"
echo "Pretrained Mutator: $PRETRAINED"
echo ""

if [ ! -f "$PRETRAINED" ]; then
    echo "❌ Pretrained Mutator not found: $PRETRAINED"
    echo "   Run RLloop (Phase 1) first."
    exit 1
fi

cd "$SCRIPTS"

echo ""
echo "─── Evolve 1/3: CellPPD-99 (n=99, known CPPs, 10 steps) ───"
python cpp_painter_rlevolve.py \
    --seq_path "$DATA/cellppd_99.txt" \
    --pretrained "$PRETRAINED" \
    --output_dir "$RESULTS/rlevolve_cellppd99" \
    --n_steps 10 \
    2>&1 | tee "$LOGS/evolve_cellppd99.log"

echo ""
echo "─── Evolve 2/3: high_pcpp_200 (n=200, high-quality CPPs, 10 steps) ───"
python cpp_painter_rlevolve.py \
    --seq_path "$DATA/high_pcpp_200.txt" \
    --pretrained "$PRETRAINED" \
    --output_dir "$RESULTS/rlevolve_high_pcpp200" \
    --n_steps 10 \
    2>&1 | tee "$LOGS/evolve_high_pcpp200.log"

echo ""
echo "─── Evolve 3/3: random_200 (n=200, de novo design, 20 steps) ───"
python cpp_painter_rlevolve.py \
    --seq_path "$DATA/random_200.txt" \
    --pretrained "$PRETRAINED" \
    --output_dir "$RESULTS/rlevolve_random200" \
    --n_steps 20 \
    2>&1 | tee "$LOGS/evolve_random200.log"

echo ""
echo "======================================================================"
echo "All 3 RLevolve experiments complete!"
echo "  Results in: $RESULTS/rlevolve_*"
echo "  Logs in:    $LOGS/evolve_*.log"
echo "======================================================================"
