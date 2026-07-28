#!/bin/bash

set -e

ROOT="./CPPainter-Generator"
SCRIPTS="$ROOT/scripts"
DATA="$ROOT/data/evolve_inputs"
RESULTS="$ROOT/results"
LOGS="$ROOT/logs"
PRETRAINED="$RESULTS/rlloop_random_seeds/best_mutator.pt"

mkdir -p "$LOGS"

echo "======================================================================"
echo "Mid-difficulty CPP optimization (P_CPP ∈ [0.4, 0.8])"
echo "======================================================================"
echo "Pretrained Mutator: $PRETRAINED"

if [ ! -f "$PRETRAINED" ]; then
    echo "❌ Pretrained Mutator not found"
    exit 1
fi

if [ ! -f "$DATA/mid_pcpp_seeds.txt" ]; then
    echo "❌ Mid P_CPP seeds not found. Run prepare_mid_pcpp_seeds.py first."
    exit 1
fi

cd "$SCRIPTS"

python cpp_painter_rlevolve.py \
    --seq_path "$DATA/mid_pcpp_seeds.txt" \
    --pretrained "$PRETRAINED" \
    --output_dir "$RESULTS/rlevolve_mid_pcpp" \
    --n_steps 10 \
    2>&1 | tee "$LOGS/evolve_mid_pcpp.log"

echo ""
echo "======================================================================"
echo "Mid-P_CPP optimization complete!"
echo "  Output: $RESULTS/rlevolve_mid_pcpp"
echo "  Log:    $LOGS/evolve_mid_pcpp.log"
echo "======================================================================"
