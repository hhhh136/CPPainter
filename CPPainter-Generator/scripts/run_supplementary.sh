#!/bin/bash

set -e

ROOT="./CPPainter-Generator"
SCRIPTS="$ROOT/scripts"
DATA="$ROOT/data"
RESULTS="$ROOT/results"
LOGS="$ROOT/logs"
HF="./data/external/hf_models"
ESM_BASE="$HF/esm2_t6_8M_UR50D"
ESM_FT="$HF/esm2_t6_8M_CPP_finetuned"
MUTATOR="$RESULTS/rlloop_random_seeds/best_mutator.pt"

mkdir -p "$LOGS"
cd "$SCRIPTS"

echo "######################################################################"
echo "# CPPainter-Generator Supplementary Experiments"
echo "######################################################################"

echo ""
echo "═══ TASK 1: Fine-tune ESM-2 MLM on CPPs ═══"
python finetune_esm_mlm.py \
    --train_file "$DATA/rl_seeds.txt" \
    --base_model "$ESM_BASE" \
    --output_dir "$ESM_FT" \
    --epochs 2 --mlm_prob 0.20 --lr 3e-4 \
    2>&1 | tee "$LOGS/finetune_esm.log"

echo ""
echo "═══ TASK 1b: RLloop with fine-tuned ESM (random seeds) ═══"
python cpp_painter_rlloop.py \
    --seq_path "$DATA/random_seeds.txt" \
    --esm_path "$ESM_FT" \
    --ckpt_dir "$RESULTS/rlloop_random_ft" \
    2>&1 | tee "$LOGS/rlloop_random_ft.log"

echo ""
echo "═══ TASK 1c: RLevolve random200 with fine-tuned ESM ═══"
python cpp_painter_rlevolve.py \
    --seq_path "$DATA/evolve_inputs/random_200.txt" \
    --pretrained "$RESULTS/rlloop_random_ft/best_mutator.pt" \
    --esm_path "$ESM_FT" \
    --output_dir "$RESULTS/rlevolve_random200_ft" \
    --n_steps 20 \
    2>&1 | tee "$LOGS/evolve_random200_ft.log"

echo ""
echo "═══ TASK 2: SignalP seed preparation ═══"
python prepare_signalp_seeds.py 2>&1 | tee "$LOGS/prepare_signalp.log"

echo ""
echo "═══ TASK 2b: RLevolve on SignalP (reverse design) ═══"
python cpp_painter_rlevolve.py \
    --seq_path "$DATA/evolve_inputs/signalp.txt" \
    --pretrained "$MUTATOR" \
    --esm_path "$ESM_BASE" \
    --output_dir "$RESULTS/rlevolve_signalp" \
    --n_steps 10 \
    2>&1 | tee "$LOGS/evolve_signalp.log"

echo ""
echo "═══ TASK 3: Ablation baselines ═══"
python cpp_painter_baselines.py \
    --seq_path "$DATA/evolve_inputs/random_200.txt" \
    --mutator "$MUTATOR" \
    --esm_path "$ESM_BASE" \
    --output_dir "$RESULTS/baselines" \
    --iterations 8 \
    2>&1 | tee "$LOGS/baselines.log"

echo ""
echo "######################################################################"
echo "# All supplementary experiments complete!"
echo "#   - Fine-tuned ESM:    $ESM_FT"
echo "#   - RLloop (FT):        $RESULTS/rlloop_random_ft"
echo "#   - RLevolve rand (FT): $RESULTS/rlevolve_random200_ft"
echo "#   - SignalP:            $RESULTS/rlevolve_signalp"
echo "#   - Baselines:          $RESULTS/baselines"
echo "######################################################################"
