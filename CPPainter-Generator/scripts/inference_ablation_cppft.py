import sys
sys.path.insert(0, 'scripts')
import torch
import numpy as np
import json
from pathlib import Path
from transformers import EsmTokenizer, EsmForMaskedLM
from cpp_painter_network_ablation import AgentAblation
from cpp_painter_func import scoring_function, get_predictor
ESM_PATH = './generator/models/esm2_t6_8M_CPP_finetuned'
OUTPUT_DIR = Path('./results/ablation_inference_cppft')
OUTPUT_DIR.mkdir(exist_ok=True)
POOLS = {'cellppd99': 'data/evolve_inputs/cellppd_99.txt', 'signalp': 'data/SignalP708.txt', 'random_negprot': 'data/random_pools/random_200_negprot.txt'}
MODES = ['full', 'no_mutator', 'no_esm']
PRETRAINED = 'results/rlloop_known_seeds/best_mutator.pt'
MAX_LENGTH = 41
ITERATIONS = 8
BATCH_SIZE = 128
N_REPEATS = 3
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Loading CPP-finetuned ESM-2 MLM from {ESM_PATH}...')
tokenizer = EsmTokenizer.from_pretrained(ESM_PATH)
mlm = EsmForMaskedLM.from_pretrained(ESM_PATH).to(DEVICE).eval()
print(f'  CPP-FT ESM-2 loaded: {sum((p.numel() for p in mlm.parameters())) / 1000000.0:.1f}M params')
print('Loading 5-PLM classifier...')
predictor = get_predictor(device=DEVICE)

def load_seqs(path):
    seqs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.lower() == 'sequence':
                continue
            if not all((c in 'ACDEFGHIKLMNPQRSTVWY' for c in line)):
                continue
            seqs.append(line)
    return seqs

def run_ablation(seqs, mode, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    agent = AgentAblation(esm_model=mlm, esm_tokenizer=tokenizer, max_length=MAX_LENGTH, device=DEVICE, temperature=2.0, ablation_mode=mode)
    ckpt = torch.load(PRETRAINED, map_location=DEVICE)
    state_dict = ckpt.get('mutator_state_dict', ckpt)
    agent.mutator.load_state_dict(state_dict)
    agent.mutator.eval()
    all_new_seqs = []
    with torch.no_grad():
        for i in range(0, len(seqs), BATCH_SIZE):
            batch = seqs[i:i + BATCH_SIZE]
            if len(batch) < 2:
                batch = batch * 2
                batch = batch[:max(2, len(batch))]
            new_seqs, _ = agent.sample(batch, iterations=ITERATIONS)
            all_new_seqs.extend(new_seqs[:len(seqs) - i] if i + BATCH_SIZE > len(seqs) else new_seqs)
    scores = scoring_function(all_new_seqs[:len(seqs)])
    return scores
all_results = {}
print(f'\n{'=' * 60}')
print(f'Inference ablation with CPP-FT ESM-2: 3 pools × 3 modes × {N_REPEATS} repeats')
print(f'{'=' * 60}')
for pool_name, seq_path in POOLS.items():
    print(f'\n--- Pool: {pool_name} ---')
    seqs = load_seqs(seq_path)
    print(f'  n = {len(seqs)}')
    baseline_scores = scoring_function(seqs)
    print(f'  baseline (direct): {baseline_scores.mean():.4f}')
    pool_results = {'baseline_direct': float(baseline_scores.mean())}
    for mode in MODES:
        print(f'\n  Mode: {mode}')
        repeat_means = []
        for seed_idx in range(N_REPEATS):
            seed = 42 + seed_idx * 7
            scores = run_ablation(seqs, mode, seed)
            repeat_means.append(scores.mean())
            print(f'    seed={seed}: mean = {scores.mean():.4f}')
        avg_mean = float(np.mean(repeat_means))
        std_mean = float(np.std(repeat_means))
        delta = avg_mean - baseline_scores.mean()
        pool_results[mode] = {'mean': avg_mean, 'std': std_mean, 'delta_from_baseline': float(delta), 'repeat_means': [float(m) for m in repeat_means]}
        print(f'    avg over {N_REPEATS} seeds: {avg_mean:.4f} ± {std_mean:.4f} (Δ={delta:+.4f})')
    all_results[pool_name] = pool_results
output_file = OUTPUT_DIR / 'ablation_cppft_results.json'
with open(output_file, 'w') as f:
    json.dump(all_results, f, indent=2)
print(f'\n✓ Saved: {output_file}')
print(f'\n{'=' * 80}')
print(f'CPP-FT ESM-2 results:')
print(f'{'Pool':<22} | {'baseline':>10} | {'full':>10} | {'no_mutator':>12} | {'no_esm':>10}')
print(f'{'-' * 22} | {'-' * 10} | {'-' * 10} | {'-' * 12} | {'-' * 10}')
for pool, res in all_results.items():
    row = f'{pool:<22} | {res['baseline_direct']:>10.4f} | '
    row += f'{res['full']['mean']:>10.4f} | '
    row += f'{res['no_mutator']['mean']:>12.4f} | '
    row += f'{res['no_esm']['mean']:>10.4f}'
    print(row)
print()
print(f'Δ from baseline:')
print(f'{'Pool':<22} | {'Δ_full':>10} | {'Δ_no_mut':>12} | {'Δ_no_esm':>10}')
print(f'{'-' * 22} | {'-' * 10} | {'-' * 12} | {'-' * 10}')
for pool, res in all_results.items():
    bsl = res['baseline_direct']
    row = f'{pool:<22} | {res['full']['mean'] - bsl:>+10.4f} | '
    row += f'{res['no_mutator']['mean'] - bsl:>+12.4f} | '
    row += f'{res['no_esm']['mean'] - bsl:>+10.4f}'
    print(row)
print(f'\n{'=' * 80}')
print(f'Comparison: CPP-FT vs Original ESM-2 (full mode):')
orig_path = Path('./results/ablation_inference/ablation_inference_results.json')
if orig_path.exists():
    with open(orig_path) as f:
        orig_results = json.load(f)
    print(f'{'Pool':<22} | {'Orig full':>10} | {'CPP-FT full':>12} | {'Diff':>8}')
    print(f'{'-' * 22} | {'-' * 10} | {'-' * 12} | {'-' * 8}')
    for pool in POOLS:
        orig_full = orig_results[pool]['full']['mean']
        ft_full = all_results[pool]['full']['mean']
        diff = ft_full - orig_full
        print(f'{pool:<22} | {orig_full:>10.4f} | {ft_full:>12.4f} | {diff:>+8.4f}')
    print()
    print(f'Comparison: full vs no_esm (does CPP-FT make ESM-2 useful?):')
    print(f'{'Pool':<22} | {'Orig (full-no_esm)':>20} | {'CPP-FT (full-no_esm)':>22}')
    print(f'{'-' * 22} | {'-' * 20} | {'-' * 22}')
    for pool in POOLS:
        orig_diff = orig_results[pool]['full']['mean'] - orig_results[pool]['no_esm']['mean']
        ft_diff = all_results[pool]['full']['mean'] - all_results[pool]['no_esm']['mean']
        print(f'{pool:<22} | {orig_diff:>+20.4f} | {ft_diff:>+22.4f}')
else:
    print(f'  Original ablation not found at {orig_path}, skipping comparison.')
