import os
import argparse
import random
import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import List, Tuple
from transformers import EsmTokenizer, EsmForMaskedLM
from cpp_painter_network import Agent, gather_log_probs
from cpp_painter_func import scoring_function, get_predictor
AA_VOCAB = 'ACDEFGHIKLMNPQRSTVWY'

def parse_args():
    p = argparse.ArgumentParser(description='CPPainter baselines / ablations')
    p.add_argument('--seq_path', type=str, default='./data/evolve_inputs/random_200.txt')
    p.add_argument('--mutator', type=str, default='./results/rlloop_random_seeds/best_mutator.pt')
    p.add_argument('--esm_path', type=str, default='./external/hf_models/esm2_t6_8M_UR50D')
    p.add_argument('--output_dir', type=str, default='./results/baselines')
    p.add_argument('--max_length', type=int, default=41)
    p.add_argument('--temperature', type=float, default=2.0)
    p.add_argument('--iterations', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_seeds(path):
    return [l.strip().upper() for l in Path(path).read_text().splitlines() if l.strip()]

@torch.no_grad()
def sample_full(agent: Agent, seqs: List[str], iterations: int) -> List[str]:
    new_seqs, _ = agent.sample(seqs, iterations=iterations)
    return new_seqs

@torch.no_grad()
def sample_random_fill(agent: Agent, seqs: List[str], iterations: int) -> List[str]:
    device = agent.device
    B = len(seqs)
    input_ids = agent._tokenize(seqs)
    aa_token_ids = agent.aa_token_ids
    for _ite in range(iterations):
        clipped = input_ids.clamp(0, agent.max_length - 1)
        att_prob = agent.mutator(clipped)
        valid = agent._valid_position_mask(input_ids).float()
        att_prob = att_prob * valid
        att_prob = att_prob / att_prob.sum(dim=1, keepdim=True).clamp(min=1e-09)
        mut_site = torch.multinomial(att_prob, 1).squeeze(1)
        cur = input_ids[torch.arange(B, device=device), mut_site]
        rand_idx = torch.randint(len(aa_token_ids), (B,), device=device)
        new_tok = aa_token_ids[rand_idx]
        same = new_tok == cur
        if same.any():
            rand_idx2 = (rand_idx + 1) % len(aa_token_ids)
            new_tok = torch.where(same, aa_token_ids[rand_idx2], new_tok)
        input_ids[torch.arange(B, device=device), mut_site] = new_tok
    return agent._decode(input_ids)

@torch.no_grad()
def sample_random_pos(agent: Agent, seqs: List[str], iterations: int) -> List[str]:
    device = agent.device
    B = len(seqs)
    input_ids = agent._tokenize(seqs)
    for _ite in range(iterations):
        valid = agent._valid_position_mask(input_ids).float()
        probs = valid / valid.sum(dim=1, keepdim=True).clamp(min=1e-09)
        mut_site = torch.multinomial(probs, 1).squeeze(1)
        masked = input_ids.clone()
        masked[torch.arange(B, device=device), mut_site] = agent.mask_id
        with torch.amp.autocast('cuda', dtype=torch.float16):
            logits = agent.esm(masked).logits
        logits = logits.float()
        at_mask = logits[torch.arange(B, device=device), mut_site, :]
        aa_logits = at_mask[:, agent.aa_token_ids]
        aa_probs = F.softmax(aa_logits / agent.temperature, dim=-1)
        cur = input_ids[torch.arange(B, device=device), mut_site]
        match = cur.unsqueeze(1) == agent.aa_token_ids.unsqueeze(0)
        aa_probs = aa_probs * (~match).float()
        aa_probs = aa_probs / aa_probs.sum(dim=1, keepdim=True).clamp(min=1e-09)
        new_idx = torch.multinomial(aa_probs, 1).squeeze(1)
        input_ids[torch.arange(B, device=device), mut_site] = agent.aa_token_ids[new_idx]
    return agent._decode(input_ids)

def sample_pure_random(seqs: List[str], seed: int=123) -> List[str]:
    rng = random.Random(seed)
    out = []
    for s in seqs:
        L = len(s)
        out.append(''.join((rng.choice(AA_VOCAB) for _ in range(L))))
    return out

def main():
    args = parse_args()
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'config.json', 'w') as f:
        json.dump(vars(args), f, indent=2)
    print('=' * 70)
    print('CPPainter-Generator: Ablation Baselines')
    print('=' * 70)
    seeds = load_seeds(args.seq_path)
    print(f'Loaded {len(seeds)} input seeds from {Path(args.seq_path).name}')
    print(f'Loading ESM-2 MLM from {Path(args.esm_path).name} ...')
    tokenizer = EsmTokenizer.from_pretrained(args.esm_path)
    esm = EsmForMaskedLM.from_pretrained(args.esm_path).to(device).eval()
    agent = Agent(esm, tokenizer, max_length=args.max_length, device=device, temperature=args.temperature)
    print(f'Loading trained Mutator from {Path(args.mutator).name} ...')
    ckpt = torch.load(args.mutator, map_location=device)
    state = ckpt.get('mutator_state_dict', ckpt)
    agent.mutator.load_state_dict(state)
    agent.mutator.eval()
    print('Warming up 5-PLM ensemble (reward) ...')
    get_predictor(device=device)
    init_scores = scoring_function(seeds)
    print(f'\nInitial seeds: mean P_CPP = {init_scores.mean():.4f}\n')
    results = {}
    print('Running FULL (trained Mutator + ESM fill) ...')
    full = sample_full(agent, seeds, args.iterations)
    results['full'] = (full, scoring_function(full))
    print('Running Baseline 1 (trained Mutator + RANDOM fill) ...')
    b1 = sample_random_fill(agent, seeds, args.iterations)
    results['b1_random_fill'] = (b1, scoring_function(b1))
    print('Running Baseline 2 (RANDOM position + ESM fill) ...')
    b2 = sample_random_pos(agent, seeds, args.iterations)
    results['b2_random_pos'] = (b2, scoring_function(b2))
    print('Running Baseline 3 (pure random generation) ...')
    b3 = sample_pure_random(seeds, seed=args.seed)
    results['b3_pure_random'] = (b3, scoring_function(b3))
    print('\n' + '=' * 70)
    print('Ablation comparison (same input, same budget)')
    print('=' * 70)
    print(f'{'Method':<32} | {'mean P_CPP':<12} | {'Δ vs init':<12} | {'%>0.9':<8}')
    print('-' * 70)
    print(f'{'(initial seeds)':<32} | {init_scores.mean():<12.4f} | {'—':<12} | {(init_scores > 0.9).sum() / len(init_scores) * 100:<8.1f}')
    method_labels = {'full': 'FULL (Mutator + ESM)', 'b1_random_fill': 'B1: Mutator + random fill', 'b2_random_pos': 'B2: random pos + ESM', 'b3_pure_random': 'B3: pure random'}
    summary_rows = []
    for key in ['full', 'b1_random_fill', 'b2_random_pos', 'b3_pure_random']:
        seqs_out, sc = results[key]
        delta = sc.mean() - init_scores.mean()
        pct90 = (sc > 0.9).sum() / len(sc) * 100
        print(f'{method_labels[key]:<32} | {sc.mean():<12.4f} | {delta:<+12.4f} | {pct90:<8.1f}')
        summary_rows.append({'method': method_labels[key], 'key': key, 'mean_pcpp': float(sc.mean()), 'median_pcpp': float(np.median(sc)), 'delta_vs_init': float(delta), 'pct_above_0.9': float(pct90), 'pct_above_0.95': float((sc > 0.95).sum() / len(sc) * 100)})
    for key, (seqs_out, sc) in results.items():
        with open(out_dir / f'{key}_seqs.tsv', 'w') as f:
            f.write('orig\tnew\tscore\n')
            for o, n, s in zip(seeds, seqs_out, sc):
                f.write(f'{o}\t{n}\t{s:.4f}\n')
    import csv
    with open(out_dir / 'baseline_comparison.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f'\n✓ Saved comparison to {out_dir / 'baseline_comparison.csv'}')
    print(f'✓ Saved per-method sequences to {out_dir}/*_seqs.tsv')
    print('=' * 70)
if __name__ == '__main__':
    main()
