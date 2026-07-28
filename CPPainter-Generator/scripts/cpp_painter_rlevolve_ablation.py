import argparse
import csv
import os
import time
import json
import random
from pathlib import Path
from typing import List
import numpy as np
import torch
from torch.optim import Adam
from transformers import EsmTokenizer, EsmForMaskedLM
from cpp_painter_network import Agent
from cpp_painter_network_ablation import AgentAblation
from cpp_painter_func import scoring_function, get_predictor

def parse_args():
    p = argparse.ArgumentParser(description='CPPainter RLevolve ABLATION')
    p.add_argument('--seq_path', type=str, required=True, help='Path to input seeds for evolution (one sequence per line)')
    p.add_argument('--pretrained', type=str, default='./results/rlloop_random_seeds/best_mutator.pt', help='Path to pre-trained Mutator checkpoint (from RLloop)')
    p.add_argument('--esm_path', type=str, default='./external/hf_models/esm2_t6_8M_UR50D')
    p.add_argument('--max_length', type=int, default=41)
    p.add_argument('--temperature', type=float, default=2.0)
    p.add_argument('--n_steps', type=int, default=10, help='Number of evolve epochs (AMPainter: 10 for AMP/Signal, 20 for random)')
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--iterations', type=int, default=8)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--ablation_mode', type=str, default='full', choices=['full', 'no_mutator', 'no_esm'], help='Ablation mode: full=baseline, no_mutator=random pos, no_esm=random AA')
    p.add_argument('--output_dir', type=str, required=True, help='Directory to save evolve outputs')
    p.add_argument('--log_every', type=int, default=1)
    p.add_argument('--save_every', type=int, default=2)
    return p.parse_args()

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_seeds(seq_path: Path) -> List[str]:
    return [l.strip() for l in seq_path.read_text().splitlines() if l.strip()]

def batch_iter(seqs: List[str], batch_size: int, shuffle: bool=True):
    indices = list(range(len(seqs)))
    if shuffle:
        random.shuffle(indices)
    for i in range(0, len(indices), batch_size):
        yield [seqs[j] for j in indices[i:i + batch_size]]

def main():
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seqs_dir = output_dir / 'generated_seqs'
    seqs_dir.mkdir(exist_ok=True)
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(vars(args), f, indent=2)
    print('=' * 70)
    print('CPPainter-Generator RLevolve — Sequence Evolution')
    print('=' * 70)
    for k, v in vars(args).items():
        print(f'  {k:<16} = {v}')
    print('-' * 70)
    seq_path = Path(args.seq_path)
    if not seq_path.exists():
        raise FileNotFoundError(f'Seeds file not found: {seq_path}')
    seeds = load_seeds(seq_path)
    print(f'Loaded {len(seeds)} evolve input seeds from {seq_path.name}')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    print(f'Loading ESM-2 MLM from {args.esm_path} ...')
    tokenizer = EsmTokenizer.from_pretrained(args.esm_path)
    mlm = EsmForMaskedLM.from_pretrained(args.esm_path).to(device).eval()
    agent = Agent(mlm, tokenizer, max_length=args.max_length, device=device, temperature=args.temperature)
    if args.ablation_mode != 'full':
        from cpp_painter_network_ablation import AgentAblation
        agent.__class__ = AgentAblation
        agent.ablation_mode = args.ablation_mode
        print(f'[ablation] Switched to AgentAblation, mode = {args.ablation_mode}')
    else:
        agent.ablation_mode = 'full'
    pretrained = Path(args.pretrained)
    if not pretrained.exists():
        raise FileNotFoundError(f'Pre-trained Mutator not found: {pretrained}')
    print(f'Loading pre-trained Mutator from {pretrained.name} ...')
    ckpt = torch.load(pretrained, map_location=device)
    state_dict = ckpt.get('mutator_state_dict', ckpt)
    agent.mutator.load_state_dict(state_dict)
    print(f'  ✓ Loaded (from RLloop step {ckpt.get('step', '?')}, avg_score {ckpt.get('avg_score', '?'):.4f})')
    optimizer = Adam(agent.mutator.parameters(), lr=args.lr)
    print(f'\nWarming up Module C: 5-PLM CPP ensemble ...')
    predictor = get_predictor(device=device)
    print(f'  Module C ready.')
    print(f'\nScoring {len(seeds)} initial seeds (P_CPP baseline) ...')
    initial_scores = scoring_function(seeds)
    print(f'  Initial P_CPP: mean={initial_scores.mean():.4f}, median={np.median(initial_scores):.4f}, min={initial_scores.min():.4f}, max={initial_scores.max():.4f}')
    with open(output_dir / 'initial_seeds.tsv', 'w') as fout:
        fout.write('seq\tscore\n')
        for s, sc in zip(seeds, initial_scores):
            fout.write(f'{s}\t{sc:.4f}\n')
    log_fields = ['step', 'batch', 'loss', 'mean_score', 'mean_logprob', 'wall_sec']
    log_file = open(output_dir / 'evolve_log.csv', 'w', newline='')
    log_writer = csv.DictWriter(log_file, fieldnames=log_fields)
    log_writer.writeheader()
    print('\n' + '=' * 70)
    print('Starting RLevolve')
    print('=' * 70)
    print(f'  Initial avg P_CPP: {initial_scores.mean():.4f}\n')
    best_avg_score = initial_scores.mean()
    t0 = time.time()
    for step in range(args.n_steps):
        step_t0 = time.time()
        step_losses = []
        step_scores = []
        step_logprobs = []
        all_generated = []
        agent.mutator.train()
        for batch_idx, batch in enumerate(batch_iter(seeds, args.batch_size, shuffle=True)):
            if len(batch) < 2:
                continue
            new_seqs, log_probs = agent.sample(batch, iterations=args.iterations)
            score_np = scoring_function(new_seqs)
            score_t = torch.from_numpy(score_np).to(device).float()
            loss = -(log_probs * score_t).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            mean_score = float(score_np.mean())
            mean_logprob = float(log_probs.detach().mean().item())
            step_losses.append(float(loss.item()))
            step_scores.append(mean_score)
            step_logprobs.append(mean_logprob)
            all_generated.extend(zip(batch, new_seqs, score_np.tolist()))
            wall_sec = time.time() - t0
            print(f'  step {step:2d}/{args.n_steps} batch {batch_idx:3d} | loss={loss.item():+.4f}  mean_score={mean_score:.4f}  logprob={mean_logprob:+.2f}  walltime={wall_sec:.0f}s')
            log_writer.writerow({'step': step, 'batch': batch_idx, 'loss': f'{loss.item():.6f}', 'mean_score': f'{mean_score:.6f}', 'mean_logprob': f'{mean_logprob:.6f}', 'wall_sec': f'{wall_sec:.1f}'})
            log_file.flush()
        avg_score = float(np.mean(step_scores)) if step_scores else 0.0
        step_dt = time.time() - step_t0
        delta_from_init = avg_score - float(initial_scores.mean())
        print(f'\n[step {step} DONE in {step_dt:.0f}s] avg_score={avg_score:.4f}  (Δ from init: {delta_from_init:+.4f})\n')
        if avg_score > best_avg_score:
            best_avg_score = avg_score
            torch.save({'step': step, 'avg_score': avg_score, 'mutator_state_dict': agent.mutator.state_dict()}, output_dir / 'best_mutator.pt')
        if (step + 1) % args.save_every == 0 or step == args.n_steps - 1:
            torch.save({'step': step, 'avg_score': avg_score, 'mutator_state_dict': agent.mutator.state_dict()}, output_dir / f'mutator_step{step:03d}.pt')
        with open(seqs_dir / f'step{step:03d}.tsv', 'w') as fout:
            fout.write('orig\tnew\tscore\n')
            for orig, new, sc in all_generated:
                fout.write(f'{orig}\t{new}\t{sc:.4f}\n')
    log_file.close()
    total_dt = time.time() - t0
    final_delta = best_avg_score - float(initial_scores.mean())
    print('=' * 70)
    print(f'RLevolve complete')
    print(f'  Total wall time:   {total_dt / 60:.1f} min ({total_dt:.0f}s)')
    print(f'  Initial avg score: {initial_scores.mean():.4f}')
    print(f'  Best avg score:    {best_avg_score:.4f} (Δ = {final_delta:+.4f})')
    print(f'  Output dir:        {output_dir}')
    print('=' * 70)
if __name__ == '__main__':
    main()
