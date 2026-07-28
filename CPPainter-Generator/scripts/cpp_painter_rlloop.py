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
from cpp_painter_func import scoring_function, get_predictor

def parse_args():
    p = argparse.ArgumentParser(description='CPPainter RL training loop (REINFORCE)')
    p.add_argument('--seq_path', type=str, default='./data/rl_seeds.txt', help='Path to RL training seeds (one sequence per line)')
    p.add_argument('--esm_path', type=str, default='./external/hf_models/esm2_t6_8M_UR50D', help='Path to ESM-2 MLM model (Module B residue proposer)')
    p.add_argument('--max_length', type=int, default=41, help="Maximum sequence length for Mutator's Embedding lookup")
    p.add_argument('--temperature', type=float, default=2.0, help='Softmax temperature for ESM-2 MLM residue sampling')
    p.add_argument('--n_steps', type=int, default=40, help='Number of outer epochs (AMPainter default = 40)')
    p.add_argument('--batch_size', type=int, default=128, help='Batch size for RL updates (AMPainter default = 128)')
    p.add_argument('--iterations', type=int, default=8, help='Number of mutation iterations per sequence')
    p.add_argument('--lr', type=float, default=0.001, help='Learning rate for Mutator (Adam)')
    p.add_argument('--seed', type=int, default=42, help='Random seed')
    p.add_argument('--ckpt_dir', type=str, default='./results/rlloop', help='Directory to save mutator ckpts + logs')
    p.add_argument('--log_every', type=int, default=1, help='Print log every N batches')
    p.add_argument('--save_every', type=int, default=5, help='Save current ckpt every N steps')
    p.add_argument('--save_generated', action='store_true', default=True, help='Save generated sequences at each step to .txt')
    p.add_argument('--smoke_test', action='store_true', help='Run with tiny hyperparams (3 steps × tiny batch) for quick test')
    return p.parse_args()

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_seeds(seq_path: Path) -> List[str]:
    seqs = [l.strip() for l in seq_path.read_text().splitlines() if l.strip()]
    return seqs

def batch_iter(seqs: List[str], batch_size: int, shuffle: bool=True):
    indices = list(range(len(seqs)))
    if shuffle:
        random.shuffle(indices)
    for i in range(0, len(indices), batch_size):
        yield [seqs[j] for j in indices[i:i + batch_size]]

def main():
    args = parse_args()
    if args.smoke_test:
        args.n_steps = 3
        args.batch_size = 16
        args.iterations = 4
        args.log_every = 1
        print('[smoke_test] n_steps=3 batch_size=16 iterations=4')
    set_seed(args.seed)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_csv = ckpt_dir / 'train_log.csv'
    config_json = ckpt_dir / 'config.json'
    seqs_dir = ckpt_dir / 'generated_seqs'
    seqs_dir.mkdir(exist_ok=True)
    with open(config_json, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print('=' * 70)
    print('CPPainter-Generator RLloop — REINFORCE training')
    print('=' * 70)
    for k, v in vars(args).items():
        print(f'  {k:<16} = {v}')
    print('-' * 70)
    seq_path = Path(args.seq_path)
    if not seq_path.exists():
        raise FileNotFoundError(f'RL seeds file not found: {seq_path}. Run prepare_rl_seeds.py first.')
    seeds = load_seeds(seq_path)
    print(f'Loaded {len(seeds)} RL training seeds from {seq_path.name}')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    print(f'Loading ESM-2 MLM from {args.esm_path} ...')
    tokenizer = EsmTokenizer.from_pretrained(args.esm_path)
    mlm = EsmForMaskedLM.from_pretrained(args.esm_path).to(device).eval()
    n_params = sum((p.numel() for p in mlm.parameters())) / 1000000.0
    print(f'  ESM-2 MLM loaded: {n_params:.1f}M params')
    agent = Agent(esm_model=mlm, esm_tokenizer=tokenizer, max_length=args.max_length, device=device, temperature=args.temperature)
    mutator_params = sum((p.numel() for p in agent.mutator.parameters()))
    print(f'  Mutator: {mutator_params} params (trainable)')
    optimizer = Adam(agent.mutator.parameters(), lr=args.lr)
    print(f'\nWarming up Module C: 5-PLM CPP ensemble (reward) ...')
    _ = get_predictor(device=device)
    print(f'  Module C ready.')
    log_fields = ['step', 'batch', 'loss', 'mean_score', 'best_score', 'mean_logprob', 'wall_sec']
    log_file = open(log_csv, 'w', newline='')
    log_writer = csv.DictWriter(log_file, fieldnames=log_fields)
    log_writer.writeheader()
    print('\n' + '=' * 70)
    print('Starting RL training')
    print('=' * 70)
    best_step_avg_score = 0.0
    t0 = time.time()
    for step in range(args.n_steps):
        step_t0 = time.time()
        step_losses = []
        step_scores = []
        step_logprobs = []
        all_generated = []
        agent.mutator.train()
        for batch_idx, batch in enumerate(batch_iter(seeds, args.batch_size, shuffle=True)):
            if len(batch) < 4:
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
            if batch_idx % args.log_every == 0:
                print(f'  step {step:2d}/{args.n_steps} batch {batch_idx:3d} | loss={loss.item():+.4f}  mean_score={mean_score:.4f}  logprob={mean_logprob:+.2f}  walltime={wall_sec:.0f}s')
            log_writer.writerow({'step': step, 'batch': batch_idx, 'loss': f'{loss.item():.6f}', 'mean_score': f'{mean_score:.6f}', 'best_score': f'{best_step_avg_score:.6f}', 'mean_logprob': f'{mean_logprob:.6f}', 'wall_sec': f'{wall_sec:.1f}'})
            log_file.flush()
        avg_loss = float(np.mean(step_losses)) if step_losses else 0.0
        avg_score = float(np.mean(step_scores)) if step_scores else 0.0
        step_dt = time.time() - step_t0
        print(f'\n[step {step} DONE in {step_dt:.0f}s] avg_loss={avg_loss:+.4f}  avg_score={avg_score:.4f}  (best so far: {max(best_step_avg_score, avg_score):.4f})\n')
        if avg_score > best_step_avg_score:
            best_step_avg_score = avg_score
            best_ckpt = ckpt_dir / 'best_mutator.pt'
            torch.save({'step': step, 'avg_score': avg_score, 'mutator_state_dict': agent.mutator.state_dict()}, best_ckpt)
            print(f'  ★ New best avg_score={avg_score:.4f} — saved {best_ckpt.name}')
        if (step + 1) % args.save_every == 0 or step == args.n_steps - 1:
            ckpt = ckpt_dir / f'mutator_step{step:03d}.pt'
            torch.save({'step': step, 'avg_score': avg_score, 'mutator_state_dict': agent.mutator.state_dict()}, ckpt)
        if args.save_generated:
            step_txt = seqs_dir / f'step{step:03d}.tsv'
            with open(step_txt, 'w') as fout:
                fout.write('orig\tnew\tscore\n')
                for orig, new, sc in all_generated:
                    fout.write(f'{orig}\t{new}\t{sc:.4f}\n')
    log_file.close()
    total_dt = time.time() - t0
    print('=' * 70)
    print(f'RLloop training complete')
    print(f'  Total wall time:    {total_dt / 60:.1f} min ({total_dt:.0f}s)')
    print(f'  Best avg_score:     {best_step_avg_score:.4f}')
    print(f'  Best mutator ckpt:  {ckpt_dir / 'best_mutator.pt'}')
    print(f'  Train log:          {log_csv}')
    print(f'  Generated seqs:     {seqs_dir}')
    print('=' * 70)
if __name__ == '__main__':
    main()
