import argparse
import random
import numpy as np
from pathlib import Path
STANDARD_AA = 'ACDEFGHIKLMNPQRSTVWY'

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--n_seqs', type=int, default=2741, help='Number of sequences to generate (default 2741 to match GenPool)')
    p.add_argument('--min_len', type=int, default=8, help='Min sequence length')
    p.add_argument('--max_len', type=int, default=40, help='Max sequence length')
    p.add_argument('--length_mode', type=str, default='match_cpp_pool', choices=['uniform', 'match_cpp_pool'], help="'uniform': uniform [min, max]; 'match_cpp_pool': sample lengths from CPP pool empirical distribution")
    p.add_argument('--cpp_pool_path', type=str, default='./data/rl_seeds.txt', help='Path to CPP seeds file (used for length distribution matching)')
    p.add_argument('--output', type=str, default='./data/random_seeds.txt')
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()

def get_length_distribution(cpp_pool_path: Path) -> list:
    lines = [l.strip() for l in cpp_pool_path.read_text().splitlines() if l.strip()]
    return [len(l) for l in lines]

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    print('=' * 70)
    print('Generate random RL training seeds')
    print('=' * 70)
    print(f'  n_seqs:      {args.n_seqs}')
    print(f'  length:      {args.min_len} - {args.max_len}')
    print(f'  length_mode: {args.length_mode}')
    print(f'  seed:        {args.seed}')
    print(f'  output:      {args.output}')
    if args.length_mode == 'match_cpp_pool':
        cpp_pool_path = Path(args.cpp_pool_path)
        if not cpp_pool_path.exists():
            print(f'\n⚠ {cpp_pool_path} not found, falling back to uniform distribution')
            args.length_mode = 'uniform'
        else:
            cpp_lengths = get_length_distribution(cpp_pool_path)
            print(f'\nReference CPP pool: {len(cpp_lengths)} seqs, length range [{min(cpp_lengths)}, {max(cpp_lengths)}], mean={np.mean(cpp_lengths):.1f}, median={np.median(cpp_lengths):.0f}')
    print(f'\nGenerating {args.n_seqs} random sequences ...')
    seqs = []
    seen = set()
    max_attempts = args.n_seqs * 10
    attempts = 0
    while len(seqs) < args.n_seqs and attempts < max_attempts:
        attempts += 1
        if args.length_mode == 'match_cpp_pool':
            length = random.choice(cpp_lengths)
        else:
            length = random.randint(args.min_len, args.max_len)
        seq = ''.join(random.choices(STANDARD_AA, k=length))
        if seq not in seen:
            seen.add(seq)
            seqs.append(seq)
    print(f'  Generated {len(seqs)} unique sequences after {attempts} attempts')
    lens = [len(s) for s in seqs]
    print(f'\nLength distribution:')
    print(f'  min={min(lens)}, max={max(lens)}, mean={np.mean(lens):.1f}, median={np.median(lens):.0f}')
    from collections import Counter
    all_chars = ''.join(seqs)
    aa_count = Counter(all_chars)
    total = sum(aa_count.values())
    print(f'\nAmino acid composition (each ~5% for true uniform):')
    for aa in STANDARD_AA:
        pct = 100 * aa_count.get(aa, 0) / total
        print(f'  {aa}: {pct:.2f}%')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(seqs) + '\n')
    print(f'\n✓ Wrote {len(seqs)} random seeds to {output}')
    print('=' * 70)
if __name__ == '__main__':
    main()
