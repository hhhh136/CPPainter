import sys
import random
import numpy as np
import pandas as pd
from pathlib import Path
from cpp_ensemble_predictor import CPPEnsemblePredictor
CELLPPD_CSV = Path('./data/cellppd_99/CellPPD-99.csv')
BENCH_TEST_CSV = Path('./data/cppainter_bench/CPPainter-Bench-test.csv')
OUTPUT_DIR = Path('./data/evolve_inputs')
MIN_LEN = 8
MAX_LEN = 40
STANDARD_AA = 'ACDEFGHIKLMNPQRSTVWY'

def detect_seq_label_cols(df: pd.DataFrame) -> tuple[str, str]:
    seq_col = None
    label_col = None
    for c in df.columns:
        cl = c.lower()
        if seq_col is None and cl in ('sequence', 'seq', 'peptide'):
            seq_col = c
        if label_col is None and cl in ('label', 'class', 'target', 'y'):
            label_col = c
    if seq_col is None:
        for c in df.columns:
            if df[c].dtype == 'object':
                seq_col = c
                break
    return (seq_col, label_col)

def prepare_cellppd_99(output: Path) -> int:
    print(f'\n[1/3] Preparing cellppd_99.txt ...')
    if not CELLPPD_CSV.exists():
        print(f'  ❌ {CELLPPD_CSV} not found')
        return 0
    df = pd.read_csv(CELLPPD_CSV)
    seq_col, _ = detect_seq_label_cols(df)
    seqs = df[seq_col].dropna().astype(str).str.strip().str.upper().tolist()
    print(f'  Loaded {len(seqs)} raw sequences')
    valid_aa = set(STANDARD_AA)
    filtered = [s for s in seqs if MIN_LEN <= len(s) <= MAX_LEN and all((c in valid_aa for c in s))]
    seen = set()
    deduped = []
    for s in filtered:
        if s not in seen:
            seen.add(s)
            deduped.append(s)
    output.write_text('\n'.join(deduped) + '\n')
    print(f'  ✓ Wrote {len(deduped)} sequences to {output.name}')
    return len(deduped)

def prepare_high_pcpp_200(output: Path, n: int=200) -> int:
    print(f'\n[2/3] Preparing high_pcpp_200.txt (n={n}) ...')
    if not BENCH_TEST_CSV.exists():
        print(f'  ❌ {BENCH_TEST_CSV} not found')
        return 0
    df = pd.read_csv(BENCH_TEST_CSV)
    seq_col, label_col = detect_seq_label_cols(df)
    df_pos = df[df[label_col] == 1].copy()
    print(f'  Loaded {len(df_pos)} CPP positives from test set')
    valid_aa = set(STANDARD_AA)
    mask = df_pos[seq_col].astype(str).apply(lambda s: MIN_LEN <= len(s) <= MAX_LEN and all((c in valid_aa for c in s.upper())))
    df_pos = df_pos[mask].reset_index(drop=True)
    print(f'  After length/AA filter: {len(df_pos)}')
    print(f'  Loading 5-PLM ensemble to score CPPs ...')
    predictor = CPPEnsemblePredictor()
    predictor.load_models()
    seqs = df_pos[seq_col].astype(str).str.upper().tolist()
    scores = predictor.score(seqs, batch_size=64)
    df_pos['pcpp'] = scores
    df_pos = df_pos.sort_values('pcpp', ascending=False).head(n).reset_index(drop=True)
    top_seqs = df_pos[seq_col].astype(str).str.upper().tolist()
    output.write_text('\n'.join(top_seqs) + '\n')
    print(f'  P_CPP range: min={df_pos['pcpp'].min():.4f}, max={df_pos['pcpp'].max():.4f}, mean={df_pos['pcpp'].mean():.4f}')
    print(f'  ✓ Wrote {len(top_seqs)} sequences to {output.name}')
    return len(top_seqs)

def prepare_random_200(output: Path, n: int=200, seed: int=99) -> int:
    print(f'\n[3/3] Preparing random_200.txt (n={n}, seed={seed}) ...')
    random.seed(seed)
    np.random.seed(seed)
    seqs = []
    seen = set()
    while len(seqs) < n:
        length = random.randint(MIN_LEN, MAX_LEN)
        s = ''.join(random.choices(STANDARD_AA, k=length))
        if s not in seen:
            seen.add(s)
            seqs.append(s)
    output.write_text('\n'.join(seqs) + '\n')
    lens = [len(s) for s in seqs]
    print(f'  Length range: {min(lens)}-{max(lens)}, mean={np.mean(lens):.1f}')
    print(f'  ✓ Wrote {len(seqs)} random sequences to {output.name}')
    return len(seqs)

def main():
    print('=' * 70)
    print('Prepare RLevolve seeds (3 sets)')
    print('=' * 70)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    n1 = prepare_cellppd_99(OUTPUT_DIR / 'cellppd_99.txt')
    n3 = prepare_random_200(OUTPUT_DIR / 'random_200.txt')
    n2 = prepare_high_pcpp_200(OUTPUT_DIR / 'high_pcpp_200.txt')
    print('\n' + '=' * 70)
    print(f'Summary: {n1 + n2 + n3} total seeds prepared')
    print(f'  cellppd_99.txt:     {n1} known CPPs (analogous to AMPainter AMP200)')
    print(f'  high_pcpp_200.txt:  {n2} high-quality CPPs (P_CPP > our top scores)')
    print(f'  random_200.txt:     {n3} random seqs (analogous to AMPainter random200)')
    print(f'\nOutput dir: {OUTPUT_DIR}')
    print('=' * 70)
if __name__ == '__main__':
    main()
