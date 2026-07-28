import sys
import numpy as np
import pandas as pd
from pathlib import Path
from cpp_ensemble_predictor import CPPEnsemblePredictor
BENCH_TEST_CSV = Path('./data/cppainter_bench/CPPainter-Bench-test.csv')
OUTPUT = Path('./data/evolve_inputs/mid_pcpp_seeds.txt')
MIN_LEN = 8
MAX_LEN = 40
PCPP_MIN = 0.4
PCPP_MAX = 0.8
STANDARD_AA = set('ACDEFGHIKLMNPQRSTVWY')

def main():
    print('=' * 70)
    print('Prepare medium-difficulty CPP seeds for optimization experiment')
    print('=' * 70)
    print(f'  Target P_CPP range: [{PCPP_MIN}, {PCPP_MAX}]')
    print(f'  Length filter:      [{MIN_LEN}, {MAX_LEN}]')
    if not BENCH_TEST_CSV.exists():
        print(f'❌ {BENCH_TEST_CSV} not found')
        sys.exit(1)
    df = pd.read_csv(BENCH_TEST_CSV)
    seq_col = 'Sequence' if 'Sequence' in df.columns else df.columns[0]
    label_col = 'Label' if 'Label' in df.columns else df.columns[-1]
    df_pos = df[df[label_col] == 1].copy()
    print(f'\nLoaded {len(df_pos)} CPP positives from test set')
    mask = df_pos[seq_col].astype(str).apply(lambda s: MIN_LEN <= len(s) <= MAX_LEN and all((c in STANDARD_AA for c in s.upper())))
    df_pos = df_pos[mask].reset_index(drop=True)
    print(f'After length/AA filter: {len(df_pos)}')
    print('\nLoading 5-PLM ensemble to score CPPs ...')
    predictor = CPPEnsemblePredictor()
    predictor.load_models()
    seqs = df_pos[seq_col].astype(str).str.upper().tolist()
    scores = predictor.score(seqs, batch_size=64)
    df_pos['pcpp'] = scores
    mid_df = df_pos[(df_pos['pcpp'] >= PCPP_MIN) & (df_pos['pcpp'] <= PCPP_MAX)].copy()
    mid_df = mid_df.sort_values('pcpp', ascending=False).reset_index(drop=True)
    print(f'\nAfter P_CPP ∈ [{PCPP_MIN}, {PCPP_MAX}] filter: {len(mid_df)} CPPs')
    if len(mid_df) == 0:
        print(f'⚠ No CPPs found in target range. Showing P_CPP distribution:')
        print(df_pos['pcpp'].describe())
        print('\nFalling back to bottom-N strategy...')
        mid_df = df_pos.sort_values('pcpp', ascending=True).head(50)
        print(f'  Selected {len(mid_df)} CPPs with lowest P_CPP')
    print(f'\nSelected seeds P_CPP:')
    print(f'  count = {len(mid_df)}')
    print(f'  mean  = {mid_df['pcpp'].mean():.4f}')
    print(f'  median= {mid_df['pcpp'].median():.4f}')
    print(f'  min   = {mid_df['pcpp'].min():.4f}')
    print(f'  max   = {mid_df['pcpp'].max():.4f}')
    lens = mid_df[seq_col].astype(str).apply(len)
    print(f'\nLength distribution:')
    print(f'  mean = {lens.mean():.1f}, median = {lens.median():.0f}, range = [{lens.min()}, {lens.max()}]')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    selected_seqs = mid_df[seq_col].astype(str).str.upper().tolist()
    OUTPUT.write_text('\n'.join(selected_seqs) + '\n')
    print(f'\n✓ Wrote {len(selected_seqs)} mid-P_CPP seeds to {OUTPUT.name}')
    print('=' * 70)
if __name__ == '__main__':
    main()
