import os
import pandas as pd
EVAL_DIR = './results/evaluation'
POOLS = {'CellPPD-99': 'cellppd99_per_seq.tsv', 'SignalP-708': 'signalp_per_seq.tsv', 'Random-200': 'random200_negprot_per_seq.tsv'}
print(f'{'Pool':<15} {'Total':>8} {'Verified':>10} {'V&Novel':>10} {'% of V':>8}')
print('-' * 55)
g = {'total': 0, 'verified': 0, 'v_and_novel': 0}
for pool, fname in POOLS.items():
    df = pd.read_csv(os.path.join(EVAL_DIR, fname), sep='\t')
    mask = (df['final_pcpp'] >= 0.5) & (df['novelty_category'] == 'Novel-strict') & (df['subseq_of_cpp'] == False) & (df['superseq_of_cpp'] == False)
    n_total = len(df)
    n_ver = (df['final_pcpp'] >= 0.5).sum()
    n_vn = mask.sum()
    print(f'{pool:<15} {n_total:>8} {n_ver:>10} {n_vn:>10} {100 * n_vn / n_ver:>7.1f}%')
    g['total'] += n_total
    g['verified'] += n_ver
    g['v_and_novel'] += n_vn
print('-' * 55)
print(f'{'TOTAL':<15} {g['total']:>8} {g['verified']:>10} {g['v_and_novel']:>10} {100 * g['v_and_novel'] / g['verified']:>7.1f}%')
print(f'\n>>> Report in Abstract: {g['v_and_novel']} classifier-verified, strictly novel CPP candidates.')
