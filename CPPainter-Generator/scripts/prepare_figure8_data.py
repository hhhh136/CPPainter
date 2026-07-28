import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
ROOT = Path('./CPPainter-Generator')
GENPOOL = ROOT / 'data/rl_seeds_full.txt'
OUT = ROOT / 'results/evaluation/figure8_physchem_data.csv'
KD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}
EISENBERG = {'A': 0.62, 'R': -2.53, 'N': -0.78, 'D': -0.9, 'C': 0.29, 'Q': -0.85, 'E': -0.74, 'G': 0.48, 'H': -0.4, 'I': 1.38, 'L': 1.06, 'K': -1.5, 'M': 0.64, 'F': 1.19, 'P': 0.12, 'S': -0.18, 'T': -0.05, 'W': 0.81, 'Y': 0.26, 'V': 1.08}
MW_AA = {'A': 89.09, 'R': 174.2, 'N': 132.12, 'D': 133.1, 'C': 121.16, 'Q': 146.15, 'E': 147.13, 'G': 75.07, 'H': 155.16, 'I': 131.17, 'L': 131.17, 'K': 146.19, 'M': 149.21, 'F': 165.19, 'P': 115.13, 'S': 105.09, 'T': 119.12, 'W': 204.23, 'Y': 181.19, 'V': 117.15}
WATER = 18.02

def net_charge_pH74(seq):
    c = Counter(seq)
    return c.get('K', 0) + c.get('R', 0) - c.get('D', 0) - c.get('E', 0) + 0.1 * c.get('H', 0)

def gravy(seq):
    return np.mean([KD.get(a, 0) for a in seq])

def eisenberg(seq):
    return np.mean([EISENBERG.get(a, 0) for a in seq])

def mol_weight(seq):
    if not seq:
        return 0
    return sum((MW_AA.get(a, 0) for a in seq)) - (len(seq) - 1) * WATER

def kr_frac(seq):
    if not seq:
        return 0
    return (seq.count('K') + seq.count('R')) / len(seq)

def compute_all(seq):
    return {'net_charge': net_charge_pH74(seq), 'gravy': gravy(seq), 'eisenberg': eisenberg(seq), 'mol_weight': mol_weight(seq), 'kr_frac': kr_frac(seq) * 100, 'length': len(seq)}
print('Computing physchem for 3 pools (Before + After)...')
all_rows = []
pool_files = {'CellPPD-99': 'rlevolve_cellppd99/initial_seeds.tsv', 'SignalP-708': 'rlevolve_signalp/initial_seeds.tsv', 'Random-NegProt-200': 'rlevolve_random200_negprot/initial_seeds.tsv'}
evolved_files = {'CellPPD-99': 'rlevolve_cellppd99/generated_seqs/step019.tsv', 'SignalP-708': 'rlevolve_signalp/generated_seqs/step019.tsv', 'Random-NegProt-200': 'rlevolve_random200_negprot/generated_seqs/step019.tsv'}
for pool, init_file in pool_files.items():
    df_init = pd.read_csv(ROOT / 'results' / init_file, sep='\t')
    seq_col = 'seq' if 'seq' in df_init.columns else df_init.columns[0]
    for s in df_init[seq_col]:
        if not isinstance(s, str) or len(s) == 0:
            continue
        all_rows.append({'pool': pool, 'phase': 'Before', **compute_all(s)})
    df_evo = pd.read_csv(ROOT / 'results' / evolved_files[pool], sep='\t')
    new_col = 'new' if 'new' in df_evo.columns else df_evo.columns[1]
    for s in df_evo[new_col]:
        if not isinstance(s, str) or len(s) == 0:
            continue
        all_rows.append({'pool': pool, 'phase': 'After', **compute_all(s)})
print('Computing physchem for GenPool 2,741 (True CPPs reference)...')
with open(GENPOOL) as f:
    genpool = [l.strip() for l in f if l.strip()]
for s in genpool:
    all_rows.append({'pool': 'GenPool-True', 'phase': 'True', **compute_all(s)})
df = pd.DataFrame(all_rows)
df.to_csv(OUT, index=False)
print(f'\n✓ Saved: {OUT}')
print(f'  Total rows: {len(df)}')
print()
print('=== Phase × Pool count ===')
print(df.groupby(['phase', 'pool']).size())
print()
print('=== Median per (pool, phase) ===')
agg = df.groupby(['pool', 'phase'])[['net_charge', 'gravy', 'eisenberg', 'mol_weight', 'kr_frac']].median()
print(agg.round(3).to_string())
