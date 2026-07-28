import os
import pandas as pd
from Levenshtein import distance as lev_distance
POOLS = ['CellPPD-99', 'SignalP-708', 'Random-200']
POOL_DIRS = {'CellPPD-99': './results/rlevolve_cellppd99', 'SignalP-708': './results/rlevolve_signalp708', 'Random-200': './results/rlevolve_random200'}
KNOWN_CPP_FILE = './data/CPPainter-Bench_positive.txt'
CLASSIFIER_THRESHOLD = 0.5
NOVELTY_THRESHOLD = 0.6

def load_known_cpps(path):
    with open(path, 'r') as f:
        seqs = [line.strip() for line in f if line.strip()]
    return seqs

def norm_lev_similarity(seq1, seq2):
    if not seq1 or not seq2:
        return 0.0
    max_len = max(len(seq1), len(seq2))
    return 1.0 - lev_distance(seq1, seq2) / max_len

def max_similarity_to_known(seq, known_cpps):
    return max((norm_lev_similarity(seq, kc) for kc in known_cpps))

def load_step19_candidates(pool_dir):
    path = os.path.join(pool_dir, 'generated_seqs', 'step19.tsv')
    df = pd.read_csv(path, sep='\t')
    if 'pens' in df.columns:
        df['probability'] = df['pens']
    return df[['sequence', 'probability']]

def main():
    print('=' * 70)
    print('Recompute Table 8: strict-novel AMONG classifier-verified')
    print('=' * 70)
    known_cpps = load_known_cpps(KNOWN_CPP_FILE)
    print(f'Known CPP reference set size: {len(known_cpps)}')
    print()
    results = {}
    grand_total = {'rl_final': 0, 'verified': 0, 'verified_and_novel': 0}
    for pool in POOLS:
        print(f'--- {pool} ---')
        df = load_step19_candidates(POOL_DIRS[pool])
        n_rl = len(df)
        df_verified = df[df['probability'] >= CLASSIFIER_THRESHOLD].copy()
        n_verified = len(df_verified)
        df_verified['max_similarity'] = df_verified['sequence'].apply(lambda s: max_similarity_to_known(s, known_cpps))
        df_novel = df_verified[df_verified['max_similarity'] < NOVELTY_THRESHOLD]
        n_novel = len(df_novel)
        results[pool] = {'rl_final': n_rl, 'verified': n_verified, 'verified_pct': 100 * n_verified / n_rl, 'verified_and_novel': n_novel, 'novel_pct_of_verified': 100 * n_novel / n_verified if n_verified else 0}
        grand_total['rl_final'] += n_rl
        grand_total['verified'] += n_verified
        grand_total['verified_and_novel'] += n_novel
        print(f'  RL final:                {n_rl}')
        print(f'  Classifier-verified:     {n_verified} ({100 * n_verified / n_rl:.1f}%)')
        print(f'  Novel AMONG verified:    {n_novel} ({100 * n_novel / n_verified:.1f}% of verified)')
        print()
        out_path = os.path.join(POOL_DIRS[pool], f'verified_novel_{pool}.tsv')
        df_novel.to_csv(out_path, sep='\t', index=False)
        print(f'  -> saved to: {out_path}')
        print()
    print('=' * 70)
    print('Summary')
    print('=' * 70)
    print(f'Total RL final:                  {grand_total['rl_final']}')
    print(f'Total Classifier-verified:       {grand_total['verified']}')
    print(f'Total Verified AND strict-novel: {grand_total['verified_and_novel']}')
    print(f'-> Abstract should report:       {grand_total['verified_and_novel']}')
    print()
    print('Done!')
if __name__ == '__main__':
    main()
