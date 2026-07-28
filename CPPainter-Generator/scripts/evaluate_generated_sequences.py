import sys
import csv
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from typing import List, Tuple, Dict
import Levenshtein
from cpp_ensemble_predictor import CPPEnsemblePredictor
ROOT = Path('./CPPainter-Generator')
RESULTS = ROOT / 'results'
OUT_DIR = RESULTS / 'evaluation'
REFERENCE_CPP_FILE = ROOT / 'data' / 'rl_seeds_full.txt'
DEFAULT_EXPERIMENTS = [('cellppd99', RESULTS / 'rlevolve_cellppd99', 'generated_seqs/step019.tsv'), ('signalp', RESULTS / 'rlevolve_signalp', 'generated_seqs/step019.tsv'), ('random200_negprot', RESULTS / 'rlevolve_random200_negprot', 'generated_seqs/step019.tsv')]
GRAVY = {'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'K': -3.9, 'L': 3.8, 'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5, 'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3}

def net_charge_pH7(seq: str) -> float:
    c = 0.0
    for aa in seq:
        if aa in 'RK':
            c += 1.0
        elif aa in 'DE':
            c -= 1.0
        elif aa == 'H':
            c += 0.5
    return c

def gravy(seq: str) -> float:
    if not seq:
        return 0.0
    return sum((GRAVY.get(aa, 0) for aa in seq)) / len(seq)

def load_tsv_seqs(tsv_path: Path) -> Tuple[List[str], List[str], List[float]]:
    origs, news, scores = ([], [], [])
    with open(tsv_path) as f:
        next(f)
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            origs.append(parts[0])
            news.append(parts[1])
            scores.append(float(parts[2]))
    return (origs, news, scores)

def load_initial_seeds_tsv(initial_tsv: Path) -> Dict[str, float]:
    out = {}
    with open(initial_tsv) as f:
        next(f)
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            out[parts[0]] = float(parts[1])
    return out

def load_reference_cpps(path: Path) -> List[str]:
    return [l.strip().upper() for l in path.read_text().splitlines() if l.strip()]

def compute_edit_distance_stats(origs: List[str], news: List[str]) -> Dict:
    dists = [Levenshtein.distance(o, n) for o, n in zip(origs, news)]
    rates = [d / max(len(o), 1) for d, o in zip(dists, origs)]
    return {'edit_dist_mean': float(np.mean(dists)), 'edit_dist_median': float(np.median(dists)), 'edit_dist_min': int(np.min(dists)), 'edit_dist_max': int(np.max(dists)), 'mut_rate_mean': float(np.mean(rates)), '_per_seq_dists': dists, '_per_seq_rates': rates}

def compute_diversity_stats(seqs: List[str]) -> Dict:
    n = len(seqs)
    n_unique = len(set(seqs))
    if n > 500:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, 500, replace=False)
        seqs_sample = [seqs[i] for i in idx]
    else:
        seqs_sample = seqs
    pairwise_dists = []
    for i in range(len(seqs_sample)):
        for j in range(i + 1, len(seqs_sample)):
            pairwise_dists.append(Levenshtein.distance(seqs_sample[i], seqs_sample[j]))
    return {'n_total': n, 'n_unique': n_unique, 'uniq_frac': n_unique / max(n, 1), 'pairwise_dist_mean': float(np.mean(pairwise_dists)) if pairwise_dists else 0.0, 'pairwise_dist_median': float(np.median(pairwise_dists)) if pairwise_dists else 0.0}

def compute_novelty(news: List[str], reference: List[str]) -> Tuple[Dict, List[Dict]]:
    ref_by_len = {}
    for r in reference:
        ref_by_len.setdefault(len(r), []).append(r)
    ref_set = set(reference)
    per_seq = []
    cat_count = Counter()
    for new in news:
        if new in ref_set:
            per_seq.append({'new': new, 'best_ref': new, 'identity': 1.0, 'category': 'Reproduced'})
            cat_count['Reproduced'] += 1
            continue
        n_len = len(new)
        best_dist = float('inf')
        best_ref = ''
        for delta in range(-3, 4):
            for r in ref_by_len.get(n_len + delta, []):
                d = Levenshtein.distance(new, r)
                if d < best_dist:
                    best_dist = d
                    best_ref = r
                    if d == 0:
                        break
            if best_dist == 0:
                break
        if best_ref:
            identity = 1.0 - best_dist / max(len(new), len(best_ref))
        else:
            identity = 0.0
            best_ref = '(no ref of similar length)'
        if identity >= 0.9:
            cat = 'Variant'
        elif identity >= 0.6:
            cat = 'Novel-loose'
        else:
            cat = 'Novel-strict'
        subseq = any((new in r for r in reference if len(r) > len(new)))
        superseq = any((r in new for r in reference if len(r) < len(new)))
        per_seq.append({'new': new, 'best_ref': best_ref, 'identity': identity, 'category': cat, 'subseq_of_cpp': subseq, 'superseq_of_cpp': superseq})
        cat_count[cat] += 1
    n = len(news)
    summary = {'n_total': n, 'n_reproduced': cat_count.get('Reproduced', 0), 'n_variant': cat_count.get('Variant', 0), 'n_novel_loose': cat_count.get('Novel-loose', 0), 'n_novel_strict': cat_count.get('Novel-strict', 0), 'frac_novel_loose': (cat_count.get('Novel-loose', 0) + cat_count.get('Novel-strict', 0)) / max(n, 1), 'frac_novel_strict': cat_count.get('Novel-strict', 0) / max(n, 1)}
    return (summary, per_seq)

def compute_biochem_stats(seqs: List[str]) -> Dict:
    charges = [net_charge_pH7(s) for s in seqs]
    gravies = [gravy(s) for s in seqs]
    kr_fracs = [(s.count('K') + s.count('R')) / max(len(s), 1) for s in seqs]
    w_fracs = [s.count('W') / max(len(s), 1) for s in seqs]
    return {'net_charge_mean': float(np.mean(charges)), 'gravy_mean': float(np.mean(gravies)), 'KR_frac_mean': float(np.mean(kr_fracs)), 'W_frac_mean': float(np.mean(w_fracs)), '_per_seq_charges': charges, '_per_seq_gravies': gravies, '_per_seq_krs': kr_fracs}

def compute_activity_bands(scores: List[float]) -> Dict:
    s = np.array(scores)
    n = len(s)
    return {'pcpp_mean': float(s.mean()), 'pcpp_median': float(np.median(s)), 'pcpp_min': float(s.min()), 'pcpp_max': float(s.max()), 'frac_above_05': float((s > 0.5).sum() / n), 'frac_above_09': float((s > 0.9).sum() / n), 'frac_above_095': float((s > 0.95).sum() / n)}

def evaluate_one_experiment(name: str, exp_dir: Path, final_tsv_relative: str, reference_cpps: List[str], predictor: CPPEnsemblePredictor) -> Tuple[Dict, List[Dict]]:
    print(f'\n─── Evaluating {name} ───')
    final_tsv = exp_dir / final_tsv_relative
    if not final_tsv.exists():
        print(f'  ⚠ Skipping: {final_tsv} not found')
        return (None, None)
    origs, news, recorded_scores = load_tsv_seqs(final_tsv)
    print(f'  Loaded {len(news)} generated seqs from {final_tsv.name}')
    scores = recorded_scores
    initial_tsv = exp_dir / 'initial_seeds.tsv'
    init_map = load_initial_seeds_tsv(initial_tsv) if initial_tsv.exists() else {}
    initial_scores = [init_map.get(o, np.nan) for o in origs]
    init_score_arr = np.array([s for s in initial_scores if not np.isnan(s)])
    activity = compute_activity_bands(scores)
    init_activity = compute_activity_bands(init_score_arr.tolist()) if len(init_score_arr) > 0 else {}
    edit = compute_edit_distance_stats(origs, news)
    div = compute_diversity_stats(news)
    nov_summary, nov_per_seq = compute_novelty(news, reference_cpps)
    bio = compute_biochem_stats(news)
    init_bio = compute_biochem_stats(origs)
    print(f'  ┌─ ACTIVITY')
    print(f'  │  initial mean P_CPP:  {init_activity.get('pcpp_mean', 0):.4f}')
    print(f'  │  final mean P_CPP:    {activity['pcpp_mean']:.4f}  (Δ {activity['pcpp_mean'] - init_activity.get('pcpp_mean', 0):+.4f})')
    print(f'  │  % above 0.9:         {activity['frac_above_09'] * 100:.1f}%')
    print(f'  │  % above 0.95:        {activity['frac_above_095'] * 100:.1f}%')
    print(f'  ├─ EDIT DISTANCE')
    print(f'  │  mean Levenshtein:   {edit['edit_dist_mean']:.2f}')
    print(f'  │  mean mutation rate: {edit['mut_rate_mean'] * 100:.1f}%')
    print(f'  ├─ DIVERSITY')
    print(f'  │  unique seqs:        {div['n_unique']}/{div['n_total']} ({div['uniq_frac'] * 100:.1f}%)')
    print(f'  │  pairwise dist mean: {div['pairwise_dist_mean']:.2f}')
    print(f'  ├─ NOVELTY (vs CPPainter-GenPool n={len(reference_cpps)})')
    print(f'  │  Reproduced:        {nov_summary['n_reproduced']} ({100 * nov_summary['n_reproduced'] / max(nov_summary['n_total'], 1):.1f}%)')
    print(f'  │  Variant (id≥90%):  {nov_summary['n_variant']} ({100 * nov_summary['n_variant'] / max(nov_summary['n_total'], 1):.1f}%)')
    print(f'  │  Novel-loose (60-90%): {nov_summary['n_novel_loose']} ({100 * nov_summary['n_novel_loose'] / max(nov_summary['n_total'], 1):.1f}%)')
    print(f'  │  Novel-strict (<60%):  {nov_summary['n_novel_strict']} ({100 * nov_summary['n_novel_strict'] / max(nov_summary['n_total'], 1):.1f}%) ★')
    print(f'  └─ BIOCHEM')
    print(f'     net charge: {init_bio['net_charge_mean']:.1f} → {bio['net_charge_mean']:.1f}')
    print(f'     GRAVY:      {init_bio['gravy_mean']:.2f} → {bio['gravy_mean']:.2f}')
    print(f'     K+R %:      {init_bio['KR_frac_mean'] * 100:.1f}% → {bio['KR_frac_mean'] * 100:.1f}%')
    summary = {'experiment': name, **{f'activity_{k}': v for k, v in activity.items()}, 'initial_pcpp_mean': init_activity.get('pcpp_mean', np.nan), 'delta_pcpp_mean': activity['pcpp_mean'] - init_activity.get('pcpp_mean', 0), **{f'edit_{k}': v for k, v in edit.items() if not k.startswith('_')}, **{f'div_{k}': v for k, v in div.items()}, **{f'nov_{k}': v for k, v in nov_summary.items()}, **{f'bio_{k}': v for k, v in bio.items() if not k.startswith('_')}, 'bio_init_charge': init_bio['net_charge_mean'], 'bio_init_gravy': init_bio['gravy_mean'], 'bio_init_kr': init_bio['KR_frac_mean']}
    per_seq = []
    for i, (o, n, sc) in enumerate(zip(origs, news, scores)):
        rec = {'orig': o, 'new': n, 'init_pcpp': init_map.get(o, np.nan), 'final_pcpp': sc, 'edit_dist': edit['_per_seq_dists'][i], 'mut_rate': edit['_per_seq_rates'][i], 'net_charge': bio['_per_seq_charges'][i], 'gravy': bio['_per_seq_gravies'][i], 'kr_frac': bio['_per_seq_krs'][i], 'novelty_category': nov_per_seq[i]['category'], 'best_ref': nov_per_seq[i]['best_ref'], 'identity': nov_per_seq[i]['identity'], 'subseq_of_cpp': nov_per_seq[i].get('subseq_of_cpp', False), 'superseq_of_cpp': nov_per_seq[i].get('superseq_of_cpp', False)}
        per_seq.append(rec)
    return (summary, per_seq)

def main():
    print('=' * 70)
    print('CPPainter-Generator: Comprehensive Sequence Evaluation')
    print('=' * 70)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'\nLoading reference CPPs from {REFERENCE_CPP_FILE.name} ...')
    reference = load_reference_cpps(REFERENCE_CPP_FILE)
    print(f'  Loaded {len(reference)} reference CPPs')
    print('\nLoading 5-PLM ensemble (for verification scoring) ...')
    predictor = CPPEnsemblePredictor()
    predictor.load_models()
    experiments = list(DEFAULT_EXPERIMENTS)
    already = {name for name, _, _ in experiments}
    for exp_dir in sorted(RESULTS.glob('rlevolve_*')):
        if 'backup' in exp_dir.name.lower() or 'old' in exp_dir.name.lower() or 'legacy' in exp_dir.name.lower():
            continue
        if not exp_dir.is_dir():
            continue
        suffix = exp_dir.name.replace('rlevolve_', '')
        if suffix in already:
            continue
        seqs_dir = exp_dir / 'generated_seqs'
        if seqs_dir.exists():
            tsvs = sorted(seqs_dir.glob('step*.tsv'))
            if tsvs:
                final = tsvs[-1].name
                experiments.append((suffix, exp_dir, f'generated_seqs/{final}'))
                print(f"\n✓ Auto-discovered experiment '{suffix}': final step = {final}")
    all_summaries = []
    all_per_seq = []
    for name, exp_dir, final_rel in experiments:
        summary, per_seq = evaluate_one_experiment(name, exp_dir, final_rel, reference, predictor)
        if summary is None:
            continue
        all_summaries.append(summary)
        for rec in per_seq:
            rec['experiment'] = name
            all_per_seq.append(rec)
        df_seq = pd.DataFrame(per_seq)
        out_path = OUT_DIR / f'{name}_per_seq.tsv'
        df_seq.to_csv(out_path, sep='\t', index=False)
        print(f'  ✓ Saved {len(per_seq)} per-seq records to {out_path.name}')
    print('\n' + '=' * 70)
    print('Master cross-experiment summary')
    print('=' * 70)
    df_sum = pd.DataFrame(all_summaries)
    out_master = OUT_DIR / 'cross_experiment_table.csv'
    df_sum.to_csv(out_master, index=False)
    print(f'\n✓ Saved master table to {out_master}')
    if len(df_sum) > 0:
        key_cols = ['experiment', 'initial_pcpp_mean', 'activity_pcpp_mean', 'delta_pcpp_mean', 'edit_edit_dist_mean', 'div_uniq_frac', 'nov_n_novel_strict', 'nov_frac_novel_strict']
        key_cols = [c for c in key_cols if c in df_sum.columns]
        print()
        print(df_sum[key_cols].to_string(index=False, float_format='%.4f'))
    print('\n' + '=' * 70)
    print('★ Novel CPP candidates (NOT in CPPainter-GenPool / CPPSite3)')
    print('=' * 70)
    df_all_seq = pd.DataFrame(all_per_seq)
    df_novel_strict = df_all_seq[(df_all_seq['novelty_category'] == 'Novel-strict') & (df_all_seq['final_pcpp'] > 0.85)].copy()
    df_novel_strict = df_novel_strict.sort_values('final_pcpp', ascending=False)
    df_novel_loose = df_all_seq[df_all_seq['novelty_category'].isin(['Novel-loose', 'Novel-strict']) & (df_all_seq['final_pcpp'] > 0.85)].copy()
    df_novel_loose = df_novel_loose.sort_values('final_pcpp', ascending=False)
    print(f'\nNovel-strict (identity < 60%, P_CPP > 0.85):')
    print(f'  Total: {len(df_novel_strict)}')
    print(f'\nNovel-loose (identity < 90%, P_CPP > 0.85):')
    print(f'  Total: {len(df_novel_loose)}')
    if len(df_novel_strict) > 0:
        out_novel = OUT_DIR / 'novel_cpps_strict.tsv'
        df_novel_strict.to_csv(out_novel, sep='\t', index=False)
        print(f'\n  ✓ Saved {len(df_novel_strict)} strict-novel CPPs to {out_novel.name}')
        print(f'\nTop 20 strict-novel CPPs (highest P_CPP):')
        print(f'{'Sequence':<35} | {'P_CPP':<8} | {'ID%':<6} | {'Exp':<12} | {'Mut.dist':<8}')
        print('-' * 90)
        for _, row in df_novel_strict.head(20).iterrows():
            print(f'{row['new'][:33]:<35} | {row['final_pcpp']:.4f}  | {row['identity'] * 100:5.1f}% | {row['experiment']:<12} | {row['edit_dist']:<8}')
    else:
        print('  (none found — all generated seqs are similar to reference)')
    if len(df_novel_loose) > 0:
        out_novel_loose = OUT_DIR / 'novel_cpps_loose.tsv'
        df_novel_loose.to_csv(out_novel_loose, sep='\t', index=False)
        print(f'\n  ✓ Saved {len(df_novel_loose)} loose-novel CPPs to {out_novel_loose.name}')
    print('\n' + '=' * 70)
    print('Evaluation complete!')
    print(f'  Outputs: {OUT_DIR}')
    print('=' * 70)
if __name__ == '__main__':
    main()
