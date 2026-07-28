import json
from pathlib import Path
import pandas as pd
import numpy as np
import sys
PROJECT_ROOT = Path('.')
RUNS_DIR = PROJECT_ROOT / 'CPPainter-Classifier' / 'runs'
DAY4_DIR = PROJECT_ROOT / 'CPPainter-Classifier' / 'day4_outputs'
OUTPUT_DIR = DAY4_DIR
PLM_ORDER = ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd', 'protelectra_bfd']
PLM_LABELS = {'esm2_t6': 'ESM-2 (t6, 8M)', 'esm2_t12': 'ESM-2 (t12, 35M)', 'esm2_t30': 'ESM-2 (t30, 150M)', 'protbert': 'ProtBert', 'protbert_bfd': 'ProtBert-BFD', 'protelectra_bfd': 'ProtElectra-BFD'}
LEGACY = ['cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']
ALL_DS = ['cppainter_bench'] + LEGACY
METRICS = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'auroc', 'auprc']
print('=' * 80)
print('Stage 1: Internal Ensemble Ablation Analysis')
print('=' * 80)
print()
print('─' * 80)
print('(1) Loading single PLM baselines from runs/')
print('─' * 80)
single_rows = []
for ds in ALL_DS:
    for plm in PLM_ORDER:
        if ds == 'cppainter_bench':
            fold_metrics = {k: [] for k in METRICS}
            for fold in range(5):
                cfg_path = RUNS_DIR / ds / plm / f'fold{fold}' / 'config.json'
                if not cfg_path.exists():
                    continue
                cfg = json.load(open(cfg_path))
                if 'final_metrics' in cfg.get('results', {}):
                    for k in METRICS:
                        v = cfg['results']['final_metrics'].get(k)
                        if v is not None:
                            fold_metrics[k].append(v)
                elif 'best_mcc' in cfg['results']:
                    fold_metrics['mcc'].append(cfg['results']['best_mcc'])
            row = {'dataset': ds, 'plm': plm, 'plm_label': PLM_LABELS[plm], 'mode': '5fold_mean'}
            for k in METRICS:
                vals = fold_metrics[k]
                if vals:
                    row[k] = round(float(np.mean(vals)), 4)
                    row[f'{k}_std'] = round(float(np.std(vals)), 4)
                else:
                    row[k] = float('nan')
                    row[f'{k}_std'] = float('nan')
            single_rows.append(row)
        else:
            cfg_path = RUNS_DIR / ds / plm / 'single' / 'config.json'
            if not cfg_path.exists():
                continue
            cfg = json.load(open(cfg_path))
            row = {'dataset': ds, 'plm': plm, 'plm_label': PLM_LABELS[plm], 'mode': 'single'}
            if 'final_metrics' in cfg.get('results', {}):
                for k in METRICS:
                    v = cfg['results']['final_metrics'].get(k)
                    row[k] = round(v, 4) if v is not None else float('nan')
            else:
                for k in METRICS:
                    if k == 'mcc' and 'best_mcc' in cfg['results']:
                        row[k] = round(cfg['results']['best_mcc'], 4)
                    else:
                        row[k] = float('nan')
            single_rows.append(row)
single_df = pd.DataFrame(single_rows)
single_df.to_csv(OUTPUT_DIR / 'single_plm_baselines.csv', index=False)
print(f'  Saved: {OUTPUT_DIR / 'single_plm_baselines.csv'} ({len(single_df)} rows)')
print()
print('  Single PLM data availability check:')
for ds in ALL_DS:
    sub = single_df[single_df['dataset'] == ds]
    n_mcc = sub['mcc'].notna().sum()
    n_acc = sub['accuracy'].notna().sum()
    print(f'    {ds}: {len(sub)} PLMs, MCC available: {n_mcc}, Acc available: {n_acc}')
print()
print('─' * 80)
print('(2) Ensemble size ablation (from Day 4 ablation_table.csv)')
print('─' * 80)
ab_csv = DAY4_DIR / 'ablation_table.csv'
if not ab_csv.exists():
    print(f'  ERROR: {ab_csv} not found. Did Day 4 ensemble_eval.py run?')
    sys.exit(1)
ab_df = pd.read_csv(ab_csv)
print(f'  Loaded ablation_table.csv: {len(ab_df)} rows')
print()
size_ablation_rows = []
for ds in ALL_DS:
    for n_models in range(2, 7):
        sub = ab_df[(ab_df['dataset'] == ds) & (ab_df['n_models'] == n_models)]
        if len(sub) == 0:
            continue
        best_idx = sub['mcc'].idxmax()
        b = sub.loc[best_idx]
        row = {'dataset': ds, 'n_models': int(n_models), 'combo': b['combo'], 'voting': b['voting'], 'thr_mode': b['thr_mode'], 'threshold': float(b['threshold'])}
        for k in METRICS:
            if k in b:
                row[k] = float(b[k])
        size_ablation_rows.append(row)
size_df = pd.DataFrame(size_ablation_rows)
size_df.to_csv(OUTPUT_DIR / 'size_ablation.csv', index=False)
print(f'  Saved: {OUTPUT_DIR / 'size_ablation.csv'} ({len(size_df)} rows)')
print()
print('  Ensemble MCC by size (best within each size):')
for ds in ALL_DS:
    print(f'    {ds}:')
    sub = size_df[size_df['dataset'] == ds].sort_values('n_models')
    for _, r in sub.iterrows():
        print(f'      n={r['n_models']} | {r['voting']:<10} | τ={r['threshold']:.2f} | MCC={r['mcc']:.4f} Sens={r['recall']:.4f} | {r['combo']}')
    print()
print('─' * 80)
print('(3) Single PLM MCC ranking per dataset')
print('─' * 80)
for ds in ALL_DS:
    sub = single_df[single_df['dataset'] == ds].sort_values('mcc', ascending=False)
    print(f'\n  {ds}:')
    print(f'    {'PLM':<18} | {'MCC':<14} | {'Acc':<6} | {'Sens':<6} | {'Spec':<6}')
    print(f'    {'-' * 18}-+-{'-' * 14}-+-{'-' * 6}-+-{'-' * 6}-+-{'-' * 6}')
    for _, r in sub.iterrows():
        mcc_v = r.get('mcc', float('nan'))
        if ds == 'cppainter_bench' and 'mcc_std' in r and pd.notna(r['mcc_std']):
            mcc_str = f'{mcc_v:.4f}±{r['mcc_std']:.4f}'
        else:
            mcc_str = f'{mcc_v:.4f}' if pd.notna(mcc_v) else 'N/A'

        def fmt(v):
            return f'{v:.4f}' if pd.notna(v) else '  N/A '
        print(f'    {r['plm']:<18} | {mcc_str:<14} | {fmt(r.get('accuracy'))} | {fmt(r.get('recall'))} | {fmt(r.get('specificity'))}')
    best_ens = size_df[size_df['dataset'] == ds].sort_values('mcc', ascending=False).head(1)
    if len(best_ens) > 0:
        b = best_ens.iloc[0]
        gain = b['mcc'] - sub['mcc'].max()
        print(f'    {'★ Best ensemble':<18} | {b['mcc']:.4f}        |        |        |  (gain +{gain:.4f} over best single PLM)')
print()
print('─' * 80)
print('(4) Building Table 1 for CPPainter-Bench (combined single + ensemble)')
print('─' * 80)
t1_rows = []
for plm in PLM_ORDER:
    sub = single_df[(single_df['dataset'] == 'cppainter_bench') & (single_df['plm'] == plm)]
    if len(sub) > 0:
        r = sub.iloc[0]
        t1_rows.append({'method': f'Single: {PLM_LABELS[plm]}', 'n_models': 1, 'combo': plm, 'mcc': r.get('mcc', float('nan')), 'mcc_std': r.get('mcc_std', float('nan')), 'voting': '-', 'threshold': '-'})
for n in range(2, 7):
    sub = size_df[(size_df['dataset'] == 'cppainter_bench') & (size_df['n_models'] == n)]
    if len(sub) > 0:
        b = sub.iloc[0]
        marker = ' ★ MAIN' if n == 5 else ''
        t1_rows.append({'method': f'Ensemble (n={n}){marker}', 'n_models': n, 'combo': b['combo'], 'mcc': b['mcc'], 'mcc_std': float('nan'), 'voting': b['voting'], 'threshold': b['threshold'], 'accuracy': b.get('accuracy'), 'recall': b.get('recall'), 'specificity': b.get('specificity'), 'f1': b.get('f1'), 'auroc': b.get('auroc'), 'auprc': b.get('auprc')})
t1_df = pd.DataFrame(t1_rows)
t1_df.to_csv(OUTPUT_DIR / 'table1_cppainter_bench.csv', index=False)
print(f'  Saved: {OUTPUT_DIR / 'table1_cppainter_bench.csv'} ({len(t1_df)} rows)')
print()
print(t1_df.to_string(index=False))
print()
print('─' * 80)
print('(5) Method A (5-fold inner val ensemble) vs Method B (best-fold test ensemble)')
print('─' * 80)
results_json = DAY4_DIR / 'results_all.json'
if results_json.exists():
    with open(results_json) as f:
        all_results = json.load(f)
    method_b_results = all_results.get('cppainter_bench', {}).get('methodB', [])
    print(f'  Method B configurations: {len(method_b_results)}')
    method_b_rows = []
    for r in method_b_results:
        if r is None:
            continue
        for thr_mode in ['tau_0.5', 'tau_best']:
            if thr_mode not in r:
                continue
            m = r[thr_mode]
            method_b_rows.append({'combo': '+'.join(r['combo']), 'n_models': r['n_models'], 'voting': r['voting'], 'thr_mode': thr_mode, 'threshold': m.get('threshold', 0.5), 'mcc': m.get('mcc', float('nan')), 'accuracy': m.get('accuracy', float('nan')), 'recall': m.get('recall', float('nan')), 'specificity': m.get('specificity', float('nan'))})
    if method_b_rows:
        method_b_df = pd.DataFrame(method_b_rows)
        method_b_df = method_b_df.sort_values('mcc', ascending=False)
        best_b = method_b_df.iloc[0]
        best_a = size_df[size_df['dataset'] == 'cppainter_bench'].sort_values('mcc', ascending=False).iloc[0]
        print(f'\n  Best Method A (5-fold inner val): MCC={best_a['mcc']:.4f}')
        print(f'    {best_a['combo']} | {best_a['voting']} | τ={best_a['threshold']:.2f}')
        print(f'\n  Best Method B (best-fold test):   MCC={best_b['mcc']:.4f}')
        print(f'    {best_b['combo']} | {best_b['voting']} | {best_b['thr_mode']} τ={best_b['threshold']:.2f}')
        method_b_df.head(10).to_csv(OUTPUT_DIR / 'table1_methodB_top10.csv', index=False)
        print(f'\n  Saved: {OUTPUT_DIR / 'table1_methodB_top10.csv'}')
else:
    print(f'  WARNING: {results_json} not found')
print()
report = []
report.append('=' * 80)
report.append('Stage 1: Internal Ensemble Ablation Summary')
report.append('=' * 80)
report.append('')
report.append(f'Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}')
report.append('')
report.append('─' * 80)
report.append('Single PLM MCC Ranking on each dataset')
report.append('─' * 80)
for ds in ALL_DS:
    sub = single_df[single_df['dataset'] == ds].sort_values('mcc', ascending=False)
    report.append(f'\n  {ds}:')
    for _, r in sub.iterrows():
        mcc_v = r.get('mcc', float('nan'))
        if ds == 'cppainter_bench' and pd.notna(r.get('mcc_std')):
            mcc_str = f'{mcc_v:.4f}±{r['mcc_std']:.4f}'
        else:
            mcc_str = f'{mcc_v:.4f}' if pd.notna(mcc_v) else 'N/A'
        report.append(f'    {r['plm']:<20} | MCC={mcc_str}')
report.append('')
report.append('─' * 80)
report.append('Ensemble Size Ablation (best by MCC within each size)')
report.append('─' * 80)
for ds in ALL_DS:
    report.append(f'\n  {ds}:')
    sub = size_df[size_df['dataset'] == ds].sort_values('n_models')
    for _, r in sub.iterrows():
        report.append(f'    n={r['n_models']} | voting={r['voting']:<10} | τ={r['threshold']:.2f} | MCC={r['mcc']:.4f} Sens={r['recall']:.4f} Acc={r['accuracy']:.4f}')
        report.append(f'           combo: {r['combo']}')
report.append('')
report.append('─' * 80)
report.append('Key insight: Ensemble gain over best single PLM')
report.append('─' * 80)
for ds in ALL_DS:
    sub_single = single_df[single_df['dataset'] == ds]
    sub_ens = size_df[size_df['dataset'] == ds]
    if len(sub_single) == 0 or len(sub_ens) == 0:
        continue
    best_single_mcc = sub_single['mcc'].max()
    best_ens_mcc = sub_ens['mcc'].max()
    gain = best_ens_mcc - best_single_mcc
    report.append(f'  {ds:<20} | best single MCC={best_single_mcc:.4f} → best ensemble MCC={best_ens_mcc:.4f} | gain +{gain:.4f}')
report.append('')
report.append('=' * 80)
report.append('Output files in ./day4_outputs/:')
report.append('  single_plm_baselines.csv     - Each dataset × PLM single fine-tune metrics')
report.append('  size_ablation.csv             - Each dataset × ensemble size, best config')
report.append('  table1_cppainter_bench.csv    - Combined Table 1 for CPPainter-Bench')
report.append('  table1_methodB_top10.csv      - CPPainter-Bench Method B top 10 (best-fold test ensemble)')
report.append('  ablation_summary.txt          - This report')
report.append('=' * 80)
(OUTPUT_DIR / 'ablation_summary.txt').write_text('\n'.join(report))
print('\n' + '\n'.join(report))
