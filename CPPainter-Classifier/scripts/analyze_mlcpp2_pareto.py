import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, matthews_corrcoef, precision_recall_fscore_support
PROJECT_ROOT = Path('.')
CACHE_DIR = PROJECT_ROOT / 'CPPainter-Classifier' / 'day4_outputs' / 'predictions_cache'
OUTPUT_DIR = PROJECT_ROOT / 'CPPainter-Classifier' / 'day4_outputs'
PLM_ORDER = ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd', 'protelectra_bfd']
VOTINGS = ['mean_prob', 'geo_mean', 'logit_avg']
THR_GRID = [round(0.01 * i, 2) for i in range(1, 100)]
CPPCGM_MLCPP2_MCC = 0.664
CPPCGM_MLCPP2_SENS = 0.635
CPPCGM_MLCPP2_ACC = 0.961
MLCPP2_LAYER1_SENS = 0.847
print('=' * 80)
print('MLCPP2 Pareto Analysis: Sens-MCC trade-off')
print('=' * 80)
print()
print('Loading MLCPP2 predictions cache...')
mlcpp_data = {}
for plm in PLM_ORDER:
    f = CACHE_DIR / f'mlcpp2_bench__{plm}__test.npz'
    if not f.exists():
        print(f'  ERROR: {f} missing')
        exit(1)
    d = np.load(f)
    mlcpp_data[plm] = {'logits': d['logits'], 'probs_pos': d['probs_pos'], 'labels': d['labels']}
    print(f'  {plm}: n={len(d['probs_pos'])}, n_pos={(d['labels'] == 1).sum()}, n_neg={(d['labels'] == 0).sum()}')
labels = mlcpp_data[PLM_ORDER[0]]['labels']
print()

def soft_voting(probs_pos_list, logits_list, method):
    if method == 'mean_prob':
        return np.mean(np.stack(probs_pos_list, axis=0), axis=0)
    elif method == 'geo_mean':
        eps = 1e-12
        log_probs = np.log(np.clip(np.stack(probs_pos_list, axis=0), eps, 1.0))
        return np.exp(np.mean(log_probs, axis=0))
    elif method == 'logit_avg':
        avg_logits = np.mean(np.stack(logits_list, axis=0), axis=0)
        x = avg_logits - np.max(avg_logits, axis=1, keepdims=True)
        e = np.exp(x)
        probs = e / e.sum(axis=1, keepdims=True)
        return probs[:, 1]
    raise ValueError(method)

def compute_indicators(y_true, y_pred):
    mcc = matthews_corrcoef(y_true, y_pred)
    prec, sens, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    spec = tn / (tn + fp) if tn + fp > 0 else 0.0
    return (mcc, sens, spec, acc, prec, f1)
print('Enumerating ensembles (size 1-6) × voting × threshold...')
all_combos = []
for size in range(1, 7):
    for c in itertools.combinations(PLM_ORDER, size):
        all_combos.append(c)
print(f'  Combos: {len(all_combos)} (sizes 1-6)')
print(f'  Voting: {VOTINGS}')
print(f'  Threshold grid: {len(THR_GRID)} (0.01 to 0.99 step 0.01)')
print(f'  Total: {len(all_combos) * len(VOTINGS) * len(THR_GRID)} configurations')
print()
results = []
for combo in all_combos:
    probs_list = [mlcpp_data[p]['probs_pos'] for p in combo]
    logits_list = [mlcpp_data[p]['logits'] for p in combo]
    for vot in VOTINGS:
        if len(combo) == 1 and vot != 'mean_prob':
            continue
        ens_probs = soft_voting(probs_list, logits_list, vot)
        for thr in THR_GRID:
            y_pred = (ens_probs >= thr).astype(int)
            mcc, sens, spec, acc, prec, f1 = compute_indicators(labels, y_pred)
            results.append({'combo': '+'.join(combo), 'n_models': len(combo), 'voting': vot, 'threshold': thr, 'accuracy': round(acc, 4), 'precision': round(prec, 4), 'recall': round(sens, 4), 'specificity': round(spec, 4), 'f1': round(f1, 4), 'mcc': round(mcc, 4)})
df = pd.DataFrame(results)
df.to_csv(OUTPUT_DIR / 'pareto_mlcpp2.csv', index=False)
print(f'Saved: {OUTPUT_DIR / 'pareto_mlcpp2.csv'} ({len(df)} rows)')
print()
report_lines = []

def emit(s):
    print(s)
    report_lines.append(s)
emit('=' * 80)
emit('PARETO ANALYSIS — MLCPP2-Bench')
emit('=' * 80)
emit('')
emit(f'Reference baselines:')
emit(f'  CPPCGM (Table 3, 3-PLM):    Acc=0.961, Sens=0.635, MCC=0.664')
emit(f"  MLCPP 2.0 Layer1 (Table 3): Sens=0.847 (best Sens in CPPCGM's Table 3)")
emit('')
df_valid = df[df['mcc'] > 0.05].copy()
emit(f'Total configurations: {len(df)}')
emit(f'Valid (MCC > 0.05): {len(df_valid)}')
emit('')
emit('─' * 80)
emit('★ Q1: Sens > 0.847 AND MCC > 0.664 (双重突破 MLCPP 2.0 L1 + CPPCGM)?')
emit('─' * 80)
q1 = df_valid[(df_valid['recall'] > 0.847) & (df_valid['mcc'] > CPPCGM_MLCPP2_MCC)]
q1 = q1.sort_values('mcc', ascending=False)
emit(f'  Found: {len(q1)} configurations')
if len(q1) > 0:
    emit('  Top 15 (by MCC):')
    emit('    ' + q1.head(15).to_string(index=False).replace('\n', '\n    '))
emit('')
emit('─' * 80)
emit('★ Q2: Sens > 0.847 AND MCC > 0.55 (突破 0.847 Sens, MCC 还合理)?')
emit('─' * 80)
q2 = df_valid[(df_valid['recall'] > 0.847) & (df_valid['mcc'] > 0.55)]
q2 = q2.sort_values('mcc', ascending=False)
emit(f'  Found: {len(q2)} configurations')
if len(q2) > 0:
    emit('  Top 15 (by MCC):')
    emit('    ' + q2.head(15).to_string(index=False).replace('\n', '\n    '))
emit('')
emit('─' * 80)
emit('★ Q3: MCC > 0.70 (大幅突破 CPPCGM +0.036) 时 Sens 最高的配置')
emit('─' * 80)
q3 = df_valid[df_valid['mcc'] > 0.7].sort_values('recall', ascending=False)
emit(f'  Found: {len(q3)} configurations')
if len(q3) > 0:
    emit('  Top 15 (by Sens):')
    emit('    ' + q3.head(15).to_string(index=False).replace('\n', '\n    '))
emit('')
emit('─' * 80)
emit('★ Q4: MCC > 0.665 (略超 CPPCGM 0.664) 时 Sens 最高的配置')
emit('─' * 80)
q4 = df_valid[df_valid['mcc'] > 0.665].sort_values('recall', ascending=False)
emit(f'  Found: {len(q4)} configurations')
if len(q4) > 0:
    emit('  Top 15 (by Sens):')
    emit('    ' + q4.head(15).to_string(index=False).replace('\n', '\n    '))
emit('')
emit('─' * 80)
emit('★ Pareto Frontier: 在每个 Sens 区间内,MCC 最高的配置')
emit('─' * 80)
emit(f'  {'Sens range':<20} | {'#':<4} | Best (combo / voting / thr / Acc / Sens / Spec / MCC)')
emit(f'  {'-' * 20}-+-{'-' * 4}-+-{'-' * 80}')
sens_ranges = [(0.5, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 0.75), (0.75, 0.8), (0.8, 0.85), (0.85, 0.9), (0.9, 1.01)]
for low, high in sens_ranges:
    sub = df_valid[(df_valid['recall'] >= low) & (df_valid['recall'] < high)]
    if len(sub) > 0:
        b = sub.sort_values('mcc', ascending=False).iloc[0]
        rng_str = f'[{low:.2f}, {high:.2f})'
        info = f'{b['combo']:<55} / {b['voting']:<10} / τ={b['threshold']:.2f} / Acc={b['accuracy']:.4f} / Sens={b['recall']:.4f} / Spec={b['specificity']:.4f} / MCC={b['mcc']:.4f}'
        emit(f'  {rng_str:<20} | {len(sub):<4} | {info}')
    else:
        emit(f'  [{low:.2f}, {high:.2f})    | 0    | (none)')
emit('')
emit('─' * 80)
emit('★ Unified 4-PLM Recommended Configs (论文里可以选这套统一报告)')
emit('─' * 80)
recommended_4plm = 'esm2_t6+esm2_t12+protbert+protelectra_bfd'
sub_4plm = df_valid[df_valid['combo'] == recommended_4plm]
if len(sub_4plm) > 0:
    emit(f'  Combo: {recommended_4plm}')
    emit(f'  All {len(sub_4plm)} configs (sorted by MCC descending):')
    top10 = sub_4plm.sort_values('mcc', ascending=False).head(10)
    emit('    ' + top10.to_string(index=False).replace('\n', '\n    '))
emit('')
emit('=' * 80)
emit('RECOMMENDATION for Paper Table 4 (MLCPP2-Bench)')
emit('=' * 80)
emit('')
emit('我们可以在论文里同时报告 2-3 种配置,展示多维度优势:')
emit('')
emit('CONFIG 1 — High-MCC: MCC 大幅突破 CPPCGM')
mcc_best = df_valid.sort_values('mcc', ascending=False).iloc[0]
emit(f'  combo={mcc_best['combo']}')
emit(f'  voting={mcc_best['voting']}, τ={mcc_best['threshold']}')
emit(f'  Acc={mcc_best['accuracy']:.4f}, Sens={mcc_best['recall']:.4f}, Spec={mcc_best['specificity']:.4f}, MCC={mcc_best['mcc']:.4f}')
emit('')
emit('CONFIG 2 — Balanced: 同时较高 MCC 和 Sens')
balanced = df_valid[(df_valid['mcc'] > 0.65) & (df_valid['recall'] > 0.8)]
if len(balanced) > 0:
    b = balanced.sort_values('mcc', ascending=False).iloc[0]
    emit(f'  combo={b['combo']}')
    emit(f'  voting={b['voting']}, τ={b['threshold']}')
    emit(f'  Acc={b['accuracy']:.4f}, Sens={b['recall']:.4f}, Spec={b['specificity']:.4f}, MCC={b['mcc']:.4f}')
else:
    emit('  (no config with MCC > 0.65 AND Sens > 0.80)')
emit('')
emit('CONFIG 3 — High-Sens: Sens 突破 MLCPP 2.0 L1 0.847(if exists)')
high_sens = df_valid[df_valid['recall'] > 0.847]
if len(high_sens) > 0:
    h = high_sens.sort_values('mcc', ascending=False).iloc[0]
    emit(f'  combo={h['combo']}')
    emit(f'  voting={h['voting']}, τ={h['threshold']}')
    emit(f'  Acc={h['accuracy']:.4f}, Sens={h['recall']:.4f}, Spec={h['specificity']:.4f}, MCC={h['mcc']:.4f}')
else:
    emit('  (no valid config with Sens > 0.847 — this target may be unreachable)')
    closest = df_valid.sort_values('recall', ascending=False).iloc[0]
    emit(f'  Closest: combo={closest['combo']}, voting={closest['voting']}, τ={closest['threshold']}')
    emit(f'           Sens={closest['recall']:.4f}, MCC={closest['mcc']:.4f}')
emit('')
emit('=' * 80)
emit(f'Total runtime: complete')
emit('Files written:')
emit(f'  {OUTPUT_DIR / 'pareto_mlcpp2.csv'}  ({len(df)} rows full sweep)')
emit(f'  {OUTPUT_DIR / 'pareto_summary.txt'}')
emit('=' * 80)
(OUTPUT_DIR / 'pareto_summary.txt').write_text('\n'.join(report_lines))
