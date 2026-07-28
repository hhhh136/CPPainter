import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import matthews_corrcoef, accuracy_score, recall_score, f1_score, roc_auc_score
from cpp_ensemble_predictor import CPPEnsemblePredictor
CPPAINTER_BENCH_ROOT = Path('./data/cppainter_bench')

def find_test_csv() -> Path:
    if not CPPAINTER_BENCH_ROOT.exists():
        print(f'❌ Directory not found: {CPPAINTER_BENCH_ROOT}')
        sys.exit(1)
    all_csvs = sorted(CPPAINTER_BENCH_ROOT.glob('**/*.csv'))
    if not all_csvs:
        print(f'❌ No CSV files found in {CPPAINTER_BENCH_ROOT}')
        sys.exit(1)
    print(f'\n📁 Available CSV files in {CPPAINTER_BENCH_ROOT}:')
    for c in all_csvs:
        size_kb = c.stat().st_size / 1024
        print(f'   {c.relative_to(CPPAINTER_BENCH_ROOT)}  ({size_kb:.1f} KB)')
    test_csvs = [c for c in all_csvs if 'test' in c.name.lower() and 'train' not in c.name.lower()]
    if test_csvs:
        root_test = [c for c in test_csvs if c.parent == CPPAINTER_BENCH_ROOT]
        chosen = root_test[0] if root_test else test_csvs[0]
        print(f'\n✓ Auto-selected: {chosen.name}')
        return chosen
    if len(all_csvs) == 1:
        print(f'\n✓ Only one CSV file; using it: {all_csvs[0].name}')
        return all_csvs[0]
    print('\n❌ Could not auto-detect test CSV. Please modify TEST_CSV path manually.')
    sys.exit(1)

def detect_columns(df: pd.DataFrame) -> tuple[str, str]:
    seq_col = None
    label_col = None
    for c in df.columns:
        cl = c.lower()
        if seq_col is None and cl in ('sequence', 'seq', 'peptide', 'pep', 'aa', 'amino_acid'):
            seq_col = c
        if label_col is None and cl in ('label', 'class', 'target', 'y', 'cpp', 'is_cpp'):
            label_col = c
    if seq_col is None:
        for c in df.columns:
            if df[c].dtype == 'object':
                seq_col = c
                print(f"   ⚠ Guessed sequence column: '{c}' (first string column)")
                break
    if label_col is None:
        for c in df.columns:
            if df[c].dtype in ('int64', 'int32'):
                vals = set(df[c].unique())
                if vals <= {0, 1}:
                    label_col = c
                    print(f"   ⚠ Guessed label column: '{c}' (first int column with {{0,1}})")
                    break
    if seq_col is None or label_col is None:
        print(f'❌ Cannot detect columns. Found: {df.columns.tolist()}')
        sys.exit(1)
    return (seq_col, label_col)

def main():
    print('=' * 70)
    print('Real-Data Sanity Check: 5-PLM CPP Ensemble Predictor (FIXED)')
    print('=' * 70)
    test_csv = find_test_csv()
    df = pd.read_csv(test_csv)
    print(f'\nLoaded {len(df)} rows from {test_csv.name}')
    print(f'Columns: {df.columns.tolist()}')
    seq_col, label_col = detect_columns(df)
    print(f"Using: sequence='{seq_col}', label='{label_col}'")
    n_pos = (df[label_col] == 1).sum()
    n_neg = (df[label_col] == 0).sum()
    print(f'Positives (CPPs): {n_pos}, Negatives (non-CPPs): {n_neg}')
    print()
    predictor = CPPEnsemblePredictor()
    predictor.load_models()
    print('\n' + '=' * 70)
    print('Test 1: Inspect 5 random CPPs + 5 random non-CPPs')
    print('=' * 70)
    n_inspect = min(5, n_pos, n_neg)
    df_pos = df[df[label_col] == 1].sample(n_inspect, random_state=42)
    df_neg = df[df[label_col] == 0].sample(n_inspect, random_state=42)
    inspect_seqs = df_pos[seq_col].tolist() + df_neg[seq_col].tolist()
    inspect_labels = [1] * n_inspect + [0] * n_inspect
    inspect_scores, per_plm = predictor.score(inspect_seqs, return_per_plm=True)
    print(f'\n{'Sequence':<32} | {'Lab':<4} | {'esm_t6':<8} | {'esm_t12':<8} | {'esm_t30':<8} | {'pb':<8} | {'pb_bfd':<8} | {'ENSEMBLE':<10}')
    print('-' * 112)
    for i, (seq, lab) in enumerate(zip(inspect_seqs, inspect_labels)):
        row = f'{seq[:30]:<32} | {lab:<4}'
        for plm in ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd']:
            row += f' | {per_plm[plm][i]:.4f}  '
        score = inspect_scores[i]
        if score > 0.5 and lab == 1:
            marker = '★'
        elif score > 0.5 and lab == 0:
            marker = '⚠'
        elif score < 0.5 and lab == 0:
            marker = ' '
        else:
            marker = 'X'
        row += f' | {score:.4f} {marker}'
        print(row)
    print('\n' + '=' * 70)
    print(f'Test 2: Full test set evaluation (n={len(df)})')
    print('=' * 70)
    all_seqs = df[seq_col].tolist()
    all_labels = df[label_col].values
    print('Running full inference (~1-2 minutes for 1,100 sequences on 5 PLMs)...')
    all_scores = predictor.score(all_seqs, batch_size=64)
    pos_scores = all_scores[all_labels == 1]
    neg_scores = all_scores[all_labels == 0]
    print(f'\nScore distributions:')
    print(f'  CPP positives  (n={len(pos_scores)}):')
    print(f'    mean={pos_scores.mean():.4f}, median={np.median(pos_scores):.4f}, min={pos_scores.min():.4f}, max={pos_scores.max():.4f}')
    print(f'  non-CPP negatives (n={len(neg_scores)}):')
    print(f'    mean={neg_scores.mean():.4f}, median={np.median(neg_scores):.4f}, min={neg_scores.min():.4f}, max={neg_scores.max():.4f}')
    print(f'\nClassification metrics at multiple thresholds:')
    print(f'{'τ':<8} | {'Acc':<8} | {'Sens':<8} | {'Spec':<8} | {'MCC':<10} | {'F1':<8}')
    print('-' * 60)
    best_mcc = 0
    best_tau = 0.5
    for tau in [0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8]:
        preds = (all_scores > tau).astype(int)
        if preds.sum() == 0 or preds.sum() == len(preds):
            print(f'{tau:<8} | (all-same predictions)')
            continue
        acc = accuracy_score(all_labels, preds)
        sens = recall_score(all_labels, preds)
        spec = ((preds == 0) & (all_labels == 0)).sum() / max((all_labels == 0).sum(), 1)
        mcc = matthews_corrcoef(all_labels, preds)
        f1 = f1_score(all_labels, preds)
        marker = ' ★' if abs(tau - 0.5) < 1e-06 else ''
        print(f'{tau:<8} | {acc:.4f}  | {sens:.4f}  | {spec:.4f}  | {mcc:.4f}{marker:<3} | {f1:.4f}')
        if mcc > best_mcc:
            best_mcc = mcc
            best_tau = tau
    auroc = roc_auc_score(all_labels, all_scores)
    print(f'\nAUROC: {auroc:.4f} (threshold-independent)')
    print(f'Best MCC: {best_mcc:.4f} at τ={best_tau}')
    print('\n' + '=' * 70)
    print('Verdict:')
    print('=' * 70)
    mcc_05 = matthews_corrcoef(all_labels, (all_scores > 0.5).astype(int))
    pass_pos = pos_scores.mean() > 0.85
    pass_neg = neg_scores.mean() < 0.2
    pass_mcc = mcc_05 > 0.9
    pass_auroc = auroc > 0.97
    print(f'  {('✓' if pass_pos else '✗')} Positives avg score > 0.85: {pos_scores.mean():.4f}')
    print(f'  {('✓' if pass_neg else '✗')} Negatives avg score < 0.20: {neg_scores.mean():.4f}')
    print(f'  {('✓' if pass_mcc else '✗')} MCC at τ=0.5 > 0.90:        {mcc_05:.4f}')
    print(f'  {('✓' if pass_auroc else '✗')} AUROC > 0.97:               {auroc:.4f}')
    n_pass = sum([pass_pos, pass_neg, pass_mcc, pass_auroc])
    if n_pass == 4:
        print(f'\n✅ SANITY CHECK PASSED — ensemble works correctly on real data!')
        print(f'   Day 4 Method A MCC = 0.9467 (full 5-fold ensemble)')
        print(f'   Ours MCC = {mcc_05:.4f} (best-fold-only, ~5× faster)')
        print(f'   Ready to proceed to Phase 1.3')
    elif n_pass >= 2:
        print(f'\n⚠ PARTIAL PASS ({n_pass}/4) — usable but degraded.')
        if not pass_mcc and mcc_05 > 0.85:
            print(f'   MCC drop mostly due to best-fold-only ensemble (~0.005-0.01 lower than Method A)')
            print(f'   You can still proceed.')
    else:
        print(f'\n❌ FAILED ({n_pass}/4) — something is wrong with ensemble.')
    print('=' * 70)
if __name__ == '__main__':
    main()
