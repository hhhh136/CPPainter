import json
import time
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
PROJECT = Path('.')
DATA_DIR = PROJECT / 'CPPainter-Classifier' / 'data'
OUT_DIR = PROJECT / 'CPPainter-Classifier' / 'day4_outputs'
DATASETS = {'cppainter_bench': {'subdir': 'cppainter_bench', 'train': 'CPPainter-Bench-train.csv', 'test': 'CPPainter-Bench-test.csv', 'is_main': True}, 'cppcgm_bench': {'subdir': 'cppcgm_bench', 'train': 'CPPCGM-Bench-train.csv', 'test': 'CPPCGM-Bench-test.csv', 'is_main': False}, 'siamesecpp_bench': {'subdir': 'siamesecpp_bench', 'train': 'SiameseCPP-Bench-train.csv', 'test': 'SiameseCPP-Bench-test.csv', 'is_main': False}, 'mlcpp2_bench': {'subdir': 'mlcpp2_bench', 'train': 'MLCPP2-Bench-train.csv', 'test': 'MLCPP2-Bench-test.csv', 'is_main': False}}
AA = 'ACDEFGHIKLMNPQRSTVWY'
AA_LIST = list(AA)
DPC_PAIRS = [a + b for a in AA for b in AA]
HYDRO = {'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'K': -3.9, 'L': 3.8, 'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5, 'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3}
CHARGE_POS = {'R', 'K', 'H'}
CHARGE_NEG = {'D', 'E'}
AROMATIC = {'F', 'W', 'Y', 'H'}
POLAR = {'S', 'T', 'N', 'Q', 'C', 'Y'}

def featurize_one(seq):
    seq = seq.upper().strip()
    seq = ''.join([a for a in seq if a in AA])
    n = len(seq)
    if n == 0:
        return np.zeros(20 + 400 + 7, dtype=np.float32)
    aac = np.zeros(20, dtype=np.float32)
    for a in seq:
        if a in AA:
            aac[AA_LIST.index(a)] += 1
    aac /= n
    dpc = np.zeros(400, dtype=np.float32)
    if n >= 2:
        idx = {p: i for i, p in enumerate(DPC_PAIRS)}
        for i in range(n - 1):
            pair = seq[i:i + 2]
            if pair in idx:
                dpc[idx[pair]] += 1
        dpc /= n - 1
    physico = np.zeros(7, dtype=np.float32)
    physico[0] = np.mean([HYDRO.get(a, 0) for a in seq])
    physico[1] = sum((1 for a in seq if a in CHARGE_POS)) / n
    physico[2] = sum((1 for a in seq if a in CHARGE_NEG)) / n
    physico[3] = sum((1 for a in seq if a in AROMATIC)) / n
    physico[4] = sum((1 for a in seq if a in POLAR)) / n
    physico[5] = n / 70.0
    net_charge = sum((1 for a in seq if a in CHARGE_POS)) - sum((1 for a in seq if a in CHARGE_NEG))
    physico[6] = net_charge / n
    return np.concatenate([aac, dpc, physico])

def featurize(seqs):
    return np.stack([featurize_one(s) for s in seqs], axis=0)

def compute_metrics(y_true, y_pred, y_prob_pos):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    spec = tn / (tn + fp) if tn + fp > 0 else 0.0
    out = {'accuracy': float(acc), 'precision': float(p), 'recall': float(r), 'specificity': float(spec), 'f1': float(f1), 'mcc': float(mcc)}
    try:
        out['auroc'] = float(roc_auc_score(y_true, y_prob_pos))
        out['auprc'] = float(average_precision_score(y_true, y_prob_pos))
    except Exception:
        out['auroc'] = float('nan')
        out['auprc'] = float('nan')
    return out

def get_models():
    return {'SVM_RBF': SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, class_weight='balanced', random_state=42), 'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1, class_weight='balanced', random_state=42), 'MLP': MLPClassifier(hidden_layer_sizes=(256, 64), activation='relu', solver='adam', max_iter=200, early_stopping=True, random_state=42)}

def load_csv(csv_path):
    df = pd.read_csv(csv_path)
    seq_col = 'Sequence' if 'Sequence' in df.columns else 'sequence'
    lab_col = 'Label' if 'Label' in df.columns else 'label'
    return (df[seq_col].tolist(), np.array(df[lab_col].astype(int).tolist()))

def main():
    print('=' * 80)
    print('Classical Baselines: SVM / RF / MLP across 4 datasets')
    print('=' * 80)
    print()
    rows = []
    t_start = time.time()
    for ds_key, ds_spec in DATASETS.items():
        print(f'\n{'=' * 80}')
        print(f'Dataset: {ds_key}')
        print(f'{'=' * 80}')
        train_csv = DATA_DIR / ds_spec['subdir'] / ds_spec['train']
        test_csv = DATA_DIR / ds_spec['subdir'] / ds_spec['test']
        train_seqs, y_train = load_csv(train_csv)
        test_seqs, y_test = load_csv(test_csv)
        print(f'  Train: n={len(train_seqs)} ({(y_train == 1).sum()} pos + {(y_train == 0).sum()} neg)')
        print(f'  Test:  n={len(test_seqs)} ({(y_test == 1).sum()} pos + {(y_test == 0).sum()} neg)')
        t0 = time.time()
        X_train = featurize(train_seqs)
        X_test = featurize(test_seqs)
        print(f'  Features extracted: train={X_train.shape}, test={X_test.shape} ({time.time() - t0:.1f}s)')
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        models = get_models()
        if ds_spec['is_main']:
            print(f'\n  Main benchmark: 5-fold CV on train + test on held-out test')
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            for model_name, _ in models.items():
                cv_metrics = []
                test_metrics_per_fold = []
                for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train_s, y_train)):
                    m = get_models()[model_name]
                    m.fit(X_train_s[tr_idx], y_train[tr_idx])
                    y_va_pred = m.predict(X_train_s[va_idx])
                    y_va_prob = m.predict_proba(X_train_s[va_idx])[:, 1]
                    metric_va = compute_metrics(y_train[va_idx], y_va_pred, y_va_prob)
                    cv_metrics.append(metric_va)
                row = {'dataset': ds_key, 'model': model_name, 'n_train': len(train_seqs), 'n_test': len(test_seqs), 'evaluation': '5fold_cv_val'}
                for k in ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'auroc', 'auprc']:
                    vals = [fm[k] for fm in cv_metrics]
                    row[k] = round(float(np.mean(vals)), 4)
                    row[f'{k}_std'] = round(float(np.std(vals)), 4)
                rows.append(row)
                print(f'    [{model_name}] 5-fold CV: MCC={row['mcc']:.4f}±{row['mcc_std']:.4f} Acc={row['accuracy']:.4f} Sens={row['recall']:.4f}')
        else:
            for model_name, model in models.items():
                t1 = time.time()
                model.fit(X_train_s, y_train)
                y_test_pred = model.predict(X_test_s)
                y_test_prob = model.predict_proba(X_test_s)[:, 1]
                m = compute_metrics(y_test, y_test_pred, y_test_prob)
                row = {'dataset': ds_key, 'model': model_name, 'n_train': len(train_seqs), 'n_test': len(test_seqs), 'evaluation': 'test'}
                for k in ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'auroc', 'auprc']:
                    row[k] = round(float(m[k]), 4)
                    row[f'{k}_std'] = float('nan')
                rows.append(row)
                print(f'    [{model_name}] (single, {time.time() - t1:.1f}s): MCC={m['mcc']:.4f} Acc={m['accuracy']:.4f} Sens={m['recall']:.4f} Spec={m['specificity']:.4f}')
    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / 'classical_baselines_results.csv'
    df.to_csv(out_csv, index=False)
    print()
    print('=' * 80)
    print(f'Saved: {out_csv}')
    print(f'Total time: {(time.time() - t_start) / 60:.1f} min')
    print('=' * 80)
    print('\n★ Summary (MCC across datasets × models):')
    pivot = df.pivot_table(index='model', columns='dataset', values='mcc')
    print(pivot.to_string())
    print('\n★ Comparison vs our best ensemble (MCC):')
    ours = {'cppainter_bench': 0.9467, 'cppcgm_bench': 0.9047, 'siamesecpp_bench': 0.9348, 'mlcpp2_bench': 0.7339}
    for ds_key, ours_mcc in ours.items():
        baseline_best = df[df['dataset'] == ds_key]['mcc'].max()
        print(f'  {ds_key:<20} | Best baseline MCC = {baseline_best:.4f} | Our ensemble MCC = {ours_mcc:.4f} | gain = +{ours_mcc - baseline_best:.4f}')
if __name__ == '__main__':
    main()
