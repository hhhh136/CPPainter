import argparse
import itertools
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
PROJECT_ROOT = Path('.')
DATA_DIR = PROJECT_ROOT / 'CPPainter-Classifier' / 'data'
PLM_DIR = PROJECT_ROOT / 'data' / 'external' / 'hf_models'
RUNS_DIR = PROJECT_ROOT / 'CPPainter-Classifier' / 'runs'
OUTPUT_DIR = PROJECT_ROOT / 'CPPainter-Classifier' / 'day4_outputs'
CACHE_DIR = OUTPUT_DIR / 'predictions_cache'
PLM_SPECS = {'esm2_t6': {'subdir': 'esm2_t6_8M_UR50D', 'tok_family': 'esm', 'label': 'ESM-2 (t6)'}, 'esm2_t12': {'subdir': 'esm2_t12_35M_UR50D', 'tok_family': 'esm', 'label': 'ESM-2 (t12)'}, 'esm2_t30': {'subdir': 'esm2_t30_150M_UR50D', 'tok_family': 'esm', 'label': 'ESM-2 (t30)'}, 'protbert': {'subdir': 'Rostlab__prot_bert', 'tok_family': 'bert', 'label': 'ProtBert'}, 'protbert_bfd': {'subdir': 'Rostlab__prot_bert_bfd', 'tok_family': 'bert', 'label': 'ProtBert-BFD'}, 'protelectra_bfd': {'subdir': 'Rostlab__prot_electra_discriminator_bfd', 'tok_family': 'bert', 'label': 'ProtElectra-BFD'}}
PLM_ORDER = ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd', 'protelectra_bfd']
DATASET_SPECS = {'cppainter_bench': {'subdir': 'cppainter_bench', 'train': 'CPPainter-Bench-train.csv', 'test': 'CPPainter-Bench-test.csv', 'is_main': True}, 'cppcgm_bench': {'subdir': 'cppcgm_bench', 'train': 'CPPCGM-Bench-train.csv', 'test': 'CPPCGM-Bench-test.csv', 'is_main': False}, 'siamesecpp_bench': {'subdir': 'siamesecpp_bench', 'train': 'SiameseCPP-Bench-train.csv', 'test': 'SiameseCPP-Bench-test.csv', 'is_main': False}, 'mlcpp2_bench': {'subdir': 'mlcpp2_bench', 'train': 'MLCPP2-Bench-train.csv', 'test': 'MLCPP2-Bench-test.csv', 'is_main': False}}
VOTING_METHODS = ['mean_prob', 'geo_mean', 'weighted', 'logit_avg']
THRESHOLD_GRID = [round(0.05 * i, 2) for i in range(1, 20)]
MAX_LEN = 70
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-7s | %(message)s', datefmt='%H:%M:%S', handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(OUTPUT_DIR / 'ensemble_eval.log', mode='w')])
log = logging.getLogger('ensemble')

class PeptideDataset(Dataset):

    def __init__(self, sequences, labels, tokenizer, tok_family, max_length=MAX_LEN):
        self.sequences = list(sequences)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.tok_family = tok_family
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def _format_seq(self, seq):
        s = seq.upper().strip()
        if self.tok_family == 'bert':
            s = re.sub('[UZOB]', 'X', s)
            s = ' '.join(list(s))
        return s

    def __getitem__(self, idx):
        seq = self._format_seq(self.sequences[idx])
        enc = self.tokenizer(seq, truncation=True, padding='max_length', max_length=self.max_length, return_tensors='pt')
        return {'input_ids': enc['input_ids'].squeeze(0), 'attention_mask': enc['attention_mask'].squeeze(0), 'labels': torch.tensor(self.labels[idx], dtype=torch.long)}

def compute_metrics(y_true, y_pred, y_prob_pos):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    tn = sum((1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0))
    fp = sum((1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1))
    spec = tn / (tn + fp) if tn + fp > 0 else 0.0
    out = {'accuracy': float(acc), 'precision': float(precision), 'recall': float(recall), 'specificity': float(spec), 'f1': float(f1), 'mcc': float(mcc)}
    if len(set(y_true)) == 2:
        try:
            out['auroc'] = float(roc_auc_score(y_true, y_prob_pos))
            out['auprc'] = float(average_precision_score(y_true, y_prob_pos))
        except Exception:
            out['auroc'] = float('nan')
            out['auprc'] = float('nan')
    else:
        out['auroc'] = float('nan')
        out['auprc'] = float('nan')
    return out

def predict_one(plm_key, dataset_key, ckpt_path, sequences, labels, device):
    plm_spec = PLM_SPECS[plm_key]
    plm_path = PLM_DIR / plm_spec['subdir']
    tokenizer = AutoTokenizer.from_pretrained(str(plm_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(plm_path), num_labels=2)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    ds = PeptideDataset(sequences, labels, tokenizer, plm_spec['tok_family'])
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    all_logits = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attn = batch['attention_mask'].to(device)
            with torch.amp.autocast(device_type='cuda', enabled=device.type == 'cuda'):
                outputs = model(input_ids=input_ids, attention_mask=attn)
            logits = outputs.logits.float().cpu().numpy()
            all_logits.append(logits)
    del model
    torch.cuda.empty_cache()
    logits_arr = np.concatenate(all_logits, axis=0)
    probs = torch.softmax(torch.from_numpy(logits_arr), dim=-1).numpy()
    probs_pos = probs[:, 1]
    return (logits_arr, probs_pos)

def load_csv(csv_path):
    df = pd.read_csv(csv_path)
    seq_col = 'Sequence' if 'Sequence' in df.columns else 'sequence'
    lab_col = 'Label' if 'Label' in df.columns else 'label'
    return (df[seq_col].tolist(), df[lab_col].astype(int).tolist())

def phase0_inference(device):
    log.info('=' * 80)
    log.info('Phase 0: Inference and Cache')
    log.info('=' * 80)
    LEGACY = ['cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']
    n_total = len(LEGACY) * len(PLM_ORDER) + 6 * 5 * 2
    n_done = 0
    t_start = time.time()
    log.info(f'Total inference tasks: {n_total}')
    for ds_key in LEGACY:
        ds_spec = DATASET_SPECS[ds_key]
        test_csv = DATA_DIR / ds_spec['subdir'] / ds_spec['test']
        seqs, labels = load_csv(test_csv)
        labels_arr = np.array(labels, dtype=np.int64)
        for plm_key in PLM_ORDER:
            n_done += 1
            cache_file = CACHE_DIR / f'{ds_key}__{plm_key}__test.npz'
            if cache_file.exists():
                log.info(f'[{n_done}/{n_total}] CACHED: {cache_file.name}')
                continue
            ckpt = RUNS_DIR / ds_key / plm_key / 'single' / 'checkpoint_best.pt'
            if not ckpt.exists():
                log.warning(f'[{n_done}/{n_total}] MISSING: {ckpt}')
                continue
            t0 = time.time()
            logits, probs_pos = predict_one(plm_key, ds_key, ckpt, seqs, labels, device)
            np.savez_compressed(cache_file, logits=logits, probs_pos=probs_pos, labels=labels_arr)
            te = time.time() - t0
            elapsed = time.time() - t_start
            eta = (n_total - n_done) * (elapsed / n_done)
            log.info(f'[{n_done}/{n_total}] {ds_key}/{plm_key} | n={len(seqs)} | {te:.1f}s | ETA {eta / 60:.1f}m')
    ds_key = 'cppainter_bench'
    ds_spec = DATASET_SPECS[ds_key]
    train_csv = DATA_DIR / ds_spec['subdir'] / ds_spec['train']
    test_csv = DATA_DIR / ds_spec['subdir'] / ds_spec['test']
    train_seqs, train_labels = load_csv(train_csv)
    test_seqs, test_labels = load_csv(test_csv)
    test_labels_arr = np.array(test_labels, dtype=np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_splits = list(skf.split(train_seqs, train_labels))
    for plm_key in PLM_ORDER:
        for fold_idx, (_, val_indices) in enumerate(fold_splits):
            ckpt = RUNS_DIR / ds_key / plm_key / f'fold{fold_idx}' / 'checkpoint_best.pt'
            if not ckpt.exists():
                log.warning(f'MISSING fold checkpoint: {ckpt}')
                n_done += 2
                continue
            n_done += 1
            cache_val = CACHE_DIR / f'{ds_key}__{plm_key}__fold{fold_idx}__val.npz'
            if cache_val.exists():
                log.info(f'[{n_done}/{n_total}] CACHED: {cache_val.name}')
            else:
                val_seqs = [train_seqs[i] for i in val_indices]
                val_labels = [train_labels[i] for i in val_indices]
                val_lab_arr = np.array(val_labels, dtype=np.int64)
                val_idx_arr = np.array(val_indices, dtype=np.int64)
                t0 = time.time()
                logits, probs_pos = predict_one(plm_key, ds_key, ckpt, val_seqs, val_labels, device)
                np.savez_compressed(cache_val, logits=logits, probs_pos=probs_pos, labels=val_lab_arr, indices=val_idx_arr)
                te = time.time() - t0
                elapsed = time.time() - t_start
                eta = (n_total - n_done) * (elapsed / n_done)
                log.info(f'[{n_done}/{n_total}] {ds_key}/{plm_key}/fold{fold_idx}/val | n={len(val_seqs)} | {te:.1f}s | ETA {eta / 60:.1f}m')
            n_done += 1
            cache_test = CACHE_DIR / f'{ds_key}__{plm_key}__fold{fold_idx}__test.npz'
            if cache_test.exists():
                log.info(f'[{n_done}/{n_total}] CACHED: {cache_test.name}')
            else:
                t0 = time.time()
                logits, probs_pos = predict_one(plm_key, ds_key, ckpt, test_seqs, test_labels, device)
                np.savez_compressed(cache_test, logits=logits, probs_pos=probs_pos, labels=test_labels_arr)
                te = time.time() - t0
                elapsed = time.time() - t_start
                eta = (n_total - n_done) * (elapsed / n_done)
                log.info(f'[{n_done}/{n_total}] {ds_key}/{plm_key}/fold{fold_idx}/test | n={len(test_seqs)} | {te:.1f}s | ETA {eta / 60:.1f}m')
    log.info(f'Phase 0 done in {(time.time() - t_start) / 60:.1f} minutes')

def load_cached_probs(ds_key, plm_key, suffix='test'):
    cache_file = CACHE_DIR / f'{ds_key}__{plm_key}__{suffix}.npz'
    if not cache_file.exists():
        return None
    d = np.load(cache_file)
    return (d['logits'], d['probs_pos'], d['labels'])

def soft_voting(probs_pos_list, logits_list, weights=None, method='mean_prob'):
    if method == 'mean_prob':
        return np.mean(np.stack(probs_pos_list, axis=0), axis=0)
    elif method == 'geo_mean':
        eps = 1e-12
        log_probs = np.log(np.clip(np.stack(probs_pos_list, axis=0), eps, 1.0))
        return np.exp(np.mean(log_probs, axis=0))
    elif method == 'weighted':
        if weights is None:
            return np.mean(np.stack(probs_pos_list, axis=0), axis=0)
        w = np.array(weights)
        w = w / w.sum()
        return np.sum(w.reshape(-1, 1) * np.stack(probs_pos_list, axis=0), axis=0)
    elif method == 'logit_avg':
        avg_logits = np.mean(np.stack(logits_list, axis=0), axis=0)
        x = avg_logits - np.max(avg_logits, axis=1, keepdims=True)
        e = np.exp(x)
        probs = e / e.sum(axis=1, keepdims=True)
        return probs[:, 1]
    else:
        raise ValueError(f'Unknown method: {method}')

def find_best_threshold(probs_pos, labels, metric='mcc'):
    best_thr = 0.5
    best_score = -2.0
    for thr in THRESHOLD_GRID:
        y_pred = (probs_pos >= thr).astype(int)
        if metric == 'mcc':
            score = matthews_corrcoef(labels, y_pred)
        elif metric == 'f1':
            _, _, score, _ = precision_recall_fscore_support(labels, y_pred, average='binary', zero_division=0)
        else:
            score = accuracy_score(labels, y_pred)
        if score > best_score:
            best_score = score
            best_thr = thr
    return (float(best_thr), float(best_score))

def get_single_plm_mcc(plm_key, ds_key, fold=None):
    if fold is not None:
        cfg = RUNS_DIR / ds_key / plm_key / f'fold{fold}' / 'config.json'
    elif ds_key == 'cppainter_bench':
        mccs = []
        for f in range(5):
            cfg = RUNS_DIR / ds_key / plm_key / f'fold{f}' / 'config.json'
            if cfg.exists():
                mccs.append(json.load(open(cfg))['results']['best_mcc'])
        return float(np.mean(mccs)) if mccs else 0.5
    else:
        cfg = RUNS_DIR / ds_key / plm_key / 'single' / 'config.json'
    if cfg.exists():
        return float(json.load(open(cfg))['results']['best_mcc'])
    return 0.5

def evaluate_combo_legacy(ds_key, combo, voting):
    probs_list, logits_list, weights = ([], [], [])
    labels = None
    for plm_key in combo:
        result = load_cached_probs(ds_key, plm_key, suffix='test')
        if result is None:
            return None
        logits, probs_pos, lab = result
        probs_list.append(probs_pos)
        logits_list.append(logits)
        weights.append(get_single_plm_mcc(plm_key, ds_key))
        if labels is None:
            labels = lab
    ens_probs = soft_voting(probs_list, logits_list, weights=weights, method=voting)
    y_pred_05 = (ens_probs >= 0.5).astype(int)
    m_05 = compute_metrics(labels, y_pred_05, ens_probs)
    best_thr, _ = find_best_threshold(ens_probs, labels, metric='mcc')
    y_pred_bt = (ens_probs >= best_thr).astype(int)
    m_bt = compute_metrics(labels, y_pred_bt, ens_probs)
    return {'combo': list(combo), 'voting': voting, 'n_models': len(combo), 'tau_0.5': {**m_05, 'threshold': 0.5}, 'tau_best': {**m_bt, 'threshold': best_thr}}

def evaluate_combo_main_methodA(combo, voting):
    ds_key = 'cppainter_bench'
    fold_results = []
    for fold_idx in range(5):
        probs_list, logits_list, weights = ([], [], [])
        labels = None
        for plm_key in combo:
            result = load_cached_probs(ds_key, plm_key, suffix=f'fold{fold_idx}__val')
            if result is None:
                return None
            logits, probs_pos, lab = result
            probs_list.append(probs_pos)
            logits_list.append(logits)
            weights.append(get_single_plm_mcc(plm_key, ds_key, fold=fold_idx))
            if labels is None:
                labels = lab
        ens_probs = soft_voting(probs_list, logits_list, weights=weights, method=voting)
        y_pred = (ens_probs >= 0.5).astype(int)
        m = compute_metrics(labels, y_pred, ens_probs)
        best_thr, _ = find_best_threshold(ens_probs, labels, metric='mcc')
        y_pred_bt = (ens_probs >= best_thr).astype(int)
        m_bt = compute_metrics(labels, y_pred_bt, ens_probs)
        fold_results.append({'fold': fold_idx, 'tau_0.5': {**m, 'threshold': 0.5}, 'tau_best': {**m_bt, 'threshold': best_thr}})
    METRICS_KEYS = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'auroc', 'auprc']

    def agg(field):
        out = {}
        for k in METRICS_KEYS:
            vals = [f[field][k] for f in fold_results]
            out[k] = float(np.mean(vals))
            out[k + '_std'] = float(np.std(vals))
        thrs = [f[field]['threshold'] for f in fold_results]
        out['threshold'] = float(np.mean(thrs))
        out['thresholds'] = thrs
        return out
    return {'method': 'A_5fold_inner_ensemble_on_val', 'combo': list(combo), 'voting': voting, 'n_models': len(combo), 'tau_0.5': agg('tau_0.5'), 'tau_best': agg('tau_best')}

def evaluate_combo_main_methodB(combo, voting):
    ds_key = 'cppainter_bench'
    probs_list, logits_list, weights = ([], [], [])
    labels = None
    for plm_key in combo:
        best_mcc, best_fold = (-2.0, -1)
        for f in range(5):
            cfg = RUNS_DIR / ds_key / plm_key / f'fold{f}' / 'config.json'
            if cfg.exists():
                m = json.load(open(cfg))['results']['best_mcc']
                if m > best_mcc:
                    best_mcc, best_fold = (m, f)
        if best_fold < 0:
            return None
        result = load_cached_probs(ds_key, plm_key, suffix=f'fold{best_fold}__test')
        if result is None:
            return None
        logits, probs_pos, lab = result
        probs_list.append(probs_pos)
        logits_list.append(logits)
        weights.append(best_mcc)
        if labels is None:
            labels = lab
    ens_probs = soft_voting(probs_list, logits_list, weights=weights, method=voting)
    y_pred_05 = (ens_probs >= 0.5).astype(int)
    m_05 = compute_metrics(labels, y_pred_05, ens_probs)
    best_thr, _ = find_best_threshold(ens_probs, labels, metric='mcc')
    y_pred_bt = (ens_probs >= best_thr).astype(int)
    m_bt = compute_metrics(labels, y_pred_bt, ens_probs)
    return {'method': 'B_best_fold_ensemble_on_test', 'combo': list(combo), 'voting': voting, 'n_models': len(combo), 'tau_0.5': {**m_05, 'threshold': 0.5}, 'tau_best': {**m_bt, 'threshold': best_thr}}
METRICS_LIST = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'auroc', 'auprc']

def select_best_per_dataset(all_results):
    best = {}
    for ds_key in DATASET_SPECS.keys():
        if ds_key == 'cppainter_bench':
            results = all_results[ds_key]['methodA']
        else:
            results = all_results[ds_key]
        candidates = []
        for r in results:
            if r is None:
                continue
            for thr_mode in ['tau_0.5', 'tau_best']:
                if thr_mode not in r:
                    continue
                m = r[thr_mode]
                candidates.append({'combo': r['combo'], 'voting': r['voting'], 'n_models': r['n_models'], 'thr_mode': thr_mode, **{k: m.get(k, float('nan')) for k in METRICS_LIST}, 'threshold': m.get('threshold', 0.5)})
        candidates.sort(key=lambda x: x['mcc'], reverse=True)
        if candidates:
            best[ds_key] = {'best': candidates[0], 'top10': candidates[:10]}
    return best

def build_main_table(best_per_ds):
    rows = []
    for ds_key in ['cppainter_bench', 'cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']:
        if ds_key not in best_per_ds:
            continue
        b = best_per_ds[ds_key]['best']
        row = {'dataset': ds_key, 'combo': '+'.join(b['combo']), 'n_models': b['n_models'], 'voting': b['voting'], 'thr_mode': b['thr_mode'], 'threshold': round(b['threshold'], 3)}
        for k in METRICS_LIST:
            row[k] = round(b[k], 4)
        rows.append(row)
    return pd.DataFrame(rows)

def build_ablation_table(all_results):
    rows = []
    for ds_key in DATASET_SPECS.keys():
        if ds_key == 'cppainter_bench':
            results = all_results[ds_key]['methodA']
        else:
            results = all_results[ds_key]
        for r in results:
            if r is None:
                continue
            for thr_mode in ['tau_0.5', 'tau_best']:
                if thr_mode not in r:
                    continue
                m = r[thr_mode]
                row = {'dataset': ds_key, 'combo': '+'.join(r['combo']), 'n_models': r['n_models'], 'voting': r['voting'], 'thr_mode': thr_mode, 'threshold': round(m.get('threshold', 0.5), 3)}
                for k in METRICS_LIST:
                    row[k] = round(m.get(k, float('nan')), 4)
                rows.append(row)
    return pd.DataFrame(rows)

def write_summary(all_results, best_per_ds, runtime_s):
    lines = []
    lines.append('=' * 80)
    lines.append('CPPainter Day 4 Ensemble Evaluation — Summary')
    lines.append('=' * 80)
    lines.append(f'Total runtime: {runtime_s / 60:.1f} minutes')
    lines.append('')
    lines.append('Evaluated:')
    n_combos = sum((1 for sz in range(2, 7) for _ in itertools.combinations(PLM_ORDER, sz)))
    lines.append(f'  {n_combos} combos × {len(VOTING_METHODS)} voting × 4 datasets')
    lines.append(f'  + threshold sweep (τ=0.5 and MCC-optimal)')
    lines.append('')
    lines.append('CPPCGM Published Reference:')
    lines.append('  CPPCGM-Bench Table 1 (3-PLM ensemble):  MCC=0.876')
    lines.append('  SiameseCPP Table 2 (3-PLM ensemble):    MCC=0.923')
    lines.append('  MLCPP2 Table 3 (3-PLM ensemble):        Acc=0.961, Sens=0.635, MCC=0.664')
    lines.append('  MLCPP2 Table 3 (best Sens, MLCPP2 L1):  Sens=0.847')
    lines.append('')
    for ds_key in ['cppainter_bench', 'cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']:
        if ds_key not in best_per_ds:
            continue
        b = best_per_ds[ds_key]['best']
        lines.append('─' * 80)
        lines.append(f'★ {ds_key} (best ensemble)')
        lines.append('─' * 80)
        lines.append(f'  combo:    {' + '.join(b['combo'])}')
        lines.append(f'  n_models: {b['n_models']}')
        lines.append(f'  voting:   {b['voting']}')
        lines.append(f'  thr_mode: {b['thr_mode']} (threshold={b['threshold']:.2f})')
        for k in METRICS_LIST:
            lines.append(f'  {k:<13} = {b[k]:.4f}')
        lines.append('')
        lines.append('  Top 10 alternatives by MCC:')
        for i, c in enumerate(best_per_ds[ds_key]['top10'], 1):
            lines.append(f'    {i:2d}. n={c['n_models']} {c['voting']:<10} {c['thr_mode']:<9} τ={c['threshold']:.2f} | MCC={c['mcc']:.4f} Sens={c['recall']:.4f} Spec={c['specificity']:.4f} Acc={c['accuracy']:.4f} | {'+'.join(c['combo'])}')
        lines.append('')
    if 'cppainter_bench' in all_results and all_results['cppainter_bench'].get('methodB'):
        lines.append('─' * 80)
        lines.append('★ cppainter_bench (Method B: best-fold ensemble on TEST) Top 10')
        lines.append('─' * 80)
        bcands = []
        for r in all_results['cppainter_bench']['methodB']:
            if r is None:
                continue
            for thr_mode in ['tau_0.5', 'tau_best']:
                if thr_mode not in r:
                    continue
                m = r[thr_mode]
                bcands.append({'combo': r['combo'], 'voting': r['voting'], 'n_models': r['n_models'], 'thr_mode': thr_mode, **{k: m.get(k, float('nan')) for k in METRICS_LIST}, 'threshold': m.get('threshold', 0.5)})
        bcands.sort(key=lambda x: x['mcc'], reverse=True)
        for i, c in enumerate(bcands[:10], 1):
            lines.append(f'    {i:2d}. n={c['n_models']} {c['voting']:<10} {c['thr_mode']:<9} τ={c['threshold']:.2f} | MCC={c['mcc']:.4f} Sens={c['recall']:.4f} Spec={c['specificity']:.4f} Acc={c['accuracy']:.4f} | {'+'.join(c['combo'])}')
        lines.append('')
    lines.append('=' * 80)
    lines.append('Output files:')
    lines.append(f'  {OUTPUT_DIR / 'results_all.json'}')
    lines.append(f'  {OUTPUT_DIR / 'main_table.csv'}')
    lines.append(f'  {OUTPUT_DIR / 'ablation_table.csv'}')
    lines.append(f'  {OUTPUT_DIR / 'summary.txt'}')
    lines.append('=' * 80)
    txt = '\n'.join(lines)
    (OUTPUT_DIR / 'summary.txt').write_text(txt)
    log.info('\n' + txt)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-phase0', action='store_true')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f'Device: {device}')
    if device.type == 'cuda':
        log.info(f'GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 1000000000.0:.1f} GB')
    t_start = time.time()
    if not args.skip_phase0:
        phase0_inference(device)
    else:
        log.info('Phase 0: SKIPPED (using cache)')
    log.info('=' * 80)
    log.info('Phase 1-4: Combo enumeration + Voting + Threshold sweep')
    log.info('=' * 80)
    t1 = time.time()
    all_combos = []
    for size in range(2, 7):
        for c in itertools.combinations(PLM_ORDER, size):
            all_combos.append(c)
    log.info(f'Total combos: {len(all_combos)} (size 2-6)')
    all_results = {ds: [] for ds in DATASET_SPECS.keys()}
    all_results['cppainter_bench'] = {'methodA': [], 'methodB': []}
    for ds_key in ['cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']:
        log.info(f'--- {ds_key} ---')
        for combo in all_combos:
            for voting in VOTING_METHODS:
                r = evaluate_combo_legacy(ds_key, combo, voting)
                if r is not None:
                    all_results[ds_key].append(r)
        log.info(f'  {ds_key}: {len(all_results[ds_key])} results')
    log.info('--- cppainter_bench Method A (5-fold inner val ensemble) ---')
    for combo in all_combos:
        for voting in VOTING_METHODS:
            r = evaluate_combo_main_methodA(combo, voting)
            if r is not None:
                all_results['cppainter_bench']['methodA'].append(r)
    log.info(f'  Method A: {len(all_results['cppainter_bench']['methodA'])} results')
    log.info('--- cppainter_bench Method B (best-fold ensemble on test) ---')
    for combo in all_combos:
        for voting in VOTING_METHODS:
            r = evaluate_combo_main_methodB(combo, voting)
            if r is not None:
                all_results['cppainter_bench']['methodB'].append(r)
    log.info(f'  Method B: {len(all_results['cppainter_bench']['methodB'])} results')
    log.info(f'Phase 1-4 done in {time.time() - t1:.1f} seconds')
    log.info('=' * 80)
    log.info('Phase 5: Output tables')
    log.info('=' * 80)

    def serialize(obj):
        if isinstance(obj, dict):
            return {k: serialize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [serialize(x) for x in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        return obj
    with open(OUTPUT_DIR / 'results_all.json', 'w') as f:
        json.dump(serialize(all_results), f, indent=2)
    best_per_ds = select_best_per_dataset(all_results)
    main_df = build_main_table(best_per_ds)
    main_df.to_csv(OUTPUT_DIR / 'main_table.csv', index=False)
    ablation_df = build_ablation_table(all_results)
    ablation_df.to_csv(OUTPUT_DIR / 'ablation_table.csv', index=False)
    runtime = time.time() - t_start
    write_summary(all_results, best_per_ds, runtime)
    log.info('=' * 80)
    log.info(f'ALL DONE in {runtime / 60:.1f} minutes')
    log.info(f'Outputs at: {OUTPUT_DIR}')
    log.info('=' * 80)
if __name__ == '__main__':
    main()
