import argparse
import itertools
import json
import logging
import sys
import time
from pathlib import Path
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
CPPCGM_FULL_CSV = DATA_DIR / 'cppcgm_bench' / 'CPPCGM-Bench.csv'
PLMS = ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd']
PLM_SPECS = {'esm2_t6': {'subdir': 'esm2_t6_8M_UR50D', 'tok_family': 'esm'}, 'esm2_t12': {'subdir': 'esm2_t12_35M_UR50D', 'tok_family': 'esm'}, 'esm2_t30': {'subdir': 'esm2_t30_150M_UR50D', 'tok_family': 'esm'}, 'protbert': {'subdir': 'Rostlab__prot_bert', 'tok_family': 'bert'}, 'protbert_bfd': {'subdir': 'Rostlab__prot_bert_bfd', 'tok_family': 'bert'}}
VOTING_METHODS = ['mean_prob', 'geo_mean', 'weighted', 'logit_avg']
MAX_LEN = 70
METRICS_LIST = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'auroc', 'auprc']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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
    raise ValueError(f'Unknown method: {method}')

def find_best_threshold(probs_pos, labels, metric='mcc'):
    best_thr, best_score = (0.5, -2.0)
    for thr in [round(0.05 * i, 2) for i in range(1, 20)]:
        y_pred = (probs_pos >= thr).astype(int)
        m = compute_metrics(labels, y_pred, probs_pos)
        score = m['mcc']
        if score > best_score:
            best_score, best_thr = (score, thr)
    return (best_thr, best_score)

class SeqDataset(Dataset):

    def __init__(self, seqs, labels, tokenizer, tok_family, max_length=MAX_LEN):
        self.seqs = seqs
        self.labels = labels
        self.tokenizer = tokenizer
        self.tok_family = tok_family
        self.max_length = max_length

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx]
        if self.tok_family == 'bert':
            seq = ' '.join(list(seq))
        enc = self.tokenizer(seq, return_tensors='pt', padding='max_length', truncation=True, max_length=self.max_length)
        return ({k: v.squeeze(0) for k, v in enc.items()}, torch.tensor(self.labels[idx], dtype=torch.long))

@torch.no_grad()
def infer_one_ckpt(ckpt_path, plm_spec, seqs, labels):
    plm_path = PLM_DIR / plm_spec['subdir']
    tok = AutoTokenizer.from_pretrained(str(plm_path), do_lower_case=False, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(plm_path), num_labels=2, local_files_only=True)
    state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    ds = SeqDataset(seqs, labels, tok, plm_spec['tok_family'])
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    all_logits, all_labels = ([], [])
    for batch_in, batch_lab in loader:
        batch_in = {k: v.to(DEVICE) for k, v in batch_in.items()}
        out = model(**batch_in)
        all_logits.append(out.logits.cpu().numpy())
        all_labels.append(batch_lab.numpy())
    logits = np.concatenate(all_logits, axis=0)
    x = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(x)
    probs = e / e.sum(axis=1, keepdims=True)
    probs_pos = probs[:, 1]
    labels_arr = np.concatenate(all_labels, axis=0)
    del model
    torch.cuda.empty_cache()
    return (logits, probs_pos, labels_arr)

def phase0_inference(seed, cache_dir, runs_dir, log):
    cache_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CPPCGM_FULL_CSV)
    all_seqs = df['Sequence'].tolist()
    all_labels = df['Label'].tolist()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_splits = list(skf.split(all_seqs, all_labels))
    n_done, n_total = (0, len(PLMS) * 5)
    t0 = time.time()
    for plm_key in PLMS:
        plm_spec = PLM_SPECS[plm_key]
        for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
            n_done += 1
            cache_file = cache_dir / f'cppcgm_bench_cv__{plm_key}__fold{fold_idx}__val.npz'
            if cache_file.exists():
                log.info(f'[{n_done}/{n_total}] CACHED: {cache_file.name}')
                continue
            ckpt = runs_dir / plm_key / f'fold{fold_idx}' / 'checkpoint_best.pt'
            if not ckpt.exists():
                log.warning(f'MISSING ckpt: {ckpt}')
                continue
            val_seqs = [all_seqs[i] for i in val_idx]
            val_labels = [all_labels[i] for i in val_idx]
            logits, probs_pos, labels_arr = infer_one_ckpt(ckpt, plm_spec, val_seqs, val_labels)
            np.savez_compressed(cache_file, logits=logits, probs_pos=probs_pos, labels=labels_arr)
            log.info(f'[{n_done}/{n_total}] {plm_key}/fold{fold_idx} | n={len(val_labels)} | saved')
    log.info(f'Phase 0 完成 ({time.time() - t0:.1f}s)')

def load_cached(cache_dir, plm_key, fold):
    cache_file = cache_dir / f'cppcgm_bench_cv__{plm_key}__fold{fold}__val.npz'
    if not cache_file.exists():
        return None
    d = np.load(cache_file)
    return (d['logits'], d['probs_pos'], d['labels'])

def get_plm_best_mcc(runs_dir, plm_key, fold):
    cfg = runs_dir / plm_key / f'fold{fold}' / 'config.json'
    if cfg.exists():
        try:
            return float(json.load(open(cfg))['results']['best_mcc'])
        except Exception:
            return 0.5
    return 0.5

def evaluate_combo(combo, voting, cache_dir, runs_dir):
    fold_results = []
    for fold_idx in range(5):
        probs_list, logits_list, weights = ([], [], [])
        labels = None
        for plm_key in combo:
            r = load_cached(cache_dir, plm_key, fold_idx)
            if r is None:
                return None
            logits, probs_pos, lab = r
            probs_list.append(probs_pos)
            logits_list.append(logits)
            weights.append(get_plm_best_mcc(runs_dir, plm_key, fold_idx))
            if labels is None:
                labels = lab
        ens_probs = soft_voting(probs_list, logits_list, weights=weights, method=voting)
        y_pred = (ens_probs >= 0.5).astype(int)
        m = compute_metrics(labels, y_pred, ens_probs)
        best_thr, _ = find_best_threshold(ens_probs, labels)
        y_pred_bt = (ens_probs >= best_thr).astype(int)
        m_bt = compute_metrics(labels, y_pred_bt, ens_probs)
        fold_results.append({'fold': fold_idx, 'tau_0.5': {**m, 'threshold': 0.5}, 'tau_best': {**m_bt, 'threshold': best_thr}})

    def agg(field):
        out = {}
        for k in METRICS_LIST:
            vals = [f[field][k] for f in fold_results]
            out[k] = float(np.mean(vals))
            out[k + '_std'] = float(np.std(vals))
        thrs = [f[field]['threshold'] for f in fold_results]
        out['threshold'] = float(np.mean(thrs))
        out['thresholds'] = thrs
        return out
    return {'method': 'A_5fold_cv_on_cppcgm_bench', 'combo': list(combo), 'voting': voting, 'n_models': len(combo), 'tau_0.5': agg('tau_0.5'), 'tau_best': agg('tau_best')}

def build_ablation_table(all_results):
    rows = []
    for r in all_results:
        if r is None:
            continue
        for thr_mode in ['tau_0.5', 'tau_best']:
            if thr_mode not in r:
                continue
            m = r[thr_mode]
            row = {'dataset': 'cppcgm_bench_cv', 'combo': '+'.join(r['combo']), 'n_models': r['n_models'], 'voting': r['voting'], 'thr_mode': thr_mode, 'threshold': round(m.get('threshold', 0.5), 3)}
            for k in METRICS_LIST:
                row[k] = round(m.get(k, float('nan')), 4)
                row[k + '_std'] = round(m.get(k + '_std', 0.0), 4)
            rows.append(row)
    return pd.DataFrame(rows)

def write_summary(seed, all_results, out_path):
    PLM5 = sorted(['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd'])
    lines = [f'CPPCGM-Bench 5-fold CV Ensemble Evaluation (seed={seed})', '=' * 70, '', 'CPPCGM Published Reference (Table 1):', '  CPPCGM (3-PLM ensemble): MCC=0.878', '', '5-PLM MAIN (esm2_t6+esm2_t12+esm2_t30+protbert+protbert_bfd):', '']
    for r in all_results:
        if r is None:
            continue
        if sorted(r['combo']) == PLM5 and r['voting'] == 'weighted':
            for thr_mode in ['tau_0.5', 'tau_best']:
                if thr_mode not in r:
                    continue
                m = r[thr_mode]
                lines.append(f'  {thr_mode}:')
                for k in METRICS_LIST:
                    lines.append(f'    {k:12s} = {m.get(k, float('nan')):.4f} ± {m.get(k + '_std', 0.0):.4f}')
                lines.append(f'    threshold    = {m.get('threshold', 0.5):.3f}')
                lines.append('')
    lines.append('=' * 70)
    lines.append('Top 10 combinations (by MCC, tau_0.5, weighted voting)')
    lines.append('=' * 70)
    cands = []
    for r in all_results:
        if r is None or r['voting'] != 'weighted':
            continue
        m = r.get('tau_0.5')
        if m is None:
            continue
        cands.append((r['n_models'], '+'.join(r['combo']), m['mcc'], m['mcc_std'], m['auroc'], m['auprc']))
    cands.sort(key=lambda x: -x[2])
    lines.append(f'{'Sz':>3} {'Combo':40s} {'MCC':>10} {'AUROC':>8} {'AUPRC':>8}')
    for n, c, mcc, std, au, ap in cands[:10]:
        lines.append(f'{n:>3} {c:40s} {mcc:.4f}±{std:.4f}  {au:.4f}  {ap:.4f}')
    out_path.write_text('\n'.join(lines))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True, choices=[42, 3407])
    parser.add_argument('--skip-phase0', action='store_true', help='跳过推理阶段(重用缓存)')
    args = parser.parse_args()
    seed = args.seed
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = OUTPUT_DIR / f'predictions_cache_cppcgm_cv_seed{seed}'
    runs_dir = RUNS_DIR / f'cppcgm_bench_cv_seed{seed}'
    log_file = OUTPUT_DIR / f'ensemble_eval_cppcgm_cv_seed{seed}.log'
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-7s | %(message)s', datefmt='%H:%M:%S', handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode='w')])
    log = logging.getLogger(__name__)
    log.info('=' * 70)
    log.info(f'CPPCGM-Bench 5-fold CV Ensemble Eval (seed={seed})')
    log.info('=' * 70)
    log.info(f'runs_dir:  {runs_dir}')
    log.info(f'cache_dir: {cache_dir}')
    log.info(f'output:    {OUTPUT_DIR}/results_cppcgm_cv_seed{seed}.json')
    if not args.skip_phase0:
        log.info('--- Phase 0: inference + cache ---')
        phase0_inference(seed, cache_dir, runs_dir, log)
    else:
        log.info('--- Phase 0 SKIPPED (reusing cache) ---')
    log.info('--- Phase 1-4: Ensemble evaluation ---')
    t1 = time.time()
    all_combos = []
    for k in range(2, 6):
        for c in itertools.combinations(PLMS, k):
            all_combos.append(c)
    log.info(f'Total combos: {len(all_combos)} (C(5,2)+C(5,3)+C(5,4)+C(5,5)=10+10+5+1=26)')
    all_results = []
    n_done = 0
    n_total = len(all_combos) * len(VOTING_METHODS)
    for combo in all_combos:
        for voting in VOTING_METHODS:
            r = evaluate_combo(combo, voting, cache_dir=cache_dir, runs_dir=runs_dir)
            if r is not None:
                all_results.append(r)
            n_done += 1
            if n_done % 20 == 0:
                log.info(f'  progress: {n_done}/{n_total}')
    log.info(f'Phase 1-4 完成 ({time.time() - t1:.1f}s),共 {len(all_results)} results')
    log.info('--- Phase 5: Output ---')
    json_path = OUTPUT_DIR / f'results_cppcgm_cv_seed{seed}.json'
    with open(json_path, 'w') as f:
        json.dump({'seed': seed, 'protocol': '5-fold CV on full CPPCGM-Bench (2300 seqs), aligned with CPPCGM SI', 'n_combos': len(all_combos), 'voting_methods': VOTING_METHODS, 'results': all_results}, f, indent=2)
    log.info(f'✓ JSON: {json_path}')
    df = build_ablation_table(all_results)
    csv_path = OUTPUT_DIR / f'ablation_table_cppcgm_cv_seed{seed}.csv'
    df.to_csv(csv_path, index=False)
    log.info(f'✓ CSV ({len(df)} rows): {csv_path}')
    summary_path = OUTPUT_DIR / f'summary_cppcgm_cv_seed{seed}.txt'
    write_summary(seed, all_results, summary_path)
    log.info(f'✓ Summary: {summary_path}')
    log.info('=' * 70)
    log.info('All done.')
    log.info('=' * 70)
if __name__ == '__main__':
    main()
