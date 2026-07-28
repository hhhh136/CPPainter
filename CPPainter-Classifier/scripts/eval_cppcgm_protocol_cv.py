import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score, average_precision_score
PROJECT = Path('.')
PLM_DIR = PROJECT / 'data' / 'external' / 'hf_models'
DATA_DIR = PROJECT / 'CPPainter-Classifier' / 'data'
RUNS_DIR = PROJECT / 'CPPainter-Classifier' / 'runs' / 'cppcgm_cv_protocol_on_cppainter_bench'
OUT_DIR = PROJECT / 'CPPainter-Classifier' / 'day4_outputs'
PLM_SPECS = {'protbert': {'subdir': 'Rostlab__prot_bert', 'tok_family': 'bert', 'label': 'ProtBert'}, 'protbert_bfd': {'subdir': 'Rostlab__prot_bert_bfd', 'tok_family': 'bert', 'label': 'ProtBert-BFD'}, 'protelectra_bfd': {'subdir': 'Rostlab__prot_electra_discriminator_bfd', 'tok_family': 'bert', 'label': 'ProtElectra-BFD'}}
MAX_LEN = 70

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
        return {'input_ids': enc['input_ids'].squeeze(0), 'attention_mask': enc['attention_mask'].squeeze(0)}

def predict(plm_key, ckpt_path, seqs, device):
    spec = PLM_SPECS[plm_key]
    plm_path = PLM_DIR / spec['subdir']
    tok = AutoTokenizer.from_pretrained(str(plm_path), do_lower_case=False)
    model = AutoModelForSequenceClassification.from_pretrained(str(plm_path), num_labels=2)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    ds = PeptideDataset(seqs, [0] * len(seqs), tok, spec['tok_family'])
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    all_logits = []
    with torch.no_grad():
        for batch in loader:
            ids = batch['input_ids'].to(device)
            attn = batch['attention_mask'].to(device)
            with torch.amp.autocast(device_type='cuda', enabled=device.type == 'cuda'):
                out = model(input_ids=ids, attention_mask=attn)
            all_logits.append(out.logits.float().cpu().numpy())
    del model
    torch.cuda.empty_cache()
    logits = np.concatenate(all_logits, axis=0)
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()[:, 1]
    preds = (logits[:, 1] > logits[:, 0]).astype(int)
    return (logits, probs, preds)

def compute_metrics(y_true, y_pred, y_prob_pos):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    tn = sum((1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0))
    fp = sum((1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1))
    spec = tn / (tn + fp) if tn + fp > 0 else 0.0
    out = {'accuracy': float(acc), 'precision': float(p), 'recall': float(r), 'specificity': float(spec), 'f1': float(f1), 'mcc': float(mcc)}
    try:
        out['auroc'] = float(roc_auc_score(y_true, y_prob_pos))
        out['auprc'] = float(average_precision_score(y_true, y_prob_pos))
    except Exception:
        out['auroc'] = float('nan')
        out['auprc'] = float('nan')
    return out

def main():
    print('=' * 80)
    print('CPPCGM CPPSet1 Protocol Evaluation (5-fold CV) on CPPainter-Bench-test')
    print('=' * 80)
    print()
    test_csv = DATA_DIR / 'cppainter_bench' / 'CPPainter-Bench-test.csv'
    df = pd.read_csv(test_csv)
    seq_col = 'Sequence' if 'Sequence' in df.columns else 'sequence'
    lab_col = 'Label' if 'Label' in df.columns else 'label'
    seqs = df[seq_col].tolist()
    labels = np.array(df[lab_col].astype(int).tolist())
    print(f'External test set: n={len(seqs)} ({(labels == 1).sum()} pos + {(labels == 0).sum()} neg)')
    print()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print()
    print('─' * 80)
    print('Step 1: Reading per-fold inner-val MCC for each PLM')
    print('─' * 80)
    per_plm_fold_info = {}
    for plm_key in ['protbert', 'protbert_bfd', 'protelectra_bfd']:
        fold_mccs = {}
        for fold in range(5):
            cfg_path = RUNS_DIR / plm_key / f'fold{fold}' / 'config.json'
            if not cfg_path.exists():
                print(f'  ERROR: {cfg_path} not found')
                sys.exit(1)
            cfg = json.load(open(cfg_path))
            mcc = cfg['results']['final_metrics']['mcc']
            fold_mccs[fold] = mcc
        best_fold = max(fold_mccs, key=fold_mccs.get)
        per_plm_fold_info[plm_key] = {'fold_mccs': fold_mccs, 'best_fold': best_fold, 'best_mcc': fold_mccs[best_fold]}
        print(f'  {plm_key}:')
        for f, m in fold_mccs.items():
            marker = ' ★ best' if f == best_fold else ''
            print(f'    fold{f}: inner-val MCC = {m:.4f}{marker}')
    print()
    print('─' * 80)
    print('Step 2: Predict on external CPPainter-Bench-test (1100) using best-fold ckpt')
    print('─' * 80)
    per_plm_test_results = {}
    all_preds = []
    all_probs = []
    for plm_key, info in per_plm_fold_info.items():
        best_fold = info['best_fold']
        ckpt = RUNS_DIR / plm_key / f'fold{best_fold}' / 'checkpoint_last.pt'
        if not ckpt.exists():
            print(f'  ERROR: {ckpt} not found')
            sys.exit(1)
        print(f'  Predicting with {plm_key} (best fold = fold{best_fold})...')
        _, probs, preds = predict(plm_key, ckpt, seqs, device)
        all_preds.append(preds)
        all_probs.append(probs)
        m = compute_metrics(labels, preds, probs)
        per_plm_test_results[plm_key] = {'best_fold': best_fold, 'test_metrics': m}
        print(f'    External test: Acc={m['accuracy']:.4f}, Sens={m['recall']:.4f}, Spec={m['specificity']:.4f}, MCC={m['mcc']:.4f}')
    print()
    vote_sum = np.sum(np.stack(all_preds, axis=0), axis=0)
    hard_pred = (vote_sum >= 2).astype(int)
    mean_prob = np.mean(np.stack(all_probs, axis=0), axis=0)
    hard_metrics = compute_metrics(labels, hard_pred, mean_prob)
    soft_pred = (mean_prob >= 0.5).astype(int)
    soft_metrics = compute_metrics(labels, soft_pred, mean_prob)
    print()
    print('=' * 80)
    print('Final Results — CPPCGM CPPSet1 Protocol Replication on CPPainter-Bench')
    print('=' * 80)
    print()
    print('Per-PLM (best-fold ckpt on external test):')
    print(f'  {'PLM':<22} | {'fold':<5} | {'Acc':<7} | {'Sens':<7} | {'Spec':<7} | {'MCC':<7} | {'AUROC':<7}')
    print(f'  {'-' * 22}-+-{'-' * 5}-+-{'-' * 7}-+-{'-' * 7}-+-{'-' * 7}-+-{'-' * 7}-+-{'-' * 7}')
    for plm_key, r in per_plm_test_results.items():
        m = r['test_metrics']
        print(f'  {plm_key:<22} | fold{r['best_fold']} | {m['accuracy']:.4f} | {m['recall']:.4f} | {m['specificity']:.4f} | {m['mcc']:.4f} | {m['auroc']:.4f}')
    print()
    print('CPPCGM Hard Voting (>=2/3 votes):')
    print(f'  Acc={hard_metrics['accuracy']:.4f} Sens={hard_metrics['recall']:.4f} Spec={hard_metrics['specificity']:.4f} MCC={hard_metrics['mcc']:.4f} AUROC={hard_metrics['auroc']:.4f}')
    print()
    print('CPPCGM Soft Voting (mean prob, τ=0.5):')
    print(f'  Acc={soft_metrics['accuracy']:.4f} Sens={soft_metrics['recall']:.4f} Spec={soft_metrics['specificity']:.4f} MCC={soft_metrics['mcc']:.4f} AUROC={soft_metrics['auroc']:.4f}')
    print()
    print('=' * 80)
    print('Reference (CPPainter best 5-PLM ensemble): Acc=0.9732 Sens=0.9736 Spec=0.9727 MCC=0.9467')
    print(f'Gain of our model over CPPCGM CV hard voting: MCC +{0.9467 - hard_metrics['mcc']:+.4f}')
    print('=' * 80)
    output = {'dataset': 'cppainter_bench-test', 'n_test': int(len(seqs)), 'n_pos': int((labels == 1).sum()), 'n_neg': int((labels == 0).sum()), 'protocol': 'CPPCGM CPPSet1 original: 5-fold CV + lr=1e-4 + last_epoch + select best inner-val MCC fold + 3-PLM hard voting on external test', 'per_plm_fold_traces': {k: {'fold_mccs': v['fold_mccs'], 'best_fold': v['best_fold'], 'best_inner_val_mcc': v['best_mcc']} for k, v in per_plm_fold_info.items()}, 'per_plm_test_metrics': {k: {'best_fold': v['best_fold'], **v['test_metrics']} for k, v in per_plm_test_results.items()}, 'hard_voting': hard_metrics, 'soft_voting_tau_0.5': soft_metrics}
    out_file = OUT_DIR / 'cppcgm_cv_protocol_results.json'
    with open(out_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f'\nSaved: {out_file}')
if __name__ == '__main__':
    main()
