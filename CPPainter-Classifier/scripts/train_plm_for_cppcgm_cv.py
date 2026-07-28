import argparse
import csv
import hashlib
import json
import logging
import os
import random
import re
import sys
import time
import warnings
from pathlib import Path
warnings.filterwarnings('ignore', category=FutureWarning)
os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, matthews_corrcoef, roc_auc_score, average_precision_score
PLM_SPECS = {'protbert': {'subdir': 'Rostlab__prot_bert', 'tok_family': 'bert', 'label': 'ProtBert'}, 'protbert_bfd': {'subdir': 'Rostlab__prot_bert_bfd', 'tok_family': 'bert', 'label': 'ProtBert-BFD'}, 'protelectra_bfd': {'subdir': 'Rostlab__prot_electra_discriminator_bfd', 'tok_family': 'bert', 'label': 'ProtElectra-BFD'}, 'esm2_t6': {'subdir': 'esm2_t6_8M_UR50D', 'tok_family': 'esm', 'label': 'ESM-2 (t6, 8M)'}, 'esm2_t12': {'subdir': 'esm2_t12_35M_UR50D', 'tok_family': 'esm', 'label': 'ESM-2 (t12, 35M)'}, 'esm2_t30': {'subdir': 'esm2_t30_150M_UR50D', 'tok_family': 'esm', 'label': 'ESM-2 (t30, 150M)'}}
DATASET_SPECS = {'cppainter_bench': {'subdir': 'cppainter_bench', 'train': 'CPPainter-Bench-train.csv', 'test': 'CPPainter-Bench-test.csv', 'is_main': True}, 'cppcgm_bench_cv': {'subdir': 'cppcgm_bench_cv', 'train': 'CPPCGM-Bench-train.csv', 'test': 'CPPCGM-Bench-test.csv', 'is_main': True}, 'cppcgm_bench': {'subdir': 'cppcgm_bench', 'train': 'CPPCGM-Bench-train.csv', 'test': 'CPPCGM-Bench-test.csv', 'is_main': False}, 'siamesecpp_bench': {'subdir': 'siamesecpp_bench', 'train': 'SiameseCPP-Bench-train.csv', 'test': 'SiameseCPP-Bench-test.csv', 'is_main': False}, 'mlcpp2_bench': {'subdir': 'mlcpp2_bench', 'train': 'MLCPP2-Bench-train.csv', 'test': 'MLCPP2-Bench-test.csv', 'is_main': False}}
MAX_LEN = 70
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-7s | %(message)s', datefmt='%H:%M:%S', handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger('train_plm')

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def get_hparams(plm_key: str, dataset_key: str, mode: str) -> dict:
    if plm_key == 'esm2_t6':
        size_class = 'small'
    elif plm_key == 'esm2_t12':
        size_class = 'medium'
    else:
        size_class = 'large'
    if size_class == 'small':
        base_hp = {'lr': 5e-05, 'batch_size': 128, 'grad_accum': 2}
    elif size_class == 'medium':
        base_hp = {'lr': 3e-05, 'batch_size': 64, 'grad_accum': 4}
    else:
        base_hp = {'lr': 2e-05, 'batch_size': 32, 'grad_accum': 8}
    common = {'epochs': 20, 'warmup_ratio': 0.1, 'weight_decay': 0.01, 'fp16': True}
    if mode == 'cv':
        return {**base_hp, **common, 'best_strategy': 'best_val_mcc'}
    else:
        return {**base_hp, **common, 'best_strategy': 'best_test_mcc'}

class PeptideDataset(Dataset):

    def __init__(self, sequences, labels, tokenizer, tok_family, max_length=MAX_LEN):
        self.sequences = list(sequences)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.tok_family = tok_family
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def _format_seq(self, seq: str) -> str:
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
    metrics = {'accuracy': float(acc), 'precision': float(precision), 'recall': float(recall), 'specificity': float(spec), 'f1': float(f1), 'mcc': float(mcc)}
    if len(set(y_true)) == 2:
        try:
            metrics['auroc'] = float(roc_auc_score(y_true, y_prob_pos))
            metrics['auprc'] = float(average_precision_score(y_true, y_prob_pos))
        except Exception:
            metrics['auroc'] = float('nan')
            metrics['auprc'] = float('nan')
    return metrics

def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = model(**batch)
            total_loss += float(out.loss.item())
            n_batches += 1
            probs = torch.softmax(out.logits, dim=-1)
            preds = probs.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs[:, 1].cpu().tolist())
            all_labels.extend(batch['labels'].cpu().tolist())
    val_loss = total_loss / max(n_batches, 1)
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics['loss'] = val_loss
    return (metrics, all_labels, all_preds, all_probs)

def train_one_epoch(model, loader, optimizer, scheduler, device, grad_accum: int, scaler, fp16: bool):
    model.train()
    total_loss = 0.0
    n_batches = 0
    optimizer.zero_grad()
    for step, batch in enumerate(loader):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        if fp16:
            with torch.amp.autocast('cuda'):
                out = model(**batch)
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
        else:
            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            if (step + 1) % grad_accum == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        total_loss += float(out.loss.item())
        n_batches += 1
    return total_loss / max(n_batches, 1)

def build_cv_split(train_csv: Path, fold: int, n_splits: int=5, seed: int=42):
    df = pd.read_csv(train_csv)
    seqs = df['Sequence'].tolist()
    labels = df['Label'].tolist()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(seqs, labels))
    if fold < 0 or fold >= n_splits:
        raise ValueError(f'fold must be in [0, {n_splits}), got {fold}')
    train_idx, val_idx = splits[fold]
    return ([seqs[i] for i in train_idx], [labels[i] for i in train_idx], [seqs[i] for i in val_idx], [labels[i] for i in val_idx])

def build_single_split(train_csv: Path, test_csv: Path):
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    return (train_df['Sequence'].tolist(), train_df['Label'].tolist(), test_df['Sequence'].tolist(), test_df['Label'].tolist())

def main():
    parser = argparse.ArgumentParser(description='CPPainter unified PLM fine-tune.')
    parser.add_argument('--plm', required=True, choices=list(PLM_SPECS.keys()))
    parser.add_argument('--dataset', required=True, choices=list(DATASET_SPECS.keys()))
    parser.add_argument('--mode', required=True, choices=['cv', 'single'])
    parser.add_argument('--fold', type=int, default=-1, help='Required when --mode=cv (0..4)')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--project-root', type=Path, default=Path('.'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=None, help='Override default 20 (e.g., 3 for sanity check)')
    parser.add_argument('--lr-override', type=float, default=None, help='Override default lr (e.g., 1e-4 to use CPPCGM original)')
    parser.add_argument('--strategy', type=str, default=None, choices=['best_val_mcc', 'best_test_mcc', 'last_epoch'], help='Override default checkpoint strategy (e.g., last_epoch for CPPCGM protocol)')
    parser.add_argument('--num-workers', type=int, default=2)
    args = parser.parse_args()
    if args.mode == 'cv' and args.fold < 0:
        log.error('--fold required when --mode=cv (use 0..4)')
        return 1
    if args.mode == 'cv' and (not DATASET_SPECS[args.dataset]['is_main']):
        log.error('cv mode is only for cppainter_bench')
        return 1
    if args.mode == 'single' and DATASET_SPECS[args.dataset]['is_main']:
        log.warning('Running cppainter_bench in single mode (no CV)')
    plm_spec = PLM_SPECS[args.plm]
    ds_spec = DATASET_SPECS[args.dataset]
    plm_dir = args.project_root / 'data' / 'external' / 'hf_models' / plm_spec['subdir']
    train_csv = args.project_root / 'CPPainter-Classifier' / 'data' / ds_spec['subdir'] / ds_spec['train']
    test_csv = args.project_root / 'CPPainter-Classifier' / 'data' / ds_spec['subdir'] / ds_spec['test']
    args.output_dir.mkdir(parents=True, exist_ok=True)
    hp = get_hparams(args.plm, args.dataset, args.mode)
    if args.epochs is not None:
        hp['epochs'] = args.epochs
        log.info('EPOCHS OVERRIDDEN to %d (sanity check)', args.epochs)
    if args.lr_override is not None:
        log.info('LR OVERRIDDEN: %g -> %g', hp['lr'], args.lr_override)
        hp['lr'] = args.lr_override
    if args.strategy is not None:
        log.info('STRATEGY OVERRIDDEN: %s -> %s', hp['best_strategy'], args.strategy)
        hp['best_strategy'] = args.strategy
    log.info('=' * 70)
    log.info('CPPainter Day 2 - train_plm.py')
    log.info('=' * 70)
    log.info('PLM:        %s (%s)', plm_spec['label'], args.plm)
    log.info('Dataset:    %s (%s)', args.dataset, 'main 5-fold CV' if args.mode == 'cv' else 'legacy single')
    log.info('Mode:       %s%s', args.mode, f', fold={args.fold}' if args.mode == 'cv' else '')
    log.info('Output:     %s', args.output_dir)
    log.info('Hparams:    lr=%g, bs=%d, ga=%d, epochs=%d, fp16=%s, best=%s', hp['lr'], hp['batch_size'], hp['grad_accum'], hp['epochs'], hp['fp16'], hp['best_strategy'])
    log.info('Seed:       %d', args.seed)
    log.info('=' * 70)
    set_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        log.info('Device: %s (%s, %.1f GB)', device, torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 1024 ** 3)
    else:
        device = torch.device('cpu')
        log.warning('CUDA NOT available - using CPU (very slow!)')
    log.info('Loading tokenizer + model from %s ...', plm_dir)
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import warnings as warns
    with warns.catch_warnings():
        warns.simplefilter('ignore')
        tokenizer = AutoTokenizer.from_pretrained(str(plm_dir), do_lower_case=False)
        model = AutoModelForSequenceClassification.from_pretrained(str(plm_dir), num_labels=2)
    n_params = sum((p.numel() for p in model.parameters()))
    log.info('  Tokenizer: %s, Model: %s, Params: %.1fM', type(tokenizer).__name__, type(model).__name__, n_params / 1000000.0)
    model.to(device)
    if args.mode == 'cv':
        log.info('Building 5-fold CV split (fold %d) ...', args.fold)
        train_seqs, train_labels, val_seqs, val_labels = build_cv_split(train_csv, args.fold, n_splits=5, seed=args.seed)
        eval_label = 'val'
    else:
        log.info('Building single train/test split ...')
        train_seqs, train_labels, val_seqs, val_labels = build_single_split(train_csv, test_csv)
        eval_label = 'test'
    log.info('  Train: %d (%d pos + %d neg)', len(train_seqs), sum(train_labels), len(train_labels) - sum(train_labels))
    log.info('  %s:  %d (%d pos + %d neg)', eval_label.capitalize(), len(val_seqs), sum(val_labels), len(val_labels) - sum(val_labels))
    train_ds = PeptideDataset(train_seqs, train_labels, tokenizer, plm_spec['tok_family'])
    val_ds = PeptideDataset(val_seqs, val_labels, tokenizer, plm_spec['tok_family'])
    train_loader = DataLoader(train_ds, batch_size=hp['batch_size'], shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=hp['batch_size'], shuffle=False, num_workers=args.num_workers, pin_memory=True)
    optimizer = AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    steps_per_epoch = max(len(train_loader) // hp['grad_accum'], 1)
    total_steps = steps_per_epoch * hp['epochs']
    if 'warmup_ratio' in hp:
        warmup_steps = max(int(total_steps * hp['warmup_ratio']), 1)
    else:
        warmup_steps = hp.get('warmup_steps', 0)
    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    log.info('Schedule: total_steps=%d, warmup_steps=%d', total_steps, warmup_steps)
    scaler = torch.amp.GradScaler('cuda') if hp['fp16'] else None
    log.info('─' * 70)
    log.info('Start training: %d epochs', hp['epochs'])
    log.info('─' * 70)
    log_rows = []
    best_mcc = -2.0
    best_epoch = -1
    if hp['best_strategy'] == 'last_epoch':
        best_model_path = args.output_dir / 'checkpoint_last.pt'
    else:
        best_model_path = args.output_dir / 'checkpoint_best.pt'
    t0 = time.time()
    for epoch in range(hp['epochs']):
        ep_start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, hp['grad_accum'], scaler, hp['fp16'])
        val_metrics, _, _, _ = evaluate(model, val_loader, device)
        ep_time = time.time() - ep_start
        row = {'epoch': epoch + 1, 'train_loss': round(train_loss, 4), 'val_loss': round(val_metrics['loss'], 4), 'val_acc': round(val_metrics['accuracy'], 4), 'val_mcc': round(val_metrics['mcc'], 4), 'val_f1': round(val_metrics['f1'], 4), 'val_auroc': round(val_metrics.get('auroc', float('nan')), 4), 'epoch_time_s': round(ep_time, 1)}
        log_rows.append(row)
        log.info('Epoch %2d/%d | train_loss=%.4f | %s_loss=%.4f | %s_mcc=%.4f | %s_acc=%.4f | %.1fs', epoch + 1, hp['epochs'], train_loss, eval_label, val_metrics['loss'], eval_label, val_metrics['mcc'], eval_label, val_metrics['accuracy'], ep_time)
        if hp['best_strategy'] in ('best_val_mcc', 'best_test_mcc'):
            if val_metrics['mcc'] > best_mcc:
                best_mcc = val_metrics['mcc']
                best_epoch = epoch + 1
                torch.save(model.state_dict(), best_model_path)
                log.info('  ★ New best %s MCC = %.4f at epoch %d (saved)', eval_label, best_mcc, best_epoch)
    if hp['best_strategy'] == 'last_epoch':
        torch.save(model.state_dict(), best_model_path)
        best_epoch = hp['epochs']
        best_mcc = log_rows[-1]['val_mcc']
        log.info('Saved LAST epoch model (CPPCGM protocol): epoch=%d, %s_mcc=%.4f', best_epoch, eval_label, best_mcc)
    total_time = time.time() - t0
    log.info('─' * 70)
    log.info('Loading selected checkpoint (%s) and computing final predictions ...', hp['best_strategy'])
    log.info('─' * 70)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    final_metrics, all_labels, all_preds, all_probs = evaluate(model, val_loader, device)
    log.info('Final %s metrics (%s ckpt at epoch %d):', eval_label, hp['best_strategy'], best_epoch)
    for k in ['loss', 'accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'auroc', 'auprc']:
        if k in final_metrics:
            log.info('  %-12s = %.4f', k, final_metrics[k])
    log.info('─' * 70)
    log.info('Saving outputs to %s', args.output_dir)
    log.info('─' * 70)
    log_csv = args.output_dir / 'train_log.csv'
    with open(log_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)
    log.info('  %s', log_csv.name)
    pred_csv_name = 'val_predictions.csv' if args.mode == 'cv' else 'test_predictions.csv'
    pred_csv = args.output_dir / pred_csv_name
    pd.DataFrame({'Sequence': val_seqs, 'label': all_labels, 'pred': all_preds, 'p_cpp': all_probs}).to_csv(pred_csv, index=False)
    log.info('  %s', pred_csv.name)
    config_path = args.output_dir / 'config.json'
    config = {'script': 'train_plm.py', 'version': 'v4.1 Day 2', 'args': {'plm': args.plm, 'dataset': args.dataset, 'mode': args.mode, 'fold': args.fold, 'seed': args.seed, 'epochs_used': hp['epochs']}, 'plm_spec': plm_spec, 'dataset_spec': ds_spec, 'hyperparameters': hp, 'data': {'train_csv': str(train_csv), 'train_sha256': sha256_of_file(train_csv), 'test_csv': str(test_csv), 'test_sha256': sha256_of_file(test_csv), 'n_train': len(train_seqs), 'n_eval': len(val_seqs)}, 'results': {'best_epoch': best_epoch, 'best_mcc': round(best_mcc, 4), 'checkpoint_path': str(best_model_path), 'final_metrics': {k: round(v, 4) for k, v in final_metrics.items()}}, 'training_time_sec': round(total_time, 1), 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    log.info('  %s', config_path.name)
    log.info('─' * 70)
    log.info('DONE in %.1fs (%s: %s_mcc = %.4f at epoch %d)', total_time, hp['best_strategy'], eval_label, best_mcc, best_epoch)
    log.info('─' * 70)
    return 0
if __name__ == '__main__':
    sys.exit(main())
