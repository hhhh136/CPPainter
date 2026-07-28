import os
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import List, Dict
from transformers import AutoModelForSequenceClassification, AutoTokenizer
PLM_SPECS = {'esm2_t6': {'subdir': 'esm2_t6_8M_UR50D', 'tok_family': 'esm'}, 'esm2_t12': {'subdir': 'esm2_t12_35M_UR50D', 'tok_family': 'esm'}, 'esm2_t30': {'subdir': 'esm2_t30_150M_UR50D', 'tok_family': 'esm'}, 'protbert': {'subdir': 'Rostlab__prot_bert', 'tok_family': 'bert'}, 'protbert_bfd': {'subdir': 'Rostlab__prot_bert_bfd', 'tok_family': 'bert'}}
HF_MODELS_ROOT = Path('./data/external/hf_models')
BEST_FOLDS_JSON = Path('./configs/best_folds.json')
MAX_LEN = 70

def preprocess_seq(seq: str, tok_family: str) -> str:
    if tok_family == 'esm':
        return seq.upper()
    elif tok_family == 'bert':
        s = ''.join(('X' if c in 'UZOB' else c for c in seq.upper()))
        return ' '.join(list(s))
    else:
        raise ValueError(f'Unknown tok_family: {tok_family}')

class SinglePLMScorer:

    def __init__(self, plm_name: str, ckpt_path: str, device: str='cuda'):
        self.plm_name = plm_name
        self.spec = PLM_SPECS[plm_name]
        self.tok_family = self.spec['tok_family']
        self.device = device
        plm_path = str(HF_MODELS_ROOT / self.spec['subdir'])
        self.tokenizer = AutoTokenizer.from_pretrained(plm_path, do_lower_case=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(plm_path, num_labels=2)
        state_dict = torch.load(ckpt_path, map_location=device)
        if 'model' in state_dict and isinstance(state_dict['model'], dict):
            state_dict = state_dict['model']
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(device).eval()

    @torch.no_grad()
    def score_batch(self, seqs: List[str], batch_size: int=64) -> np.ndarray:
        all_probs = []
        for i in range(0, len(seqs), batch_size):
            batch = seqs[i:i + batch_size]
            processed = [preprocess_seq(s, self.tok_family) for s in batch]
            enc = self.tokenizer(processed, padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt')
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits = self.model(**enc).logits
            probs = F.softmax(logits.float(), dim=-1)[:, 1]
            all_probs.append(probs.cpu().numpy())
        return np.concatenate(all_probs)

class CPPEnsemblePredictor:

    def __init__(self, device: str='cuda'):
        self.device = device
        self.scorers: Dict[str, SinglePLMScorer] = {}
        self.weights: Dict[str, float] = {}
        self.loaded = False

    def load_models(self, best_folds_json: Path=BEST_FOLDS_JSON):
        if not best_folds_json.exists():
            raise FileNotFoundError(f'Missing {best_folds_json}. Run 00_find_best_folds.py first.')
        with open(best_folds_json) as f:
            cfg = json.load(f)
        print(f'Loading 5-PLM CPP ensemble (best-fold ckpts)...')
        for plm_name in ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd']:
            if plm_name not in cfg:
                raise KeyError(f'PLM {plm_name} not found in best_folds.json')
            ckpt_path = cfg[plm_name]['ckpt_path']
            weight = cfg[plm_name]['weight']
            best_fold = cfg[plm_name]['best_fold']
            val_mcc = cfg[plm_name]['best_val_mcc']
            print(f'  Loading {plm_name} (fold {best_fold}, val MCC={val_mcc:.4f}, weight={weight:.4f}) ...')
            self.scorers[plm_name] = SinglePLMScorer(plm_name, ckpt_path, self.device)
            self.weights[plm_name] = weight
        total_w = sum(self.weights.values())
        print(f'  ✓ Total weight = {total_w:.6f} (should be 1.0)')
        self.loaded = True

    @torch.no_grad()
    def score(self, seqs: List[str], batch_size: int=64, return_per_plm: bool=False) -> np.ndarray:
        if not self.loaded:
            raise RuntimeError('Call load_models() first')
        per_plm = {}
        for plm_name, scorer in self.scorers.items():
            per_plm[plm_name] = scorer.score_batch(seqs, batch_size=batch_size)
        ensemble = np.zeros(len(seqs), dtype=np.float32)
        for plm_name, probs in per_plm.items():
            ensemble += self.weights[plm_name] * probs
        if return_per_plm:
            return (ensemble, per_plm)
        return ensemble

def sanity_check():
    print('=' * 70)
    print('Sanity Check: 5-PLM CPP Ensemble Predictor')
    print('=' * 70)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    predictor = CPPEnsemblePredictor(device=device)
    predictor.load_models()
    known_cpps = ['RKKRRQRRR', 'GRKKRRQRRRPPQ', 'KLALKLALKALKAALKLA', 'RQIKIWFQNRRMKWKK', 'AGYLLGKINLKALAALAKKIL']
    non_cpps = ['MKLLVAALAAAAVA', 'DDDDDDDDDDDDD', 'GGGGGGGGGGGG', 'ADEFGHIKLMNPQRSTVWY', 'SSSSSSSSSSSS']
    all_seqs = known_cpps + non_cpps
    print('\nRunning ensemble inference...')
    scores, per_plm = predictor.score(all_seqs, return_per_plm=True)
    print('\n' + '=' * 100)
    print(f'{'Sequence':<28} | {'esm_t6':<8} | {'esm_t12':<8} | {'esm_t30':<8} | {'pb':<8} | {'pb_bfd':<8} | {'ENSEMBLE':<10}')
    print('-' * 100)
    print('--- KNOWN CPPs (expect HIGH scores) ---')
    for i, seq in enumerate(known_cpps):
        row = f'{seq[:26]:<28}'
        for plm in ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd']:
            row += f' | {per_plm[plm][i]:.4f}  '
        row += f' | {scores[i]:.4f} {('★' if scores[i] > 0.5 else ' ')}'
        print(row)
    print('\n--- NON-CPPs (expect LOW scores) ---')
    for j, seq in enumerate(non_cpps):
        i = len(known_cpps) + j
        row = f'{seq[:26]:<28}'
        for plm in ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd']:
            row += f' | {per_plm[plm][i]:.4f}  '
        row += f' | {scores[i]:.4f} {('⚠' if scores[i] > 0.5 else ' ')}'
        print(row)
    print('=' * 100)
    cpp_avg = scores[:5].mean()
    non_cpp_avg = scores[5:].mean()
    print(f'\nAverage P_CPP for known CPPs:  {cpp_avg:.4f} (expect > 0.85)')
    print(f'Average P_CPP for non-CPPs:    {non_cpp_avg:.4f} (expect < 0.30)')
    if cpp_avg > 0.85 and non_cpp_avg < 0.3:
        print('\n✓ Sanity check PASSED — ensemble is working correctly!')
    else:
        print('\n⚠ Sanity check WARNING — scores look unusual, review predictions')
    print('=' * 70)
if __name__ == '__main__':
    sanity_check()
