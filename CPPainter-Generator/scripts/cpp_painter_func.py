import numpy as np
from typing import List, Optional
from cpp_ensemble_predictor import CPPEnsemblePredictor
_predictor: Optional[CPPEnsemblePredictor] = None

def get_predictor(device: str='cuda') -> CPPEnsemblePredictor:
    global _predictor
    if _predictor is None:
        _predictor = CPPEnsemblePredictor(device=device)
        _predictor.load_models()
    return _predictor

def scoring_function(seqs: List[str], batch_size: int=64) -> np.ndarray:
    predictor = get_predictor()
    return predictor.score(seqs, batch_size=batch_size)

def filter_seqs_by_length(seqs: List[str], min_len: int=8, max_len: int=40) -> List[str]:
    return [s for s in seqs if min_len <= len(s) <= max_len]

def filter_seqs_by_aa(seqs: List[str]) -> List[str]:
    standard_aa = set('ACDEFGHIKLMNPQRSTVWY')
    return [s for s in seqs if all((c in standard_aa for c in s))]

def deduplicate(seqs: List[str]) -> List[str]:
    seen = set()
    out = []
    for s in seqs:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out
