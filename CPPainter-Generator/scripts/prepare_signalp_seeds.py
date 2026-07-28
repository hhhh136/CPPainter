import sys
import numpy as np
from pathlib import Path
from cpp_ensemble_predictor import CPPEnsemblePredictor
SIGNALP_SRC = Path('./data/SignalP708.txt')
OUTPUT = Path('./data/evolve_inputs/signalp.txt')
MIN_LEN = 8
MAX_LEN = 40
STANDARD_AA = set('ACDEFGHIKLMNPQRSTVWY')

def main():
    print('=' * 70)
    print('Prepare SignalP seeds for reverse CPP design')
    print('=' * 70)
    if not SIGNALP_SRC.exists():
        print(f'❌ {SIGNALP_SRC} not found.')
        print(f"   Please copy AMPainter's SignalP708.txt to that location.")
        sys.exit(1)
    seqs = [l.strip().upper() for l in SIGNALP_SRC.read_text().splitlines() if l.strip()]
    print(f'Loaded {len(seqs)} signal peptides')
    filtered = [s for s in seqs if MIN_LEN <= len(s) <= MAX_LEN and all((c in STANDARD_AA for c in s))]
    seen = set()
    deduped = []
    for s in filtered:
        if s not in seen:
            seen.add(s)
            deduped.append(s)
    print(f'After length/AA filter + dedup: {len(deduped)}')
    lens = [len(s) for s in deduped]
    print(f'  Length: min={min(lens)}, max={max(lens)}, mean={np.mean(lens):.1f}')
    print(f'\nLoading 5-PLM ensemble to score initial P_CPP ...')
    predictor = CPPEnsemblePredictor()
    predictor.load_models()
    scores = predictor.score(deduped, batch_size=64)
    print(f'\nInitial P_CPP of signal peptides:')
    print(f'  mean   = {scores.mean():.4f}')
    print(f'  median = {np.median(scores):.4f}')
    print(f'  min    = {scores.min():.4f}')
    print(f'  max    = {scores.max():.4f}')
    print(f'  % > 0.5: {(scores > 0.5).sum() / len(scores) * 100:.1f}%')
    print(f'  (Expect LOW — signal peptides are not CPPs, room for reverse design)')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text('\n'.join(deduped) + '\n')
    print(f'\n✓ Wrote {len(deduped)} SignalP seeds to {OUTPUT.name}')
    print('=' * 70)
if __name__ == '__main__':
    main()
