import sys
import numpy as np
import pandas as pd
from pathlib import Path
INPUT_CSV = Path('./data/cppainter_gen_pool/CPPainter-GenPool.csv')
OUTPUT_TXT = Path('./data/rl_seeds.txt')
MIN_LEN = 8
MAX_LEN = 40

def main():
    print('=' * 70)
    print('Prepare RL training seeds from CPPainter-GenPool')
    print('=' * 70)
    if not INPUT_CSV.exists():
        alt = Path('./data/cppainter_gen_pool')
        if alt.is_dir():
            print(f'❌ Cannot find {INPUT_CSV.name}, listing dir contents:')
            for f in alt.iterdir():
                print(f'   {f.name}')
        else:
            print(f'❌ Directory not found: {alt}')
        sys.exit(1)
    df = pd.read_csv(INPUT_CSV)
    print(f'\nLoaded {len(df)} rows from {INPUT_CSV.name}')
    print(f'Columns: {df.columns.tolist()}')
    seq_col = None
    for c in df.columns:
        if c.lower() in ('sequence', 'seq', 'peptide', 'pep'):
            seq_col = c
            break
    if seq_col is None:
        seq_col = df.columns[0]
        print(f"⚠ Using first column as sequence: '{seq_col}'")
    seqs = df[seq_col].dropna().astype(str).str.strip().str.upper().tolist()
    print(f'Raw sequences: {len(seqs)}')
    seen = set()
    deduped = []
    for s in seqs:
        if s not in seen:
            seen.add(s)
            deduped.append(s)
    print(f'After dedup:   {len(deduped)}')
    length_filtered = [s for s in deduped if MIN_LEN <= len(s) <= MAX_LEN]
    print(f'After length filter [{MIN_LEN}, {MAX_LEN}]: {len(length_filtered)}')
    valid_aa = set('ACDEFGHIKLMNPQRSTVWY')
    valid = [s for s in length_filtered if all((c in valid_aa for c in s))]
    print(f'After valid-AA filter: {len(valid)}')
    if len(valid) == 0:
        print('❌ No sequences passed all filters')
        sys.exit(1)
    lens = [len(s) for s in valid]
    print(f'\nLength distribution:')
    print(f'  min={min(lens)}, max={max(lens)}, mean={np.mean(lens):.1f}, median={np.median(lens):.0f}')
    all_chars = ''.join(valid)
    print(f'\nAmino acid composition (top 10):')
    from collections import Counter
    aa_count = Counter(all_chars).most_common()
    total = sum((c for _, c in aa_count))
    for aa, cnt in aa_count[:10]:
        print(f'  {aa}: {cnt:>5} ({100 * cnt / total:.2f}%)')
    OUTPUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_TXT.write_text('\n'.join(valid) + '\n')
    print(f'\n✓ Wrote {len(valid)} seeds to {OUTPUT_TXT}')
    print(f'  This is the RL training seed file. Use as --seq_path argument.')
    print('=' * 70)
if __name__ == '__main__':
    main()
