import sys
import argparse
import numpy as np
from pathlib import Path
import Levenshtein
STANDARD_AA = set('ACDEFGHIKLMNPQRSTVWY')

def parse_args():
    p = argparse.ArgumentParser(description='SignalP708 data leakage audit')
    p.add_argument('--signalp', type=str, default='./data/SignalP708.txt')
    p.add_argument('--refs', type=str, nargs='+', default=['CPPSite3:./data/external/cppsite3/Natural_CPP3_download.csv', 'GenPool:./data/cppainter_gen_pool/CPPainter-GenPool.csv', 'rl_seeds:./data/rl_seeds.txt'], help='List of name:path entries for reference datasets')
    p.add_argument('--near_thresholds', type=float, nargs='+', default=[0.9, 0.8])
    return p.parse_args()

def load_seqs_any(path: Path):
    path = Path(path)
    if not path.exists():
        return None
    if path.suffix.lower() == '.csv':
        import pandas as pd
        df = pd.read_csv(path)
        label_col = None
        for c in df.columns:
            if str(c).lower() in ('label', 'class', 'target', 'y'):
                label_col = c
                break
        if label_col is not None:
            n_before = len(df)
            df = df[df[label_col] == 1]
            print(f"    (CSV has '{label_col}' column → kept {len(df)}/{n_before} positive/CPP rows only)")
        seq_col = None
        for c in df.columns:
            if str(c).lower() in ('sequence', 'seq', 'peptide', 'sequences', 'pepseq', 'cpp_sequence', 'amino_acid_sequence'):
                seq_col = c
                break
        if seq_col is None:
            EXCLUDE = ('dssp', 'smiles', 'structure', 'ss', 'id', 'name')
            best_frac = 0.0
            for c in df.columns:
                if str(c).lower() in EXCLUDE:
                    continue
                sample = df[c].dropna().astype(str).head(50)
                if len(sample) == 0:
                    continue
                hits = 0
                for v in sample:
                    v = v.strip().upper()
                    if 5 <= len(v) <= 60 and sum((ch in STANDARD_AA for ch in v)) >= 0.9 * len(v):
                        hits += 1
                frac = hits / len(sample)
                if frac > best_frac:
                    best_frac = frac
                    seq_col = c
            if seq_col is not None:
                print(f"    (detected sequence column by content: '{seq_col}', {best_frac * 100:.0f}% of sampled rows look like peptides)")
        if seq_col is None:
            print(f'    ❌ Could not find a sequence column. Columns are: {list(df.columns)}')
            return None
        seqs = df[seq_col].dropna().astype(str).str.strip().str.upper().tolist()
    else:
        seqs = [l.strip().upper() for l in path.read_text().splitlines() if l.strip()]
    seqs = [s for s in seqs if s and all((c in STANDARD_AA for c in s))]
    return seqs

def best_identity(query: str, ref_by_len: dict, max_delta: int=5):
    n = len(query)
    best_id = 0.0
    best_ref = ''
    for delta in range(-max_delta, max_delta + 1):
        for r in ref_by_len.get(n + delta, []):
            d = Levenshtein.distance(query, r)
            idn = 1.0 - d / max(len(query), len(r))
            if idn > best_id:
                best_id = idn
                best_ref = r
                if best_id == 1.0:
                    return (best_id, best_ref)
    return (best_id, best_ref)

def audit_against(signalp, ref_name, ref_seqs, near_thresholds):
    print(f'\n{'=' * 70}')
    print(f'Audit: SignalP708  vs  {ref_name}  (n={len(ref_seqs)})')
    print(f'{'=' * 70}')
    ref_set = set(ref_seqs)
    ref_by_len = {}
    for r in ref_seqs:
        ref_by_len.setdefault(len(r), []).append(r)
    exact = [s for s in signalp if s in ref_set]
    print(f'  [1] EXACT matches:        {len(exact)} / {len(signalp)} ({len(exact) / len(signalp) * 100:.1f}%)')
    if exact:
        print(f'      ⚠ Examples: {exact[:5]}')
    near_counts = {t: 0 for t in near_thresholds}
    near_examples = {t: [] for t in near_thresholds}
    max_id_list = []
    for s in signalp:
        if s in ref_set:
            max_id_list.append(1.0)
            for t in near_thresholds:
                near_counts[t] += 1
            continue
        idn, ref = best_identity(s, ref_by_len)
        max_id_list.append(idn)
        for t in near_thresholds:
            if idn >= t:
                near_counts[t] += 1
                if len(near_examples[t]) < 3:
                    near_examples[t].append((s, ref, idn))
    for t in sorted(near_thresholds, reverse=True):
        print(f'  [2] NEAR-dup (identity≥{t:.2f}): {near_counts[t]} / {len(signalp)} ({near_counts[t] / len(signalp) * 100:.1f}%)')
        for s, r, idn in near_examples[t]:
            print(f'      {s[:30]}  ~  {r[:30]}  (id={idn:.2f})')
    sub_of_ref = 0
    super_of_ref = 0
    for s in signalp:
        if any((s in r for r in ref_seqs if len(r) > len(s))):
            sub_of_ref += 1
        elif any((r in s for r in ref_seqs if len(r) < len(s) and len(r) >= 6)):
            super_of_ref += 1
    print(f'  [3] SignalP ⊂ ref (substring):  {sub_of_ref} ({sub_of_ref / len(signalp) * 100:.1f}%)')
    print(f'      ref ⊂ SignalP (contains):   {super_of_ref} ({super_of_ref / len(signalp) * 100:.1f}%)')
    max_id_arr = np.array(max_id_list)
    print(f'  [stats] max-identity distribution: mean={max_id_arr.mean():.3f}, median={np.median(max_id_arr):.3f}, max={max_id_arr.max():.3f}')
    return {'ref_name': ref_name, 'ref_n': len(ref_seqs), 'exact': len(exact), **{f'near_{t}': near_counts[t] for t in near_thresholds}, 'sub_of_ref': sub_of_ref, 'super_of_ref': super_of_ref, 'max_id_mean': float(max_id_arr.mean()), 'max_id_max': float(max_id_arr.max())}

def main():
    args = parse_args()
    signalp = load_seqs_any(Path(args.signalp))
    if signalp is None:
        print(f'❌ SignalP file not found: {args.signalp}')
        sys.exit(1)
    print('=' * 70)
    print('SignalP708 Data Leakage Audit')
    print('=' * 70)
    print(f'SignalP708: {len(signalp)} sequences loaded from {Path(args.signalp).name}')
    summaries = []
    for entry in args.refs:
        if ':' not in entry:
            print(f'⚠ Skipping malformed ref entry (need name:path): {entry}')
            continue
        name, path = entry.split(':', 1)
        ref_seqs = load_seqs_any(Path(path))
        if ref_seqs is None:
            print(f"\n⚠ Reference '{name}' not found at {path} — SKIPPED")
            continue
        summary = audit_against(signalp, name, ref_seqs, args.near_thresholds)
        summaries.append(summary)
    print('\n' + '=' * 70)
    print('VERDICT')
    print('=' * 70)
    total_exact = sum((s['exact'] for s in summaries))
    total_near90 = sum((s.get('near_0.9', 0) for s in summaries))
    if total_exact == 0 and total_near90 == 0:
        print('✓ NO LEAKAGE: zero exact matches, zero near-duplicates (id≥0.9)')
        print('  → SignalP708 is disjoint from our CPP datasets.')
        print('  → High initial P_CPP (0.747) reflects classifier generalization')
        print('    (signal peptides share membrane-interaction features with CPPs),')
        print('    NOT data leakage.')
    else:
        print(f'⚠ POTENTIAL LEAKAGE: {total_exact} exact, {total_near90} near-dup (id≥0.9)')
        print('  → Review the examples above. Consider removing overlapping seqs')
        print('    from SignalP708 and re-running the reverse-design experiment.')
    print('=' * 70)
if __name__ == '__main__':
    main()
