import argparse
from pathlib import Path
from collections import Counter, defaultdict
import Levenshtein

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--novel', type=str, default='./results/evaluation/novel_cpps_strict.tsv')
    p.add_argument('--loose', type=str, default='./results/evaluation/novel_cpps_loose.tsv')
    return p.parse_args()

def load_tsv(path):
    path = Path(path)
    if not path.exists():
        return (None, None)
    lines = path.read_text().splitlines()
    header = lines[0].split('\t')
    rows = []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        parts = ln.split('\t')
        rows.append(dict(zip(header, parts)))
    return (header, rows)

def get_field(row, *candidates):
    for c in candidates:
        for k in row:
            if k.lower() == c.lower():
                return row[k]
    return None

def main():
    args = parse_args()
    header, rows = load_tsv(args.novel)
    if rows is None:
        print(f'❌ Not found: {args.novel}')
        return
    print('=' * 70)
    print('Novel-strict candidates breakdown (identity<60% AND P_CPP>0.85)')
    print('=' * 70)
    print(f'Columns: {header}')
    print(f'Total: {len(rows)}\n')
    exp_key = None
    seq_key = None
    pcpp_key = None
    id_key = None
    for k in header:
        kl = k.lower()
        if kl in ('experiment', 'exp', 'source'):
            exp_key = k
        if kl in ('new', 'sequence', 'seq'):
            seq_key = k
        if 'pcpp' in kl or kl in ('score', 'p_cpp'):
            pcpp_key = k
        if 'ident' in kl or kl == 'id%':
            id_key = k
    print(f"Detected → exp:'{exp_key}', seq:'{seq_key}', pcpp:'{pcpp_key}', id:'{id_key}'\n")
    by_exp = Counter()
    seqs_by_exp = defaultdict(list)
    for r in rows:
        exp = get_field(r, 'experiment', 'exp', 'source') or 'UNKNOWN'
        seq = get_field(r, 'new', 'sequence', 'seq') or ''
        by_exp[exp] += 1
        seqs_by_exp[exp].append(seq)
    print('─' * 70)
    print(f'{'Experiment':<18} | {'Seed type':<22} | {'Count':<7} | {'% of 991':<8}')
    print('─' * 70)
    seed_type = {'cellppd99': 'known CPP', 'high_pcpp200': 'known CPP (high)', 'mid_pcpp': 'known CPP (mid)', 'random200': 'random', 'random200_ft': 'random (FT ESM)', 'signalp': 'signal peptide'}
    total = len(rows)
    for exp, cnt in by_exp.most_common():
        st = seed_type.get(exp, '?')
        print(f'{exp:<18} | {st:<22} | {cnt:<7} | {cnt / total * 100:<8.1f}')
    print('─' * 70)
    print(f'{'TOTAL':<18} | {'':<22} | {total:<7} | {'100.0':<8}\n')
    print('By seed CATEGORY:')
    cat_map = {'cellppd99': 'known CPP', 'high_pcpp200': 'known CPP', 'mid_pcpp': 'known CPP', 'random200': 'random', 'random200_ft': 'random', 'signalp': 'signal peptide'}
    cat_counts = Counter()
    for exp, cnt in by_exp.items():
        cat_counts[cat_map.get(exp, '?')] += cnt
    for cat, cnt in cat_counts.most_common():
        print(f'  {cat:<20}: {cnt:>4} ({cnt / total * 100:.1f}%)')
    print('\n' + '─' * 70)
    print('Cross-experiment EXACT sequence overlap')
    print('─' * 70)
    exps = list(seqs_by_exp.keys())
    set_by_exp = {e: set(seqs_by_exp[e]) for e in exps}
    found_overlap = False
    for i in range(len(exps)):
        for j in range(i + 1, len(exps)):
            a, b = (exps[i], exps[j])
            common = set_by_exp[a] & set_by_exp[b]
            if common:
                found_overlap = True
                print(f'  {a} ∩ {b}: {len(common)} identical sequences')
    if not found_overlap:
        print('  ✓ No exact duplicates across experiments')
    if 'random200' in set_by_exp and 'random200_ft' in set_by_exp:
        print('\n' + '─' * 70)
        print('random200 vs random200_ft NEAR overlap (SAME input, 2 ESM versions)')
        print('─' * 70)
        a = list(set_by_exp['random200'])
        b = list(set_by_exp['random200_ft'])
        b_by_len = defaultdict(list)
        for s in b:
            b_by_len[len(s)].append(s)
        near = 0
        for s in a:
            best = 0.0
            for d in range(-3, 4):
                for r in b_by_len.get(len(s) + d, []):
                    idn = 1 - Levenshtein.distance(s, r) / max(len(s), len(r))
                    best = max(best, idn)
            if best >= 0.8:
                near += 1
        print(f'  random200 candidates with ≥80% identity to a random200_ft candidate:')
        print(f'    {near}/{len(a)} ({near / max(len(a), 1) * 100:.1f}%)')
        print(f'  → If high, these two experiments are largely redundant in the pool')
    print('\n' + '=' * 70)
    print('Deduplication summary')
    print('=' * 70)
    all_seqs = [get_field(r, 'new', 'sequence', 'seq') for r in rows]
    uniq = set(all_seqs)
    print(f'  Total rows:        {len(all_seqs)}')
    print(f'  Unique sequences:  {len(uniq)}')
    if len(uniq) < len(all_seqs):
        print(f'  ⚠ {len(all_seqs) - len(uniq)} exact duplicates in the pool')
    else:
        print(f'  ✓ All {len(uniq)} sequences are already unique')
    print('=' * 70)
if __name__ == '__main__':
    main()
