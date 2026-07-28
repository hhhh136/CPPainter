import argparse
from pathlib import Path
from collections import defaultdict
import Levenshtein
SOURCE_GROUP = {'signalp': 'reverse_design', 'random200': 'de_novo', 'random200_ft': 'de_novo', 'cellppd99': 'optimization', 'high_pcpp200': 'optimization', 'mid_pcpp': 'optimization'}
GROUP_LABEL = {'reverse_design': 'Reverse design (signal peptide -> CPP)', 'de_novo': 'De novo (random -> CPP)', 'optimization': 'Optimization (known CPP -> stronger CPP)'}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--novel', type=str, default='./results/evaluation/novel_cpps_strict.tsv')
    p.add_argument('--out_dir', type=str, default='./results/evaluation/candidates')
    p.add_argument('--top_n', type=int, default=10, help='Top-N per source (and per paradigm in balanced table)')
    p.add_argument('--rank', choices=['pcpp', 'combined'], default='pcpp', help='pcpp = pure P_CPP (AMPainter-style); combined = P_CPP x novelty(1-identity)')
    p.add_argument('--near_thresh', type=float, default=0.8, help='identity threshold to flag de-novo near-duplicates')
    return p.parse_args()

def load_rows(path):
    path = Path(path)
    lines = path.read_text().splitlines()
    header = lines[0].split('\t')
    rows = []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        parts = ln.split('\t')
        d = dict(zip(header, parts))
        for k in ('init_pcpp', 'final_pcpp', 'edit_dist', 'mut_rate', 'net_charge', 'gravy', 'kr_frac', 'identity'):
            if k in d:
                try:
                    d[k] = float(d[k])
                except (ValueError, TypeError):
                    d[k] = None
        rows.append(d)
    return (header, rows)

def rank_key(row, mode):
    pcpp = row.get('final_pcpp') or 0.0
    if mode == 'combined':
        nov = 1.0 - (row.get('identity') or 0.0)
        return pcpp * nov
    return pcpp

def flag_de_novo_redundancy(rows, near_thresh):
    r200 = [r for r in rows if r.get('experiment') == 'random200']
    rft = [r for r in rows if r.get('experiment') == 'random200_ft']
    ft_by_len = defaultdict(list)
    for r in rft:
        ft_by_len[len(r['new'])].append(r)
    notes = {}
    for r in r200:
        s = r['new']
        best, best_ref = (0.0, None)
        for d in range(-3, 4):
            for rr in ft_by_len.get(len(s) + d, []):
                idn = 1 - Levenshtein.distance(s, rr['new']) / max(len(s), len(rr['new']))
                if idn > best:
                    best, best_ref = (idn, rr)
        if best >= near_thresh and best_ref is not None:
            if (r.get('final_pcpp') or 0) >= (best_ref.get('final_pcpp') or 0):
                notes[id(best_ref)] = f'near_dup(id={best:.2f})_of_random200'
            else:
                notes[id(r)] = f'near_dup(id={best:.2f})_of_random200_ft'
    return notes

def write_tsv(path, rows, extra_cols=None):
    cols = ['new', 'experiment', 'final_pcpp', 'identity', 'edit_dist', 'net_charge', 'kr_frac', 'gravy', 'orig']
    if extra_cols:
        cols += extra_cols
    with open(path, 'w') as f:
        f.write('\t'.join(cols) + '\n')
        for r in rows:
            vals = []
            for c in cols:
                v = r.get(c, '')
                if isinstance(v, float):
                    v = f'{v:.4f}'
                vals.append(str(v))
            f.write('\t'.join(vals) + '\n')

def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    header, rows = load_rows(args.novel)
    print('=' * 70)
    print('Candidate selection (AMPainter-style per-source Top-N)')
    print('=' * 70)
    print(f'Loaded {len(rows)} strict-novel candidates')
    print(f'Rank mode: {args.rank}  |  Top-N per source: {args.top_n}\n')
    redundancy_notes = flag_de_novo_redundancy(rows, args.near_thresh)
    for r in rows:
        r['redundancy_flag'] = redundancy_notes.get(id(r), '')
    by_source = defaultdict(list)
    for r in rows:
        by_source[r.get('experiment', '?')].append(r)
    summary_lines = []
    summary_lines.append('=' * 70)
    summary_lines.append('CPPainter-Generator - Novel CPP Candidate Selection')
    summary_lines.append('=' * 70)
    summary_lines.append(f'Total strict-novel (identity<60%, P_CPP>0.85): {len(rows)}\n')
    print('-' * 70)
    print(f'{'Source':<16} | {'Total':<7} | {'Top-N saved':<12} | {'Top P_CPP':<10}')
    print('-' * 70)
    for src in ['signalp', 'random200_ft', 'random200', 'cellppd99', 'high_pcpp200', 'mid_pcpp']:
        src_rows = by_source.get(src, [])
        if not src_rows:
            continue
        seen, deduped = (set(), [])
        for r in src_rows:
            if r['new'] not in seen:
                seen.add(r['new'])
                deduped.append(r)
        deduped.sort(key=lambda r: rank_key(r, args.rank), reverse=True)
        write_tsv(out_dir / f'candidates_{src}.tsv', deduped, extra_cols=['redundancy_flag'])
        top = deduped[:args.top_n]
        top_pcpp = top[0].get('final_pcpp', 0) if top else 0
        print(f'{src:<16} | {len(deduped):<7} | {len(top):<12} | {top_pcpp:<10.4f}')
        summary_lines.append(f'[{src}] ({GROUP_LABEL[SOURCE_GROUP[src]]})')
        summary_lines.append(f'  total={len(deduped)}, saved full ranked list, Top-{args.top_n}:')
        for i, r in enumerate(top, 1):
            flag = f'  !{r['redundancy_flag']}' if r.get('redundancy_flag') else ''
            summary_lines.append(f'    {i:>2}. {r['new']:<28} P_CPP={r.get('final_pcpp', 0):.4f} id={r.get('identity', 0):.2f} charge={r.get('net_charge', 0):+.1f} K+R={r.get('kr_frac', 0):.1f}%{flag}')
        summary_lines.append('')
    print('\n' + '-' * 70)
    print(f'Balanced candidate table: Top-{args.top_n} per paradigm')
    print('-' * 70)
    by_group = defaultdict(list)
    for r in rows:
        g = SOURCE_GROUP.get(r.get('experiment', '?'), '?')
        by_group[g].append(r)
    balanced = []
    for g in ['reverse_design', 'de_novo', 'optimization']:
        grp_rows = by_group.get(g, [])
        seen, deduped = (set(), [])
        for r in sorted(grp_rows, key=lambda r: rank_key(r, args.rank), reverse=True):
            if r['new'] in seen:
                continue
            if r.get('redundancy_flag'):
                continue
            seen.add(r['new'])
            deduped.append(r)
        top = deduped[:args.top_n]
        balanced.extend(top)
        print(f'  {GROUP_LABEL[g]:<45} | {len(top)} candidates')
    write_tsv(out_dir / f'candidates_top{args.top_n}_balanced.tsv', balanced, extra_cols=['redundancy_flag'])
    summary_lines.append('=' * 70)
    summary_lines.append(f'BALANCED Top-{args.top_n}-per-paradigm table ({len(balanced)} total candidates)')
    summary_lines.append('=' * 70)
    summary_lines.append(f'{'#':>3} {'Sequence':<28} {'Source':<14} {'P_CPP':>7} {'id%':>5} {'charge':>7} {'K+R%':>6}')
    for i, r in enumerate(balanced, 1):
        summary_lines.append(f'{i:>3} {r['new']:<28} {r.get('experiment', ''):<14} {r.get('final_pcpp', 0):>7.4f} {r.get('identity', 0) * 100:>5.0f} {r.get('net_charge', 0):>+7.1f} {r.get('kr_frac', 0):>6.1f}')
    (out_dir / 'candidates_summary.txt').write_text('\n'.join(summary_lines))
    print(f'\nPer-source ranked lists: {out_dir}/candidates_<source>.tsv')
    print(f'Balanced table:          {out_dir}/candidates_top{args.top_n}_balanced.tsv')
    print(f'Summary:                 {out_dir}/candidates_summary.txt')
    print('=' * 70)
    print('\nNOTE: random200/random200_ft near-duplicates are FLAGGED (not deleted)')
    print('      in per-source lists, and EXCLUDED from the balanced table.')
if __name__ == '__main__':
    main()
