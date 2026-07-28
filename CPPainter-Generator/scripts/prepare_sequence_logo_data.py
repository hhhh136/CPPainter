import pandas as pd
from pathlib import Path
CLF_DATA = Path('./data')
GEN_DATA = Path('./CPPainter-Generator')
OUT = GEN_DATA / 'results/evaluation/logo_data'
OUT.mkdir(parents=True, exist_ok=True)
STANDARD_AA = set('ACDEFGHIKLMNPQRSTVWY')
MIN_LEN = 11
SOURCES = [('CPPainter-Bench', CLF_DATA / 'cppainter_bench/CPPainter-Bench.csv', 'Label', 'Sequence', 1), ('CPPCGM-Bench', CLF_DATA / 'cppcgm_bench/CPPCGM-Bench.csv', 'Label', 'Sequence', 1), ('SiameseCPP-Bench', CLF_DATA / 'siamesecpp_bench/SiameseCPP-Bench.csv', 'Label', 'Sequence', 1), ('MLCPP2-Bench', CLF_DATA / 'mlcpp2_bench/MLCPP2-Bench.csv', 'Label', 'Sequence', 1), ('CPPainter-GenPool', GEN_DATA / 'data/cppainter_gen_pool/CPPainter-GenPool.csv', None, 'Sequence', None), ('Generated-NovelCPP', GEN_DATA / 'results/evaluation/novel_cpps_strict.tsv', None, 'new', None)]

def load_cpp_sequences(name, path, label_col, seq_col, cpp_label):
    if not Path(path).exists():
        print(f'  ⚠ 文件不存在: {path}')
        return None
    sep = '\t' if str(path).endswith('.tsv') else ','
    df = pd.read_csv(path, sep=sep)
    n_total = len(df)
    if label_col is not None and label_col in df.columns:
        df = df[df[label_col] == cpp_label].copy()
        n_cpp = len(df)
    else:
        n_cpp = n_total
    seqs = df[seq_col].dropna().astype(str).str.upper().str.strip().tolist()
    print(f'  [{name}] 原始 {n_total} -> CPP {n_cpp} -> 有序列 {len(seqs)}')
    return seqs

def filter_and_extract(seqs):
    kept_n, kept_c = ([], [])
    for s in seqs:
        if len(s) <= 10:
            continue
        if not all((c in STANDARD_AA for c in s)):
            continue
        kept_n.append(s[:10])
        kept_c.append(s[-10:])
    return (kept_n, kept_c)

def main():
    summary_lines = ['Dataset, total_loaded, kept_after_filter (len>10 & standard_aa)']
    for name, path, label_col, seq_col, cpp_label in SOURCES:
        print(f'\n── {name} ──')
        seqs = load_cpp_sequences(name, path, label_col, seq_col, cpp_label)
        if seqs is None or len(seqs) == 0:
            print(f'  ✗ 跳过 {name}')
            summary_lines.append(f'{name}, 0, 0')
            continue
        n_term, c_term = filter_and_extract(seqs)
        print(f'  筛选后(长度>10 & 标准AA): {len(n_term)} 条')
        df_n = pd.DataFrame({'id': [f'{name}_{i}' for i in range(len(n_term))], 'sequence_10aa': n_term})
        df_n.to_csv(OUT / f'{name}_Nterm.csv', index=False)
        df_c = pd.DataFrame({'id': [f'{name}_{i}' for i in range(len(c_term))], 'sequence_10aa': c_term})
        df_c.to_csv(OUT / f'{name}_Cterm.csv', index=False)
        df_both = pd.concat([df_n.assign(terminus='N'), df_c.assign(terminus='C')], ignore_index=True)
        df_both.to_csv(OUT / f'{name}_both.csv', index=False)
        summary_lines.append(f'{name}, {len(seqs)}, {len(n_term)}')
    (OUT / 'summary.txt').write_text('\n'.join(summary_lines))
    print('\n' + '=' * 60)
    print(f'✓ 全部数据已保存到: {OUT}')
    print(f'  - <数据集>_Nterm.csv  / _Cterm.csv  / _both.csv')
    print(f'  - summary.txt(各数据集筛选前/后统计)')
    print('=' * 60)
    print('\nsummary:')
    print('\n'.join(summary_lines))
if __name__ == '__main__':
    main()
