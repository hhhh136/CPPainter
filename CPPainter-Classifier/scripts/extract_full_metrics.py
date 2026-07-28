import pandas as pd
from pathlib import Path
CSV = './day4_outputs/ablation_table.csv'
OUT = './day4_outputs/full_metrics_tau05.csv'
PLM5 = 'esm2_t6+esm2_t12+esm2_t30+protbert+protbert_bfd'
PLM6 = 'esm2_t6+esm2_t12+esm2_t30+protbert+protbert_bfd+protelectra_bfd'
DS = ['cppainter_bench', 'cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']
DS_LABEL = {'cppainter_bench': 'CPPainter-Bench', 'cppcgm_bench': 'CPPCGM-Bench', 'siamesecpp_bench': 'SiameseCPP-Bench', 'mlcpp2_bench': 'MLCPP2-Bench'}
METRICS = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'auroc', 'auprc']

def grow(df, ds, combo, thr='tau_0.5'):
    sub = df[(df['dataset'] == ds) & (df['combo'] == combo) & (df['voting'] == 'weighted') & (df['thr_mode'] == thr)]
    return sub.iloc[0] if len(sub) else None

def best_at_size(df, ds, n, thr='tau_0.5'):
    sub = df[(df['dataset'] == ds) & (df['n_models'] == n) & (df['voting'] == 'weighted') & (df['thr_mode'] == thr)]
    if len(sub) == 0:
        return None
    return sub.sort_values('mcc', ascending=False).iloc[0]

def fmt_row(r):
    return '  '.join((f'{m[:4]}={r[m]:.4f}' for m in METRICS))

def main():
    df = pd.read_csv(CSV)
    print('=' * 90)
    print('5-PLM MAIN 全指标提取(含 precision/auroc/auprc)— 全部 tau_0.5')
    print('=' * 90)
    print(f'列确认: {[c for c in df.columns if c in METRICS]}')
    rows = []
    print('\n【1】5-PLM MAIN (weighted, tau_0.5) 在 4 数据集 — 全 8 指标')
    for ds in DS:
        r = grow(df, ds, PLM5)
        if r is None:
            print(f'  {DS_LABEL[ds]}: 未找到')
            continue
        print(f'\n  {DS_LABEL[ds]}:')
        print(f'    {fmt_row(r)}')
        rows.append({'dataset': DS_LABEL[ds], 'config': '5-PLM MAIN', 'size': 5, **{m: round(float(r[m]), 4) for m in METRICS}})
    print('\n【2】CPPainter-Bench size ablation (weighted, tau_0.5) — 全指标')
    for n in [2, 3, 4, 5, 6]:
        if n == 5:
            r = grow(df, 'cppainter_bench', PLM5)
        elif n == 6:
            r = grow(df, 'cppainter_bench', PLM6)
        else:
            r = best_at_size(df, 'cppainter_bench', n)
        if r is None:
            continue
        star = ' ★' if n == 5 else ''
        print(f'  {n}-PLM{star}: {fmt_row(r)}')
        rows.append({'dataset': 'CPPainter-Bench', 'config': f'{n}-PLM', 'size': n, **{m: round(float(r[m]), 4) for m in METRICS}})
    for ds in ['cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']:
        print(f'\n【3】{DS_LABEL[ds]} size ablation (weighted, tau_0.5) — 全指标')
        for n in [2, 3, 4, 5, 6]:
            r = grow(df, ds, PLM5) if n == 5 else best_at_size(df, ds, n)
            if r is None:
                continue
            star = ' ★' if n == 5 else ''
            print(f'  {n}-PLM{star}: {fmt_row(r)}')
            rows.append({'dataset': DS_LABEL[ds], 'config': f'{n}-PLM', 'size': n, **{m: round(float(r[m]), 4) for m in METRICS}})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print('\n' + '=' * 90)
    print(f'✓ 全指标已保存到: {OUT}')
    print(f'  含列: dataset, config, size, {', '.join(METRICS)}')
    print('=' * 90)
if __name__ == '__main__':
    main()
