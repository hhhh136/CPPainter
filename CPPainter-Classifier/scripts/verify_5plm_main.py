import pandas as pd
import numpy as np
from pathlib import Path
CSV = './day4_outputs/ablation_table.csv'
PLM5 = 'esm2_t6+esm2_t12+esm2_t30+protbert+protbert_bfd'
PLM6 = 'esm2_t6+esm2_t12+esm2_t30+protbert+protbert_bfd+protelectra_bfd'
DATASETS = ['cppainter_bench', 'cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']
CPPCGM_BASELINE = {'cppainter_bench': None, 'cppcgm_bench': 0.876, 'siamesecpp_bench': None, 'mlcpp2_bench': 0.664}

def main():
    df = pd.read_csv(CSV)
    print('=' * 78)
    print('ablation_table.csv 查询 — 统一 5-PLM MAIN 配置真实指标')
    print('=' * 78)
    print(f'总行数: {len(df)}')
    print(f'列: {list(df.columns)}')
    print(f'数据集: {sorted(df['dataset'].unique())}')
    print(f'voting: {sorted(df['voting'].unique())}')
    print(f'thr_mode: {sorted(df['thr_mode'].unique())}')
    print(f'n_models: {sorted(df['n_models'].unique())}')
    print('\n' + '=' * 78)
    print('【1】统一配置 5-PLM MAIN (weighted) 在 4 个数据集的真实指标')
    print('=' * 78)
    for ds in DATASETS:
        print(f'\n── {ds} ──')
        sub = df[(df['dataset'] == ds) & (df['combo'] == PLM5) & (df['voting'] == 'weighted')]
        if len(sub) == 0:
            print(f'  ⚠ 未找到 combo={PLM5} voting=weighted')
            alt = df[(df['dataset'] == ds) & (df['n_models'] == 5)]
            print(f'  该数据集 5-model 组合数: {len(alt)},combo 示例:')
            for c in alt['combo'].unique()[:3]:
                print(f'    {c}')
            continue
        for _, r in sub.iterrows():
            base = CPPCGM_BASELINE.get(ds)
            sota = ''
            if base is not None and r['mcc'] > base:
                sota = f'  ★ MCC>{base}(超 CPPCGM)'
            print(f'  [{r['thr_mode']:8s} τ={r['threshold']:.2f}] Acc={r['accuracy']:.4f} Sens={r['recall']:.4f} Spec={r['specificity']:.4f} MCC={r['mcc']:.4f}{sota}')
    print('\n' + '=' * 78)
    print('【2】size ablation(固定 weighted, tau_best)— cppainter_bench')
    print('    用于修正 Table 1:同配置只变 size,看是否真有雷同')
    print('=' * 78)
    sub = df[(df['dataset'] == 'cppainter_bench') & (df['voting'] == 'weighted') & (df['thr_mode'] == 'tau_best')].sort_values('n_models')
    print(f'{'n':>2} {'combo':52s} {'Acc':>7} {'Sens':>7} {'Spec':>7} {'MCC':>7} {'τ':>5}')
    print('-' * 95)
    for n in sorted(sub['n_models'].unique()):
        rows = sub[sub['n_models'] == n].sort_values('mcc', ascending=False)
        if len(rows) == 0:
            continue
        r = rows.iloc[0]
        combo_short = r['combo'][:50]
        print(f'{n:>2} {combo_short:52s} {r['accuracy']:>7.4f} {r['recall']:>7.4f} {r['specificity']:>7.4f} {r['mcc']:>7.4f} {r['threshold']:>5.2f}')
    print('\n' + '=' * 78)
    print('【3】核对 v5 文档 Q19 的可疑数字(Acc 全=0.9732, MCC 全=0.9465)')
    print('=' * 78)
    susp = df[(df['dataset'] == 'cppainter_bench') & (np.isclose(df['mcc'], 0.9465, atol=0.0003) | np.isclose(df['accuracy'], 0.9732, atol=0.0003))]
    print(f'cppainter_bench 中 MCC≈0.9465 或 Acc≈0.9732 的行数: {len(susp)}')
    if len(susp) > 0:
        print('  这些行的真实分布(看是否真雷同还是文档填错):')
        for _, r in susp.head(15).iterrows():
            print(f'    n={r['n_models']} {r['voting']:9s} {r['thr_mode']:8s} τ={r['threshold']:.2f} Acc={r['accuracy']:.4f} MCC={r['mcc']:.4f} combo={r['combo'][:40]}')
    print('\n' + '=' * 78)
    print('【4】修正版主行建议(5-PLM MAIN, weighted)')
    print('=' * 78)
    rows_out = []
    for ds in DATASETS:
        sub = df[(df['dataset'] == ds) & (df['combo'] == PLM5) & (df['voting'] == 'weighted') & (df['thr_mode'] == 'tau_best')]
        if len(sub) == 0:
            sub = df[(df['dataset'] == ds) & (df['combo'] == PLM5) & (df['voting'] == 'weighted')]
        if len(sub) > 0:
            r = sub.sort_values('mcc', ascending=False).iloc[0]
            rows_out.append({'dataset': ds, 'config': '5-PLM MAIN (weighted)', 'tau': round(r['threshold'], 2), 'Acc': round(r['accuracy'], 4), 'Sens': round(r['recall'], 4), 'Spec': round(r['specificity'], 4), 'MCC': round(r['mcc'], 4)})
    out_df = pd.DataFrame(rows_out)
    print(out_df.to_string(index=False))
    out_df.to_csv('./day4_outputs/corrected_5plm_main.csv', index=False)
    print(f'\n✓ 已保存修正版主行到 corrected_5plm_main.csv')
    print('=' * 78)
if __name__ == '__main__':
    main()
