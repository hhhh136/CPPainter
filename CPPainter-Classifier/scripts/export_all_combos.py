import pandas as pd
from itertools import combinations
from pathlib import Path
CSV = './day4_outputs/ablation_table.csv'
OUT = './day4_outputs/all_combos_full_metrics.csv'
DS = ['cppainter_bench', 'cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']
DS_LABEL = {'cppainter_bench': 'CPPainter-Bench', 'cppcgm_bench': 'CPPCGM-Bench', 'siamesecpp_bench': 'SiameseCPP-Bench', 'mlcpp2_bench': 'MLCPP2-Bench'}
METRICS = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'auroc', 'auprc']
ALL_PLMS = ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd', 'protelectra_bfd']

def main():
    df = pd.read_csv(CSV)
    print('=' * 80)
    print('组合完整性检查(weighted, tau_0.5)')
    print('=' * 80)
    sub = df[(df['voting'] == 'weighted') & (df['thr_mode'] == 'tau_0.5')]
    for ds in DS:
        d = sub[sub['dataset'] == ds]
        print(f'\n{DS_LABEL[ds]}:')
        for k in [2, 3, 4, 5, 6]:
            n_combos = len(d[d['n_models'] == k])
            from math import comb
            expected = comb(6, k)
            flag = '✓ 完整' if n_combos == expected else f'⚠ 缺 {expected - n_combos}'
            print(f'  {k}-PLM: csv中有 {n_combos} 种 / 理论 C(6,{k})={expected}  {flag}')
    print('\n' + '=' * 80)
    print('导出全部组合(每个数据集 × 每种组合,weighted+tau_0.5)')
    print('=' * 80)
    rows = []
    for ds in DS:
        d = sub[sub['dataset'] == ds]
        for _, r in d.iterrows():
            rows.append({'dataset': DS_LABEL[ds], 'n_models': int(r['n_models']), 'combo': r['combo'], **{m: round(float(r[m]), 4) for m in METRICS}})
    out_df = pd.DataFrame(rows).sort_values(['dataset', 'n_models', 'mcc'], ascending=[True, True, False])
    out_df.to_csv(OUT, index=False)
    print(f'✓ 已保存全部 {len(out_df)} 行(数据集×组合)到:\n  {OUT}')
    for ds in DS:
        print('\n' + '=' * 80)
        print(f'【{DS_LABEL[ds]}】所有组合(按 size,组内按 MCC 降序)')
        print('=' * 80)
        d = out_df[out_df['dataset'] == DS_LABEL[ds]]
        for k in [2, 3, 4, 5, 6]:
            dk = d[d['n_models'] == k]
            print(f'\n  ── {k}-PLM ({len(dk)} 种组合) ──')
            print(f'  {'combo':52s} {'Acc':>7} {'Prec':>7} {'Sens':>7} {'Spec':>7} {'MCC':>7} {'AUROC':>7} {'AUPRC':>7}')
            for _, r in dk.iterrows():
                combo_short = r['combo'].replace('esm2_', '').replace('protbert', 'pb').replace('protelectra_bfd', 'electra')
                print(f'  {combo_short:52s} {r['accuracy']:>7.4f} {r['precision']:>7.4f} {r['recall']:>7.4f} {r['specificity']:>7.4f} {r['mcc']:>7.4f} {r['auroc']:>7.4f} {r['auprc']:>7.4f}')
    print('\n' + '=' * 80)
    print(f'✓ 完成。机器可读完整表: {OUT}')
    print('=' * 80)
if __name__ == '__main__':
    main()
