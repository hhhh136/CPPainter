import pandas as pd
from pathlib import Path
CSV = './day4_outputs/ablation_table.csv'
OUT = Path('./day4_outputs/corrected_tables_tau05')
PLM5 = 'esm2_t6+esm2_t12+esm2_t30+protbert+protbert_bfd'
PLM6 = 'esm2_t6+esm2_t12+esm2_t30+protbert+protbert_bfd+protelectra_bfd'
DS = ['cppainter_bench', 'cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']
DS_LABEL = {'cppainter_bench': 'CPPainter-Bench', 'cppcgm_bench': 'CPPCGM-Bench', 'siamesecpp_bench': 'SiameseCPP-Bench', 'mlcpp2_bench': 'MLCPP2-Bench'}
CPPCGM_BASE = {'cppcgm_bench': 0.876, 'mlcpp2_bench': 0.664}
THR = 'tau_0.5'

def grow(df, ds, combo, voting='weighted', thr=THR):
    sub = df[(df['dataset'] == ds) & (df['combo'] == combo) & (df['voting'] == voting) & (df['thr_mode'] == thr)]
    return sub.iloc[0] if len(sub) else None

def best_at_size(df, ds, n, voting='weighted', thr=THR):
    sub = df[(df['dataset'] == ds) & (df['n_models'] == n) & (df['voting'] == voting) & (df['thr_mode'] == thr)]
    if len(sub) == 0:
        return None
    return sub.sort_values('mcc', ascending=False).iloc[0]

def main():
    df = pd.read_csv(CSV)
    OUT.mkdir(parents=True, exist_ok=True)
    print('=' * 80)
    print('修正版表格 — 全部 tau_0.5 口径(对标 AMPainter reward / CPPCGM argmax)')
    print('=' * 80)
    all_rows = []
    print('\n【Table 1】CPPainter-Bench (Method A, weighted, tau_0.5)')
    print(f'{'Size':>5} {'Acc':>8} {'Sens':>8} {'Spec':>8} {'F1':>8} {'MCC':>8}  Combo')
    print('-' * 80)
    for n in [2, 3, 4, 5, 6]:
        if n == 5:
            r = grow(df, 'cppainter_bench', PLM5)
            star = ' ★ MAIN'
        elif n == 6:
            r = grow(df, 'cppainter_bench', PLM6)
            star = ''
        else:
            r = best_at_size(df, 'cppainter_bench', n)
            star = ''
        if r is None:
            continue
        combo = r['combo'].replace('esm2_', '').replace('protbert', 'pb')[:40]
        print(f'{n:>5} {r['accuracy']:>8.4f} {r['recall']:>8.4f} {r['specificity']:>8.4f} {r['f1']:>8.4f} {r['mcc']:>8.4f}  {combo}{star}')
        all_rows.append({'table': 'T1', 'dataset': 'cppainter_bench', 'size': n, 'acc': r['accuracy'], 'sens': r['recall'], 'spec': r['specificity'], 'f1': r['f1'], 'mcc': r['mcc'], 'combo': r['combo']})
    for ds in ['cppcgm_bench', 'siamesecpp_bench', 'mlcpp2_bench']:
        tnum = {'cppcgm_bench': 2, 'siamesecpp_bench': 3, 'mlcpp2_bench': 4}[ds]
        print(f'\n【Table {tnum}】{DS_LABEL[ds]} (5-PLM MAIN, weighted, tau_0.5)')
        r = grow(df, ds, PLM5)
        if r is not None:
            base = CPPCGM_BASE.get(ds)
            sota = f'  ★ MCC>{base}(超CPPCGM)' if base and r['mcc'] > base else ''
            print(f'  ★ 5-PLM MAIN: Acc={r['accuracy']:.4f} Sens={r['recall']:.4f} Spec={r['specificity']:.4f} F1={r['f1']:.4f} MCC={r['mcc']:.4f}{sota}')
            all_rows.append({'table': f'T{tnum}', 'dataset': ds, 'size': 5, 'acc': r['accuracy'], 'sens': r['recall'], 'spec': r['specificity'], 'f1': r['f1'], 'mcc': r['mcc'], 'combo': PLM5})
        print(f'  size 对照(weighted, tau_0.5):')
        for n in [2, 3, 4, 5, 6]:
            rr = grow(df, ds, PLM5) if n == 5 else best_at_size(df, ds, n)
            if rr is None:
                continue
            mark = ' ★' if n == 5 else ''
            print(f'    {n}-PLM: MCC={rr['mcc']:.4f} (Acc={rr['accuracy']:.4f} Sens={rr['recall']:.4f} Spec={rr['specificity']:.4f}){mark}')
    print(f'\n【7.5 横向对比】统一 5-PLM MAIN, weighted, tau_0.5')
    print(f'{'数据集':<20} {'Acc':>8} {'Sens':>8} {'Spec':>8} {'MCC':>8}  vs CPPCGM')
    print('-' * 75)
    for ds in DS:
        r = grow(df, ds, PLM5)
        if r is None:
            continue
        base = CPPCGM_BASE.get(ds)
        vs = f'★ >{base}' if base and r['mcc'] > base else '—' if base is None else f'<{base}'
        print(f'{DS_LABEL[ds]:<20} {r['accuracy']:>8.4f} {r['recall']:>8.4f} {r['specificity']:>8.4f} {r['mcc']:>8.4f}  {vs}')
    pd.DataFrame(all_rows).to_csv(OUT / 'tau05_all_tables.csv', index=False)
    print(f'\n✓ 已保存到 {OUT / 'tau05_all_tables.csv'}')
    print('=' * 80)
if __name__ == '__main__':
    main()
