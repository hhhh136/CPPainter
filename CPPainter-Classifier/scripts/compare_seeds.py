import json
import pandas as pd
from pathlib import Path
OUTPUT_DIR = Path('./day4_outputs')
PLM5 = sorted(['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd'])
METRICS = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'mcc', 'auroc', 'auprc']

def load_results(seed):
    f = OUTPUT_DIR / f'results_cppcgm_cv_seed{seed}.json'
    if not f.exists():
        raise FileNotFoundError(f'未找到 {f},请先跑 ensemble_eval_cppcgm_cv.py --seed {seed}')
    return json.load(open(f))

def get_5plm_main(data, voting='weighted', thr='tau_0.5'):
    for r in data['results']:
        if sorted(r['combo']) == PLM5 and r['voting'] == voting:
            return r[thr]
    return None

def find_best_combo(data, voting='weighted', thr='tau_0.5'):
    cands = []
    for r in data['results']:
        if r['voting'] != voting:
            continue
        m = r.get(thr)
        if m is None:
            continue
        cands.append((r['n_models'], '+'.join(r['combo']), m['mcc'], m.get('mcc_std', 0.0)))
    cands.sort(key=lambda x: -x[2])
    return cands[0] if cands else None

def main():
    print('=' * 80)
    print('CPPCGM-Bench 5-fold CV: seed=42 vs seed=3407 对比')
    print('=' * 80)
    try:
        d42 = load_results(42)
        d3407 = load_results(3407)
    except FileNotFoundError as e:
        print(f'✗ {e}')
        return
    print('\n【1】5-PLM MAIN (weighted, tau=0.5)\n')
    print(f'{'Metric':12s} {'seed=42':>22s} {'seed=3407':>22s} {'Δ(42-3407)':>14s}')
    print('-' * 75)
    m42 = get_5plm_main(d42, 'weighted', 'tau_0.5')
    m3407 = get_5plm_main(d3407, 'weighted', 'tau_0.5')
    if m42 and m3407:
        rows = []
        for k in METRICS:
            v42 = m42[k]
            s42 = m42.get(k + '_std', 0.0)
            v3407 = m3407[k]
            s3407 = m3407.get(k + '_std', 0.0)
            delta = v42 - v3407
            print(f'{k:12s}   {v42:.4f} ± {s42:.4f}     {v3407:.4f} ± {s3407:.4f}    {delta:+.4f}')
            rows.append({'metric': k, 'seed42_mean': v42, 'seed42_std': s42, 'seed3407_mean': v3407, 'seed3407_std': s3407, 'delta_42_minus_3407': delta})
    print(f'\n【2】5-PLM MAIN (weighted, tau_best)\n')
    print(f'{'Metric':12s} {'seed=42':>22s} {'seed=3407':>22s} {'Δ(42-3407)':>14s}')
    print('-' * 75)
    m42b = get_5plm_main(d42, 'weighted', 'tau_best')
    m3407b = get_5plm_main(d3407, 'weighted', 'tau_best')
    if m42b and m3407b:
        for k in METRICS:
            v42 = m42b[k]
            s42 = m42b.get(k + '_std', 0.0)
            v3407 = m3407b[k]
            s3407 = m3407b.get(k + '_std', 0.0)
            print(f'{k:12s}   {v42:.4f} ± {s42:.4f}     {v3407:.4f} ± {s3407:.4f}    {v42 - v3407:+.4f}')
    print('\n【3】各 seed 全局最优组合(by MCC,tau_0.5,weighted)\n')
    b42 = find_best_combo(d42)
    b3407 = find_best_combo(d3407)
    print(f'seed=42:   {b42[0]}-PLM {b42[1]:40s} MCC={b42[2]:.4f}±{b42[3]:.4f}')
    print(f'seed=3407: {b3407[0]}-PLM {b3407[1]:40s} MCC={b3407[2]:.4f}±{b3407[3]:.4f}')
    print('\n【4】vs CPPCGM Table 1 (MCC=0.876)\n')
    if m42 and m3407:
        for label, m in [('seed=42', m42), ('seed=3407', m3407)]:
            mcc = m['mcc']
            std = m.get('mcc_std', 0.0)
            diff = mcc - 0.876
            sign = '✓ 超越' if mcc > 0.876 else '✗ 未超越'
            print(f'  {label}:  MCC = {mcc:.4f} ± {std:.4f}  (Δ vs CPPCGM = {diff:+.4f})  {sign}')
    if m42 and m3407:
        df = pd.DataFrame(rows)
        csv_path = OUTPUT_DIR / 'seed_comparison_cppcgm_cv.csv'
        df.to_csv(csv_path, index=False)
        print(f'\n✓ 已保存详细对比到 {csv_path}')
    print('\n' + '=' * 80)
    print('结论建议:')
    print('=' * 80)
    if m42 and m3407:
        d_mcc = abs(m42['mcc'] - m3407['mcc'])
        avg_std = (m42.get('mcc_std', 0) + m3407.get('mcc_std', 0)) / 2
        if d_mcc < avg_std:
            print(f'  两个 seed 的 MCC 差异 ({d_mcc:.4f}) < 平均 std ({avg_std:.4f}),')
            print('  → seed 敏感性低,模型稳健。论文可报告均值±std 或任一 seed。')
        else:
            print(f'  两个 seed 的 MCC 差异 ({d_mcc:.4f}) >= 平均 std ({avg_std:.4f}),')
            print('  → seed 敏感性较高。建议论文同时报告两个 seed 结果。')
if __name__ == '__main__':
    main()
