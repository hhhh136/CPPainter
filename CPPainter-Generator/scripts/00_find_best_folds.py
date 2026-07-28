import json
from pathlib import Path
import pandas as pd
PLMS = ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd']
RUNS_ROOT = Path('./runs/cppainter_bench')
OUTPUT_JSON = Path('./configs/best_folds.json')
OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

def find_best_fold_for_plm(plm_name: str) -> tuple[int, float]:
    plm_dir = RUNS_ROOT / plm_name
    if not plm_dir.is_dir():
        raise FileNotFoundError(f'Missing PLM directory: {plm_dir}')
    fold_mccs = {}
    for fold in range(5):
        fold_dir = plm_dir / f'fold{fold}'
        config_json = fold_dir / 'config.json'
        if not config_json.exists():
            print(f'  ⚠ {plm_name}/fold{fold}: no config.json, skipping')
            continue
        with open(config_json) as f:
            cfg = json.load(f)
        val_mcc = None
        for key_path in [['final_metrics', 'mcc'], ['final_metrics', 'val_mcc'], ['best_val_mcc'], ['val_mcc']]:
            obj = cfg
            try:
                for k in key_path:
                    obj = obj[k]
                val_mcc = float(obj)
                break
            except (KeyError, TypeError):
                continue
        if val_mcc is None:
            log_csv = fold_dir / 'train_log.csv'
            if log_csv.exists():
                df = pd.read_csv(log_csv)
                if 'val_mcc' in df.columns:
                    val_mcc = float(df['val_mcc'].max())
        if val_mcc is None:
            print(f'  ⚠ {plm_name}/fold{fold}: could not extract val_mcc, skipping')
            continue
        fold_mccs[fold] = val_mcc
    if not fold_mccs:
        raise RuntimeError(f'No valid folds found for {plm_name}')
    best_fold = max(fold_mccs, key=fold_mccs.get)
    return (best_fold, fold_mccs[best_fold], fold_mccs)

def main():
    print('=' * 70)
    print('Discovering Best Fold for Each of 5 PLMs in CPPainter-Bench')
    print('=' * 70)
    best_folds = {}
    print(f'\n{'PLM':<18} | {'fold 0':<8} | {'fold 1':<8} | {'fold 2':<8} | {'fold 3':<8} | {'fold 4':<8} | {'BEST':<6}')
    print('-' * 80)
    for plm in PLMS:
        best_fold, best_mcc, all_mccs = find_best_fold_for_plm(plm)
        row = f'{plm:<18}'
        for f in range(5):
            mcc = all_mccs.get(f, None)
            if mcc is None:
                row += f' | {'N/A':<8}'
            else:
                marker = ' ★' if f == best_fold else '  '
                row += f' | {mcc:.4f}{marker}'
        row += f' | fold {best_fold}'
        print(row)
        best_folds[plm] = {'best_fold': best_fold, 'best_val_mcc': best_mcc, 'all_fold_mccs': all_mccs, 'ckpt_path': str(RUNS_ROOT / plm / f'fold{best_fold}' / 'checkpoint_best.pt')}
    print('\n' + '=' * 70)
    print('Computing weighted voting weights (normalized inner-val MCC)')
    print('=' * 70)
    total_mcc = sum((d['best_val_mcc'] for d in best_folds.values()))
    print(f'\n{'PLM':<18} | {'best fold':<10} | {'val MCC':<10} | {'weight':<10}')
    print('-' * 55)
    for plm in PLMS:
        w = best_folds[plm]['best_val_mcc'] / total_mcc
        best_folds[plm]['weight'] = w
        print(f'{plm:<18} | fold {best_folds[plm]['best_fold']:<5} | {best_folds[plm]['best_val_mcc']:.4f}     | {w:.4f}')
    print(f'\nSum of weights = {sum((d['weight'] for d in best_folds.values())):.6f} (should be 1.0)')
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(best_folds, f, indent=2)
    print(f'\n✓ Saved to {OUTPUT_JSON}')
    print('=' * 70)
if __name__ == '__main__':
    main()
