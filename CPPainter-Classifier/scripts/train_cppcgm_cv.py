import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
PROJECT_ROOT = Path('.')
CLF_ROOT = PROJECT_ROOT / 'CPPainter-Classifier'
DATA_DIR = CLF_ROOT / 'data'
TRAIN_SCRIPT = CLF_ROOT / 'scripts' / 'train_plm.py'
ORIG_FULL_CSV = DATA_DIR / 'cppcgm_bench' / 'CPPCGM-Bench.csv'
CV_DATASET_NAME = 'cppcgm_bench_cv'
CV_DATA_DIR = DATA_DIR / CV_DATASET_NAME
PLMS = ['esm2_t6', 'esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd']

def setup_cv_dataset():
    CV_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_csv = CV_DATA_DIR / 'CPPCGM-Bench-train.csv'
    test_csv = CV_DATA_DIR / 'CPPCGM-Bench-test.csv'
    if not train_csv.exists():
        shutil.copy(ORIG_FULL_CSV, train_csv)
        print(f'✓ 复制 {ORIG_FULL_CSV.name} → {train_csv}')
    if not test_csv.exists():
        shutil.copy(ORIG_FULL_CSV, test_csv)
        print(f'✓ 复制 {ORIG_FULL_CSV.name} → {test_csv} (占位)')
    return (train_csv, test_csv)

def patch_train_plm_in_memory():
    patched = CLF_ROOT / 'scripts' / 'train_plm_for_cppcgm_cv.py'
    src = TRAIN_SCRIPT.read_text()
    insert_block = '    "cppcgm_bench_cv": {\n        "subdir":   "cppcgm_bench_cv",\n        "train":    "CPPCGM-Bench-train.csv",\n        "test":     "CPPCGM-Bench-test.csv",\n        "is_main":  True,   # 临时:跑 cv 模式严格对齐 CPPCGM 原文协议\n    },\n'
    marker = '    "cppcgm_bench": {'
    if marker not in src:
        raise RuntimeError("找不到 'cppcgm_bench' 配置块,train_plm.py 结构可能已变")
    src_patched = src.replace(marker, insert_block + marker)
    patched.write_text(src_patched)
    print(f'✓ 已生成 patched 训练脚本: {patched}')
    return patched

def run_one_task(patched_script, plm, fold, seed, output_dir, dry_run=False):
    cmd = [sys.executable, str(patched_script), '--plm', plm, '--dataset', CV_DATASET_NAME, '--mode', 'cv', '--fold', str(fold), '--seed', str(seed), '--output-dir', str(output_dir), '--project-root', str(PROJECT_ROOT)]
    print(f'\n[seed={seed}] {plm} / fold{fold} → {output_dir}')
    print('  $ ' + ' '.join(cmd))
    if dry_run:
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / 'train.log'
    t0 = time.time()
    with open(log_file, 'w') as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        print(f'  ✗ 失败({elapsed / 60:.1f}min),日志:{log_file}')
    else:
        print(f'  ✓ 成功({elapsed / 60:.1f}min)')
    return proc.returncode

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True, help='Random seed for StratifiedKFold (e.g., 42 or 3407)')
    parser.add_argument('--plm', choices=PLMS, default=None, help='跑单个 PLM(默认跑全部 5 个)')
    parser.add_argument('--fold', type=int, default=None, help='跑单个 fold(默认跑 0-4)')
    parser.add_argument('--dry-run', action='store_true', help='只打印命令不执行')
    args = parser.parse_args()
    setup_cv_dataset()
    patched_script = patch_train_plm_in_memory()
    plms = [args.plm] if args.plm else PLMS
    folds = [args.fold] if args.fold is not None else list(range(5))
    runs_root = CLF_ROOT / 'runs' / f'cppcgm_bench_cv_seed{args.seed}'
    n_total = len(plms) * len(folds)
    n_done = 0
    n_fail = 0
    t_start = time.time()
    print(f'\n{'=' * 70}')
    print(f'CPPCGM-Bench 5-fold CV 训练 (seed={args.seed})')
    print(f'  PLM:    {plms}')
    print(f'  Fold:   {folds}')
    print(f'  Total:  {n_total} 任务')
    print(f'  输出根: {runs_root}')
    print(f'{'=' * 70}')
    for plm in plms:
        for fold in folds:
            out_dir = runs_root / plm / f'fold{fold}'
            rc = run_one_task(patched_script, plm, fold, args.seed, out_dir, args.dry_run)
            n_done += 1
            if rc != 0:
                n_fail += 1
            print(f'  进度: {n_done}/{n_total} | 失败: {n_fail} | 已用时: {(time.time() - t_start) / 60:.1f}min')
    print(f'\n{'=' * 70}')
    print(f'完成: {n_done}/{n_total},失败 {n_fail}')
    print(f'总时间: {(time.time() - t_start) / 60:.1f} min')
    print(f'输出根: {runs_root}')
    print(f'{'=' * 70}')
if __name__ == '__main__':
    main()
