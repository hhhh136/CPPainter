import pandas as pd
from pathlib import Path
IN = Path('./data/cppainter_gen_pool/CPPainter-GenPool.csv')
OUT = IN.parent / 'CPPainter-GenPool-labeled.csv'

def main():
    df = pd.read_csv(IN)
    print(f'读入: {IN}')
    print(f'  原始列: {list(df.columns)}')
    print(f'  序列数: {len(df)}')
    if 'Sequence' not in df.columns:
        df.columns = ['Sequence'] + list(df.columns[1:])
        print(f"  ⚠ 未找到 'Sequence' 列,已将第一列重命名为 Sequence")
    df['Label'] = 1
    n_empty = df['Sequence'].isna().sum() + (df['Sequence'].astype(str).str.strip() == '').sum()
    if n_empty > 0:
        print(f'  ⚠ 发现 {n_empty} 条空序列,已剔除')
        df = df[df['Sequence'].astype(str).str.strip() != ''].reset_index(drop=True)
    df.to_csv(OUT, index=False)
    print(f'\n✓ 已保存: {OUT}')
    print(f'  列: {list(df.columns)}')
    print(f'  行数: {len(df)} (全部 Label=1)')
    print(f'\n前 3 行预览:')
    print(df.head(3).to_string(index=False))
if __name__ == '__main__':
    main()
