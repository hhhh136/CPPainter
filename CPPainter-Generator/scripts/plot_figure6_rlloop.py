import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
BASE = Path('./results')
DATASETS = {'Known CPPs (n=99)': BASE / 'rlloop_known_seeds' / 'train_log.csv', 'Signal peptides (n=708)': BASE / 'rlloop_signalp_seeds' / 'train_log.csv', 'Random peptides (n=200)': BASE / 'rlloop_random_seeds' / 'train_log.csv'}

def aggregate_by_step(csv_path):
    df = pd.read_csv(csv_path)
    print(f'  Read: {csv_path}')
    print(f'  rows={len(df)}, columns={list(df.columns)}')
    agg = df.groupby('step').agg(mean_score=('mean_score', 'mean'), std_score=('mean_score', 'std')).reset_index()
    agg['std_score'] = agg['std_score'].fillna(0)
    return agg
data = {}
for label, path in DATASETS.items():
    assert path.exists(), f'Missing: {path}'
    print(f'\n=== {label} ===')
    data[label] = aggregate_by_step(path)
    a = data[label]
    print(f'  step 0  mean = {a['mean_score'].iloc[0]:.4f}')
    print(f'  step {a['step'].iloc[-1]} mean = {a['mean_score'].iloc[-1]:.4f}')
    print(f'  Delta = {a['mean_score'].iloc[-1] - a['mean_score'].iloc[0]:+.4f}')
COLORS = {'Known CPPs (n=99)': '#1E40AF', 'Signal peptides (n=708)': '#059669', 'Random peptides (n=200)': '#EA580C'}
fig, ax = plt.subplots(figsize=(3.5, 2.8))
for label, agg in data.items():
    x = agg['step'].values
    y = agg['mean_score'].values
    s = agg['std_score'].values
    ax.plot(x, y, label=label, color=COLORS[label], linewidth=1.5)
    ax.fill_between(x, y - s, y + s, color=COLORS[label], alpha=0.2, edgecolor='none')
ax.set_xlabel('RL_loop training step', fontsize=9)
ax.set_ylabel('Mean reward, $p_{\\mathrm{ens}}(x)$', fontsize=9)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.tick_params(axis='both', labelsize=8, direction='out', length=3, width=0.7)
all_y = np.concatenate([d['mean_score'].values for d in data.values()])
y_min = max(0, np.floor(all_y.min() * 20) / 20 - 0.05)
y_max = min(1.0, np.ceil(all_y.max() * 20) / 20 + 0.02)
ax.set_ylim(y_min, y_max)
ax.legend(loc='lower right', fontsize=8, frameon=False, handletextpad=0.5)
plt.tight_layout()
OUT_DIR = BASE / 'evaluation'
OUT_DIR.mkdir(exist_ok=True)
for ext in ['svg', 'pdf', 'png']:
    fig.savefig(OUT_DIR / f'Fig6_rl_training_dynamics.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight')
print(f'\nSaved: {OUT_DIR}/Fig6_rl_training_dynamics.svg/.pdf/.png')
print('\n=== Summary statistics ===')
for label, agg in data.items():
    y0 = agg['mean_score'].iloc[0]
    y_end = agg['mean_score'].iloc[-1]
    print(f'{label:30s}: step 0 = {y0:.4f}, step {len(agg) - 1} = {y_end:.4f}, Delta = {y_end - y0:+.4f}')
