import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path
BASE = Path('./results')
RL_DATASETS = {'Known CPPs (n=2,741)': BASE / 'rlloop_known_seeds' / 'train_log.csv', 'Signal peptides (n=708)': BASE / 'rlloop_signalp_seeds' / 'train_log.csv', 'Random-NegProt (n=200)': BASE / 'rlloop_random_negprot_seeds' / 'train_log.csv'}
POOL_NAME_MAP = {'Known CPPs (n=2,741)': 'known', 'Signal peptides (n=708)': 'signalp', 'Random-NegProt (n=200)': 'random_negprot'}
ITER_FILE = BASE / 'iteration_baseline' / 'iteration_baseline_results.json'
MAX_RL_STEP = 70
with open(ITER_FILE) as f:
    iter_data = json.load(f)

def aggregate_rl_by_step(csv_path, max_step):
    df = pd.read_csv(csv_path)
    df = df[df['step'] < max_step]
    agg = df.groupby('step').agg(mean_score=('mean_score', 'mean'), std_score=('mean_score', 'std')).reset_index()
    agg['std_score'] = agg['std_score'].fillna(0)
    return agg
print('=' * 70)
print('Figure 4 — Complete trajectory data')
print('=' * 70)
data = {}
for label, path in RL_DATASETS.items():
    if not path.exists():
        print(f'WARN: missing {path}')
        continue
    rl_df = aggregate_rl_by_step(path, MAX_RL_STEP)
    pool_key = POOL_NAME_MAP[label]
    iter_scores = iter_data[pool_key]
    iter_means = [iter_scores[str(i)]['mean'] for i in range(9)]
    iter_stds = [iter_scores[str(i)]['std'] for i in range(9)]
    data[label] = {'iter_x': list(range(-8, 1)), 'iter_y': iter_means, 'iter_s': iter_stds, 'rl_x': list(rl_df['step'].values + 0.0), 'rl_y': list(rl_df['mean_score'].values), 'rl_s': list(rl_df['std_score'].values)}
    print(f'\n{label}:')
    print(f'  Iter phase:')
    print(f'    iter 0 (baseline): {iter_means[0]:.4f}')
    print(f'    iter 8:            {iter_means[8]:.4f}')
    print(f'    Δ_iter:            {iter_means[8] - iter_means[0]:+.4f}')
    print(f'  RL phase:')
    print(f'    step 0:           {rl_df['mean_score'].iloc[0]:.4f}')
    print(f'    step {rl_df['step'].iloc[-1]}:          {rl_df['mean_score'].iloc[-1]:.4f}')
    print(f'    Δ_rl:             {rl_df['mean_score'].iloc[-1] - rl_df['mean_score'].iloc[0]:+.4f}')
    print(f'  Total Δ (baseline → RL end): {rl_df['mean_score'].iloc[-1] - iter_means[0]:+.4f}')
COLORS = {'Known CPPs (n=2,741)': '#1E40AF', 'Signal peptides (n=708)': '#059669', 'Random-NegProt (n=200)': '#EA580C'}
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.axvspan(-8.5, 0, color='#FEF3C7', alpha=0.3, zorder=-10)
ax.axvspan(0, MAX_RL_STEP, color='#DBEAFE', alpha=0.15, zorder=-10)
for label, d in data.items():
    color = COLORS[label]
    ax.plot(d['iter_x'], d['iter_y'], color=color, linewidth=1.5, linestyle='-', marker='o', markersize=3.5, markeredgecolor='black', markeredgewidth=0.3, label=label)
    iter_y_arr = np.array(d['iter_y'])
    iter_s_arr = np.array(d['iter_s'])
    ax.fill_between(d['iter_x'], iter_y_arr - iter_s_arr, iter_y_arr + iter_s_arr, color=color, alpha=0.15, edgecolor='none')
    rl_x = d['rl_x']
    rl_y = d['rl_y']
    rl_s = np.array(d['rl_s'])
    rl_y_arr = np.array(rl_y)
    ax.plot(rl_x, rl_y, color=color, linewidth=1.5, linestyle='-')
    ax.fill_between(rl_x, rl_y_arr - rl_s, rl_y_arr + rl_s, color=color, alpha=0.15, edgecolor='none')
    ax.scatter([-8], [d['iter_y'][0]], color=color, marker='*', s=180, zorder=20, edgecolors='black', linewidths=0.6)
ax.text(-4, 1.04, 'Iteration phase\n(untrained Mutator + ESM-2)', fontsize=8, ha='center', color='#92400E', fontweight='normal', transform=ax.get_xaxis_transform())
ax.text(MAX_RL_STEP / 2, 1.04, 'RL training phase', fontsize=8, ha='center', color='#1E3A8A', fontweight='normal', transform=ax.get_xaxis_transform())
ax.axvline(x=0, color='black', linewidth=0.7, linestyle='--', alpha=0.5)
ax.set_xlabel('CPPainter-Generator step', fontsize=10)
ax.set_ylabel('Mean $p_{\\mathrm{ens}}(x)$', fontsize=10)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.tick_params(axis='both', labelsize=9, direction='out', length=3, width=0.7)
ax.set_xlim(-8.5, MAX_RL_STEP + 1)
xticks = [-8, -4, 0, 10, 20, 30, 40, 50, 60, 70]
ax.set_xticks(xticks)
xtick_labels = []
for x in xticks:
    if x < 0:
        xtick_labels.append(f'iter {x + 8}')
    elif x == 0:
        xtick_labels.append('step 0')
    else:
        xtick_labels.append(f'{x}')
ax.set_xticklabels(xtick_labels, fontsize=8)
ax.set_ylim(0.15, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(loc='lower right', fontsize=8, frameon=False, handletextpad=0.5)
plt.tight_layout()
OUT_DIR = BASE / 'evaluation'
OUT_DIR.mkdir(exist_ok=True)
for ext in ['svg', 'pdf', 'png']:
    fig.savefig(OUT_DIR / f'Fig4_full_trajectory.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight')
print(f'\nSaved: {OUT_DIR}/Fig4_full_trajectory.svg/.pdf/.png')
