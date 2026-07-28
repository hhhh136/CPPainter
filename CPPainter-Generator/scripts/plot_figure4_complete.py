import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path
BASE = Path('./results')
RL_DATASETS = {'Known CPPs (n=99)': BASE / 'rlevolve_cellppd99' / 'evolve_log.csv', 'Signal peptides (n=708)': BASE / 'rlevolve_signalp' / 'evolve_log.csv', 'Random-NegProt (n=200)': BASE / 'rlevolve_random200_negprot' / 'evolve_log.csv'}
POOL_KEYS = {'Known CPPs (n=99)': 'cellppd99', 'Signal peptides (n=708)': 'signalp', 'Random-NegProt (n=200)': 'random_negprot'}
ITER_FILE = BASE / 'iter_resolved_evolve' / 'iter_resolved_evolve.json'

def aggregate_rl(csv_path):
    df = pd.read_csv(csv_path)
    agg = df.groupby('step').agg(mean_score=('mean_score', 'mean'), std_score=('mean_score', 'std')).reset_index()
    agg['std_score'] = agg['std_score'].fillna(0)
    return agg
with open(ITER_FILE) as f:
    iter_data = json.load(f)
data = {}
for label, path in RL_DATASETS.items():
    if not path.exists():
        continue
    rl_df = aggregate_rl(path)
    pool_key = POOL_KEYS[label]
    iter_scores = iter_data[pool_key]
    baseline = iter_scores['0']['mean']
    iter_means = [iter_scores[str(i)]['mean'] for i in range(9)]
    iter_stds = [iter_scores[str(i)]['std'] / np.sqrt(iter_scores[str(i)]['n']) for i in range(9)]
    rl_x = (rl_df['step'].values + 8).tolist()
    rl_y = rl_df['mean_score'].values.tolist()
    rl_s = rl_df['std_score'].values.tolist()
    data[label] = {'baseline': baseline, 'iter_x': list(range(0, 9)), 'iter_y': iter_means, 'iter_s': iter_stds, 'rl_x': rl_x, 'rl_y': rl_y, 'rl_s': rl_s}
COLORS = {'Known CPPs (n=99)': '#1E40AF', 'Signal peptides (n=708)': '#059669', 'Random-NegProt (n=200)': '#EA580C'}
fig, ax = plt.subplots(figsize=(7.0, 4.2))
ax.axvspan(-2.5, -0.2, color='#F3F4F6', alpha=0.5, zorder=-10)
ax.axvspan(-0.2, 8, color='#FEF3C7', alpha=0.4, zorder=-10)
ax.axvspan(8, 27.5, color='#DBEAFE', alpha=0.3, zorder=-10)
ax.text(-1.5, 1.06, 'Baseline', fontsize=10, ha='center', va='bottom', color='dimgray', fontweight='bold', transform=ax.get_xaxis_transform())
ax.text(4, 1.06, 'Iter phase (trained Mutator + ESM-2)', fontsize=10, ha='center', va='bottom', color='#92400E', fontweight='bold', transform=ax.get_xaxis_transform())
ax.text(17.5, 1.06, 'RL evolve phase', fontsize=10, ha='center', va='bottom', color='#1E3A8A', fontweight='bold', transform=ax.get_xaxis_transform())
for label, d in data.items():
    color = COLORS[label]
    ax.scatter([-1.5], [d['baseline']], color=color, marker='*', s=280, zorder=20, edgecolors='black', linewidths=0.8)
    ax.plot([-1.5, 0], [d['baseline'], d['iter_y'][0]], color=color, linewidth=0.9, linestyle=':', alpha=0.7)
    ax.plot(d['iter_x'], d['iter_y'], color=color, linewidth=1.7, marker='o', markersize=4.5, markeredgecolor='black', markeredgewidth=0.4, label=label, zorder=5)
    iter_y = np.array(d['iter_y'])
    iter_s = np.array(d['iter_s'])
    ax.fill_between(d['iter_x'], iter_y - iter_s, iter_y + iter_s, color=color, alpha=0.18, edgecolor='none')
    rl_x = np.array(d['rl_x'])
    rl_y = np.array(d['rl_y'])
    rl_s = np.array(d['rl_s'])
    alpha = 0.3
    rl_y_smooth = np.zeros_like(rl_y)
    rl_y_smooth[0] = rl_y[0]
    for i in range(1, len(rl_y)):
        rl_y_smooth[i] = alpha * rl_y[i] + (1 - alpha) * rl_y_smooth[i - 1]
    ax.plot(rl_x, rl_y_smooth, color=color, linewidth=1.9, zorder=5)
    ax.fill_between(rl_x, rl_y - rl_s, rl_y + rl_s, color=color, alpha=0.15, edgecolor='none')
ax.axvline(x=-0.2, color='black', linewidth=0.7, linestyle='--', alpha=0.4)
ax.axvline(x=8, color='black', linewidth=0.7, linestyle='--', alpha=0.4)
ax.set_xlabel('CPPainter-Generator step', fontsize=11)
ax.set_ylabel('Mean $p_{\\mathrm{ens}}(x)$', fontsize=11)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.tick_params(axis='both', labelsize=9, direction='out', length=3, width=0.7)
ax.set_xlim(-3, 28)
xticks = [-1.5, 0, 2, 4, 6, 8, 13, 18, 23, 27]
ax.set_xticks(xticks)
xtick_labels = ['★', 'iter 0', '2', '4', '6', 'iter 8\nstep 0', 'step 5', 'step 10', 'step 15', 'step 19']
ax.set_xticklabels(xtick_labels, fontsize=9)
ax.set_ylim(0.15, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(loc='center right', fontsize=9.5, frameon=True, framealpha=0.95, edgecolor='lightgray', handletextpad=0.5, bbox_to_anchor=(0.99, 0.18))
plt.tight_layout()
OUT_DIR = BASE / 'evaluation'
OUT_DIR.mkdir(exist_ok=True)
for ext in ['svg', 'pdf', 'png']:
    fig.savefig(OUT_DIR / f'Fig4_complete.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight')
print(f'Saved: {OUT_DIR}/Fig4_complete.svg/.pdf/.png')
print(f'\n=== Summary ===')
for label, d in data.items():
    print(f'\n{label}:')
    print(f'  Baseline:    {d['baseline']:.4f}')
    print(f'  Iter 8:      {d['iter_y'][8]:.4f}  (Δ_iter = {d['iter_y'][8] - d['baseline']:+.4f})')
    print(f'  RL step 19:  {d['rl_y'][-1]:.4f}  (Δ_RL  = {d['rl_y'][-1] - d['iter_y'][8]:+.4f})')
    print(f'  Total Δ:     {d['rl_y'][-1] - d['baseline']:+.4f}')
