import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
BASE = Path('./results')
DATASETS = {'Known CPPs (n=99)': BASE / 'rlevolve_cellppd99' / 'evolve_log.csv', 'Signal peptides (n=708)': BASE / 'rlevolve_signalp' / 'evolve_log.csv', 'Random-NegProt (n=200)': BASE / 'rlevolve_random200_negprot' / 'evolve_log.csv'}
BASELINES = {'Known CPPs (n=99)': 0.93, 'Signal peptides (n=708)': 0.76, 'Random-NegProt (n=200)': 0.3}

def aggregate_by_step(csv_path):
    df = pd.read_csv(csv_path)
    agg = df.groupby('step').agg(mean_score=('mean_score', 'mean'), std_score=('mean_score', 'std')).reset_index()
    agg['std_score'] = agg['std_score'].fillna(0)
    return agg
print('=' * 70)
print('Figure 4 — RLevolve trajectories')
print('=' * 70)
data = {}
for label, path in DATASETS.items():
    if not path.exists():
        print(f'WARN: missing {path}')
        continue
    data[label] = aggregate_by_step(path)
    a = data[label]
    bsl = BASELINES[label]
    print(f'\n{label}:')
    print(f'  baseline (direct):  {bsl:.4f}')
    print(f'  step 0 (after init): {a['mean_score'].iloc[0]:.4f}')
    print(f'  step {a['step'].iloc[-1]}:                {a['mean_score'].iloc[-1]:.4f}')
    print(f'  Δ from baseline:    +{a['mean_score'].iloc[-1] - bsl:.4f}')
COLORS = {'Known CPPs (n=99)': '#1E40AF', 'Signal peptides (n=708)': '#059669', 'Random-NegProt (n=200)': '#EA580C'}
fig, ax = plt.subplots(figsize=(4.5, 3.4))
for label, agg in data.items():
    x = agg['step'].values
    y = agg['mean_score'].values
    s = agg['std_score'].values
    color = COLORS[label]
    ax.plot(x, y, label=label, color=color, linewidth=1.6)
    ax.fill_between(x, y - s, y + s, color=color, alpha=0.2, edgecolor='none')
    bsl = BASELINES[label]
    ax.scatter([-3], [bsl], color=color, marker='*', s=160, zorder=10, edgecolors='black', linewidths=0.6)
    ax.plot([-3, 0], [bsl, y[0]], color=color, linewidth=0.9, linestyle=':', alpha=0.7)
ax.set_xlabel('RL evolution step', fontsize=10)
ax.set_ylabel('Mean reward, $p_{\\mathrm{ens}}(x)$', fontsize=10)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.tick_params(axis='both', labelsize=9, direction='out', length=3, width=0.7)
ax.set_xlim(-5, 20)
ax.set_xticks([0, 5, 10, 15, 20])
ax.set_ylim(0.15, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.text(-3, 0.13, '★ Baseline\n(direct\nscoring)', fontsize=7, color='dimgray', ha='center', va='top', transform=ax.get_xaxis_transform())
ax.axvline(x=-1, color='grey', linewidth=0.7, linestyle='--', alpha=0.5)
ax.legend(loc='lower right', fontsize=8, frameon=False, handletextpad=0.5)
plt.tight_layout()
OUT_DIR = BASE / 'evaluation'
OUT_DIR.mkdir(exist_ok=True)
for ext in ['svg', 'pdf', 'png']:
    fig.savefig(OUT_DIR / f'Fig4_rlevolve_dynamics.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight')
print(f'\nSaved: {OUT_DIR}/Fig4_rlevolve_dynamics.svg/.pdf/.png')
