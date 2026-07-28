import os
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.manifold import TSNE
from transformers import EsmModel, EsmTokenizer
from tqdm import tqdm
ESM_PATH = './generator/models/esm2_t6_8M_CPP_finetuned'
ROOT = Path('./CPPainter-Generator')
OUT_FILE = ROOT / 'results/evaluation/embeddings_for_tsne_v5.csv'
STRICT_NOVEL = ROOT / 'results/evaluation/novel_cpps_strict.tsv'
GENPOOL = ROOT / 'data/rl_seeds_full.txt'
BENCH = Path('./data/cppainter_bench/CPPainter-Bench.csv')
N_BENCH_NEG = 1000
TSNE_SEED = 42
PERPLEXITY = 30
N_ITER = 1000
BATCH_SIZE = 32
print('=' * 70)
print('Step 1: Loading sequences from 4 sources')
print('=' * 70)
with open(GENPOOL) as f:
    genpool = [line.strip() for line in f if line.strip()]
print(f'  GenPool (Known CPPs):       {len(genpool)} sequences')
df_novel = pd.read_csv(STRICT_NOVEL, sep='\t')
print(f'  Strict-novel TSV columns:   {list(df_novel.columns)}')
seq_col = 'Sequence' if 'Sequence' in df_novel.columns else 'new' if 'new' in df_novel.columns else df_novel.columns[0]
exp_col = next((c for c in df_novel.columns if 'exp' in c.lower()), df_novel.columns[-1])
print(f"  Using seq column='{seq_col}', exp column='{exp_col}'")
novel_records = [(row[seq_col], row[exp_col]) for _, row in df_novel.iterrows()]
print(f'  Strict-novel (Evolved):     {len(novel_records)} sequences')
df_bench = pd.read_csv(BENCH)
neg_seqs = df_bench[df_bench['Label'] == 0]['Sequence'].tolist()
np.random.seed(42)
if len(neg_seqs) > N_BENCH_NEG:
    idx = np.random.choice(len(neg_seqs), N_BENCH_NEG, replace=False)
    neg_seqs = [neg_seqs[i] for i in idx]
print(f'  Non-CPP (Bench negatives):  {len(neg_seqs)} sequences')
records = []
for s in genpool:
    records.append({'id': f'genpool_{s[:12]}', 'group': 'Known CPPs', 'seq': s})
for s, exp in novel_records:
    pool_map = {'cellppd99': 'Evolved CellPPD-99', 'signalp': 'Evolved SignalP', 'random200_negprot': 'Evolved Random-NegProt'}
    label = pool_map.get(exp, f'Evolved {exp}')
    records.append({'id': f'novel_{exp}_{s[:12]}', 'group': label, 'seq': s})
for s in neg_seqs:
    records.append({'id': f'bench_neg_{s[:12]}', 'group': 'Non-CPP', 'seq': s})
print(f'\nTotal sequences: {len(records)}')
group_counts = pd.Series([r['group'] for r in records]).value_counts()
print(f'Group distribution:')
for g, c in group_counts.items():
    print(f'  {g:30s}: {c}')
print('\n' + '=' * 70)
print('Step 2: Extracting ESM-2 (CPP-FT) embeddings')
print('=' * 70)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')
print(f'Loading model: {ESM_PATH}')
tokenizer = EsmTokenizer.from_pretrained(ESM_PATH)
model = EsmModel.from_pretrained(ESM_PATH).to(device).eval()
embeddings = []
with torch.no_grad():
    for i in tqdm(range(0, len(records), BATCH_SIZE), desc='Embedding'):
        batch = records[i:i + BATCH_SIZE]
        seqs = [r['seq'] for r in batch]
        tok = tokenizer(seqs, return_tensors='pt', padding=True, truncation=True, max_length=128).to(device)
        out = model(**tok)
        hidden = out.last_hidden_state
        mask = tok['attention_mask'].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        embeddings.append(pooled.cpu().numpy())
embeddings = np.concatenate(embeddings, axis=0)
print(f'Embedding matrix shape: {embeddings.shape}')
print('\n' + '=' * 70)
print('Step 3: t-SNE projection (1-3 min)')
print('=' * 70)
tsne = TSNE(n_components=2, perplexity=PERPLEXITY, n_iter=N_ITER, random_state=TSNE_SEED, init='pca')
X_2d = tsne.fit_transform(embeddings)
print(f't-SNE output shape: {X_2d.shape}')
out_df = pd.DataFrame(records)
out_df['x'] = X_2d[:, 0]
out_df['y'] = X_2d[:, 1]
out_df = out_df[['id', 'group', 'x', 'y', 'seq']]
out_df.to_csv(OUT_FILE, index=False)
print('\n' + '=' * 70)
print(f'✓ Saved: {OUT_FILE}')
print(f'  Total rows: {len(out_df)}')
print(f'  Columns: {list(out_df.columns)}')
print('=' * 70)
