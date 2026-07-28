import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EMB_DIM = 320
ESM_MODEL_CANDIDATES = ['./external/hf_models/esm2_t6_8M_UR50D', './models/esm2_t6_8M_UR50D', os.path.expanduser('~/.cache/huggingface/hub/models--facebook--esm2_t6_8M_UR50D'), 'facebook/esm2_t6_8M_UR50D']

def find_esm_model():
    for p in ESM_MODEL_CANDIDATES:
        if 'huggingface/hub' in p and os.path.isdir(p):
            snap = os.path.join(p, 'snapshots')
            if os.path.isdir(snap):
                for h in os.listdir(snap):
                    cand = os.path.join(snap, h)
                    if os.path.exists(os.path.join(cand, 'config.json')):
                        return cand
        if os.path.isdir(p) and os.path.exists(os.path.join(p, 'config.json')):
            return p
    print('⚠ 未自动找到本地 ESM-2 t6 权重。请手动设置 ESM_MODEL 路径。已尝试:')
    for p in ESM_MODEL_CANDIDATES:
        print(f'    {p}')
    return ESM_MODEL_CANDIDATES[0]
ESM_MODEL = find_esm_model()
GEN_FILE = './results/evaluation/novel_cpps_strict.tsv'
BENCH_DIR = './data'
BENCHES = {'cppainter': f'{BENCH_DIR}/cppainter_bench/CPPainter-Bench.csv', 'cppcgm': f'{BENCH_DIR}/cppcgm_bench/CPPCGM-Bench.csv', 'siamesecpp': f'{BENCH_DIR}/siamesecpp_bench/SiameseCPP-Bench.csv', 'mlcpp2': f'{BENCH_DIR}/mlcpp2_bench/MLCPP2-Bench.csv'}
OUT = './results/evaluation/embeddings_for_tsne.csv'
MAX_PER_CLASS = 1000

def load_sequences():
    gen, known_cpp, non_cpp = ([], [], [])
    df_gen = pd.read_csv(GEN_FILE, sep='\t')
    gen = df_gen['new'].dropna().astype(str).tolist()
    for name, path in BENCHES.items():
        df = pd.read_csv(path)
        seqs = df['Sequence'].astype(str).tolist()
        labels = df['Label'].tolist()
        for s, l in zip(seqs, labels):
            if int(l) == 1:
                known_cpp.append(s)
            else:
                non_cpp.append(s)
    rng = np.random.default_rng(42)

    def dedup_sample(lst, n):
        lst = list(dict.fromkeys(lst))
        if len(lst) > n:
            idx = rng.choice(len(lst), n, replace=False)
            lst = [lst[i] for i in sorted(idx)]
        return lst
    gen = dedup_sample(gen, MAX_PER_CLASS)
    known_cpp = dedup_sample(known_cpp, MAX_PER_CLASS)
    non_cpp = dedup_sample(non_cpp, MAX_PER_CLASS)
    print(f'序列数: 生成CPP={len(gen)}, 已知CPP={len(known_cpp)}, 非CPP={len(non_cpp)}')
    return (gen, known_cpp, non_cpp)

@torch.no_grad()
def embed(seqs, tokenizer, model, batch=32):
    out = []
    for i in range(0, len(seqs), batch):
        chunk = seqs[i:i + batch]
        enc = tokenizer(chunk, return_tensors='pt', padding=True, truncation=True, max_length=64)
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        rep = model(**enc).last_hidden_state
        mask = enc['attention_mask'].unsqueeze(-1).float()
        pooled = (rep * mask).sum(1) / mask.sum(1)
        out.append(pooled.cpu().numpy())
    return np.concatenate(out, axis=0)

def main():
    print(f'Using ESM-2 weights from: {ESM_MODEL}')
    print(f'Loading on {DEVICE} (offline mode) ...')
    tok = AutoTokenizer.from_pretrained(ESM_MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(ESM_MODEL, local_files_only=True).to(DEVICE).eval()
    gen, known_cpp, non_cpp = load_sequences()
    rows = []
    for label, seqs in [('Generated CPP', gen), ('Known CPP', known_cpp), ('Non-CPP', non_cpp)]:
        print(f'Embedding {label} ({len(seqs)}) ...')
        emb = embed(seqs, tok, model)
        for s, e in zip(seqs, emb):
            rows.append({'sequence': s, 'class': label, **{f'emb_{j}': float(e[j]) for j in range(len(e))}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f'✓ 已保存 {len(df)} 条嵌入到: {OUT}')
    print(f'  列: sequence, class, emb_0..emb_{EMB_DIM - 1}')
    print(f'  class 取值: Generated CPP / Known CPP / Non-CPP')
if __name__ == '__main__':
    main()
