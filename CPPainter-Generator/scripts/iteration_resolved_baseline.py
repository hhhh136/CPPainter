import sys
sys.path.insert(0, 'scripts')
import torch
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path
from transformers import EsmTokenizer, EsmForMaskedLM
from cpp_painter_network import Agent, Mutator
from cpp_painter_func import scoring_function, get_predictor
OUTPUT_DIR = Path('./results/iteration_baseline')
OUTPUT_DIR.mkdir(exist_ok=True)
POOLS = {'known': 'data/rl_seeds_full.txt', 'signalp': 'data/SignalP708.txt', 'random_negprot': 'data/random_pools/random_200_negprot.txt'}
MAX_LENGTH = 41
N_ITER = 8
SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
print('Loading ESM-2 MLM...')
ESM_PATH = './external/hf_models/esm2_t6_8M_UR50D'
tokenizer = EsmTokenizer.from_pretrained(ESM_PATH)
mlm = EsmForMaskedLM.from_pretrained(ESM_PATH).to(DEVICE).eval()
print('Loading 5-PLM classifier...')
predictor = get_predictor(device=DEVICE)

def make_fresh_agent():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    agent = Agent(esm_model=mlm, esm_tokenizer=tokenizer, max_length=MAX_LENGTH, device=DEVICE, temperature=2.0)
    return agent

def score_seqs(seqs, batch_size=64):
    if len(seqs) == 0:
        return np.array([])
    return scoring_function(seqs, batch_size=batch_size)

def iteration_resolved(pool_name, seq_path, batch_size=128):
    print(f'\n{'=' * 60}')
    print(f'Pool: {pool_name}  ({seq_path})')
    print(f'{'=' * 60}')
    with open(seq_path) as f:
        seqs = [l.strip() for l in f if l.strip()]
    n_total = len(seqs)
    print(f'Total sequences: {n_total}')
    print(f'\niter 0 (direct scoring)...')
    iter0_scores = score_seqs(seqs)
    print(f'  mean = {iter0_scores.mean():.4f}, median = {np.median(iter0_scores):.4f}')
    iter_scores = {0: iter0_scores}
    print(f'\nRunning iter 1-{N_ITER} mutations (untrained Mutator + ESM-2)...')
    agent = make_fresh_agent()
    seqs_per_iter = {0: seqs[:]}
    for batch_start in range(0, n_total, batch_size):
        batch_end = min(batch_start + batch_size, n_total)
        batch_seqs = seqs[batch_start:batch_end]
        B = len(batch_seqs)
        input_ids = agent._tokenize(batch_seqs)
        memory = [[batch_seqs[i]] for i in range(B)]
        for ite in range(1, N_ITER + 1):
            clipped_ids = input_ids.clamp(0, MAX_LENGTH - 1)
            att_prob = agent.mutator(clipped_ids)
            valid_mask = agent._valid_position_mask(input_ids)
            att_prob_masked = att_prob * valid_mask.float()
            row_sums = att_prob_masked.sum(dim=1, keepdim=True).clamp(min=1e-09)
            att_prob_norm = att_prob_masked / row_sums
            mut_site = torch.multinomial(att_prob_norm, 1).squeeze(1)
            masked_input_ids = input_ids.clone()
            masked_input_ids[torch.arange(B, device=DEVICE), mut_site] = agent.mask_id
            with torch.no_grad():
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    esm_out = agent.esm(masked_input_ids).logits
                esm_out = esm_out.float()
            logits_at_mask = esm_out[torch.arange(B, device=DEVICE), mut_site, :]
            aa_logits = logits_at_mask[:, agent.aa_token_ids]
            aa_probs = F.softmax(aa_logits / agent.temperature, dim=-1)
            current_aa_ids = input_ids[torch.arange(B, device=DEVICE), mut_site]
            aa_match = current_aa_ids.unsqueeze(1) == agent.aa_token_ids.unsqueeze(0)
            aa_probs = aa_probs * (~aa_match).float()
            row_sums_aa = aa_probs.sum(dim=1, keepdim=True).clamp(min=1e-09)
            aa_probs = aa_probs / row_sums_aa
            new_aa_idx = torch.multinomial(aa_probs, 1).squeeze(1)
            new_aa_token = agent.aa_token_ids[new_aa_idx]
            input_ids[torch.arange(B, device=DEVICE), mut_site] = new_aa_token
            new_seqs_iter_k = agent._decode(input_ids)
            if ite not in seqs_per_iter:
                seqs_per_iter[ite] = []
            seqs_per_iter[ite].extend(new_seqs_iter_k)
    print(f'\nScoring sequences at each iter...')
    for ite in range(1, N_ITER + 1):
        scores = score_seqs(seqs_per_iter[ite])
        iter_scores[ite] = scores
        print(f'  iter {ite}: mean = {scores.mean():.4f}, median = {np.median(scores):.4f}')
    return iter_scores
all_results = {}
for pool_name, seq_path in POOLS.items():
    iter_scores = iteration_resolved(pool_name, seq_path)
    all_results[pool_name] = {str(k): {'mean': float(v.mean()), 'std': float(v.std()), 'median': float(np.median(v)), 'n': int(len(v))} for k, v in iter_scores.items()}
output_file = OUTPUT_DIR / 'iteration_baseline_results.json'
with open(output_file, 'w') as f:
    json.dump(all_results, f, indent=2)
print(f'\n✓ Saved: {output_file}')
print(f'\n{'=' * 70}')
print(f'{'Pool':<22} | ' + ' | '.join((f'iter{i:>2}' for i in range(N_ITER + 1))))
print(f'{'-' * 22} | ' + ' | '.join(('-' * 6 for _ in range(N_ITER + 1))))
for pool, scores in all_results.items():
    row = f'{pool:<22} | ' + ' | '.join((f'{scores[str(i)]['mean']:>6.4f}' for i in range(N_ITER + 1)))
    print(row)
