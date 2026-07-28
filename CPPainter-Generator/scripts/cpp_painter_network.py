import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import re
from typing import List, Tuple, Optional

class Mutator(nn.Module):

    def __init__(self, seq_length: int=41, hidden: int=128):
        super().__init__()
        self.length = seq_length
        self.hidden = hidden
        self.emb = nn.Embedding(self.length, self.length)
        self.attention_in = nn.Linear(self.length, self.hidden)
        self.attention_out = nn.Linear(self.hidden, self.length)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedding = self.emb(input_ids)
        att = self.attention_in(embedding)
        att = self.attention_out(att)
        att_prob = F.softmax(att, dim=1)
        att_prob = att_prob[:, :, 0]
        return att_prob

def gather_log_probs(log_probs: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if indices.dim() == 1:
        indices = indices.unsqueeze(1)
    return log_probs.gather(1, indices).squeeze(1)

class Agent:
    AA_VOCAB = 'ACDEFGHIKLMNPQRSTVWY'

    def __init__(self, esm_model, esm_tokenizer, max_length: int=41, device: str='cuda', temperature: float=2.0, hidden: int=128):
        self.esm = esm_model
        self.tokenizer = esm_tokenizer
        self.max_length = max_length
        self.device = device
        self.temperature = temperature
        self.mutator = Mutator(seq_length=max_length, hidden=hidden).to(device)
        self.aa_token_ids = torch.tensor([self.tokenizer.convert_tokens_to_ids(aa) for aa in self.AA_VOCAB], dtype=torch.long, device=device)
        self.cls_id = self.tokenizer.cls_token_id
        self.eos_id = self.tokenizer.eos_token_id
        self.pad_id = self.tokenizer.pad_token_id
        self.mask_id = self.tokenizer.mask_token_id
        self.special_ids = {self.cls_id, self.eos_id, self.pad_id, self.mask_id}
        self.special_ids.discard(None)
        for p in self.esm.parameters():
            p.requires_grad_(False)
        self.esm.eval()

    def _tokenize(self, seqs: List[str]) -> torch.Tensor:
        cleaned = [re.sub('[^ACDEFGHIKLMNPQRSTVWY]', 'X', s.upper()) for s in seqs]
        enc = self.tokenizer(cleaned, padding='max_length', truncation=True, max_length=self.max_length, return_tensors='pt')
        return enc['input_ids'].to(self.device)

    def _decode(self, input_ids: torch.Tensor) -> List[str]:
        seqs = []
        for ids in input_ids:
            valid = [int(t) for t in ids.tolist() if int(t) not in self.special_ids]
            tokens = self.tokenizer.convert_ids_to_tokens(valid)
            seq = ''.join(tokens)
            seqs.append(seq)
        return seqs

    def _valid_position_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = torch.ones_like(input_ids, dtype=torch.bool)
        for sid in self.special_ids:
            if sid is not None:
                mask &= input_ids != sid
        return mask

    def sample(self, batch_seqs: List[str], iterations: int=8) -> Tuple[List[str], torch.Tensor]:
        B = len(batch_seqs)
        input_ids = self._tokenize(batch_seqs)
        memory = [[batch_seqs[i]] for i in range(B)]
        log_probs_total = torch.zeros(B, device=self.device)
        for ite in range(iterations):
            clipped_ids = input_ids.clamp(0, self.max_length - 1)
            att_prob = self.mutator(clipped_ids)
            valid_mask = self._valid_position_mask(input_ids)
            att_prob_masked = att_prob * valid_mask.float()
            row_sums = att_prob_masked.sum(dim=1, keepdim=True).clamp(min=1e-09)
            att_prob_norm = att_prob_masked / row_sums
            log_prob = att_prob.clamp(min=1e-12).log()
            mut_site = torch.multinomial(att_prob_norm, 1).squeeze(1)
            masked_input_ids = input_ids.clone()
            masked_input_ids[torch.arange(B, device=self.device), mut_site] = self.mask_id
            with torch.no_grad():
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    esm_out = self.esm(masked_input_ids).logits
                esm_out = esm_out.float()
            logits_at_mask = esm_out[torch.arange(B, device=self.device), mut_site, :]
            aa_logits = logits_at_mask[:, self.aa_token_ids]
            aa_probs = F.softmax(aa_logits / self.temperature, dim=-1)
            current_aa_ids = input_ids[torch.arange(B, device=self.device), mut_site]
            aa_match = current_aa_ids.unsqueeze(1) == self.aa_token_ids.unsqueeze(0)
            aa_probs = aa_probs * (~aa_match).float()
            row_sums_aa = aa_probs.sum(dim=1, keepdim=True).clamp(min=1e-09)
            aa_probs = aa_probs / row_sums_aa
            new_aa_idx = torch.multinomial(aa_probs, 1).squeeze(1)
            new_aa_token = self.aa_token_ids[new_aa_idx]
            input_ids[torch.arange(B, device=self.device), mut_site] = new_aa_token
            new_seqs = self._decode(input_ids)
            dup_idx = []
            for i in range(B):
                if new_seqs[i] in memory[i]:
                    dup_idx.append(i)
                else:
                    memory[i].append(new_seqs[i])
            if len(dup_idx) > 0:
                dup_idx_t = torch.tensor(dup_idx, dtype=torch.long, device=self.device)
                log_prob[dup_idx_t] *= 0.5
            log_probs_total = log_probs_total + gather_log_probs(log_prob, mut_site)
        final_seqs = self._decode(input_ids)
        return (final_seqs, log_probs_total)

def quick_test():
    print('=' * 70)
    print('Quick test: cpp_painter_network.py Agent + Mutator')
    print('=' * 70)
    from transformers import EsmTokenizer, EsmForMaskedLM
    ESM_PATH = './external/hf_models/esm2_t6_8M_UR50D'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    print(f'Loading ESM-2-t6 MLM from {ESM_PATH} ...')
    tokenizer = EsmTokenizer.from_pretrained(ESM_PATH)
    model = EsmForMaskedLM.from_pretrained(ESM_PATH).to(device)
    model.eval()
    print(f'  Loaded {sum((p.numel() for p in model.parameters())) / 1000000.0:.1f}M params')
    print(f'Creating Agent (max_length=41, T=2.0)...')
    agent = Agent(model, tokenizer, max_length=41, device=device)
    print(f'  Mutator params: {sum((p.numel() for p in agent.mutator.parameters()))}')
    print(f'  Amino acid token IDs in ESM vocab: {agent.aa_token_ids.tolist()}')
    test_seqs = ['RKKRRQRRR', 'AGYLLGKINLKALAALAKKIL', 'MKLLVAALAA']
    print(f'\nInput sequences:')
    for s in test_seqs:
        print(f'  {s} (len={len(s)})')
    print(f'\nRunning Agent.sample(iterations=8) ...')
    new_seqs, log_probs = agent.sample(test_seqs, iterations=8)
    print(f'\nOutput (after 8 mutations):')
    for orig, new in zip(test_seqs, new_seqs):
        print(f'  {orig} → {new} (len={len(new)})')
    print(f'\nLog probs: {log_probs.tolist()}')
    print(f'  (Expect negative values; small magnitude is OK)')
    print(f'\n✓ Agent runs successfully. Ready for Phase 1.3 (func.py + rlloop.py).')
    print('=' * 70)
if __name__ == '__main__':
    quick_test()
