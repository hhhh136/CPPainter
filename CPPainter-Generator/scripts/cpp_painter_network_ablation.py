import torch
import torch.nn.functional as F
from typing import List, Tuple
from cpp_painter_network import Agent

class AgentAblation(Agent):

    def __init__(self, *args, ablation_mode: str='full', **kwargs):
        super().__init__(*args, **kwargs)
        assert ablation_mode in {'full', 'no_mutator', 'no_esm'}, f'Invalid ablation_mode: {ablation_mode}'
        self.ablation_mode = ablation_mode
        print(f'[AgentAblation] ablation_mode = {self.ablation_mode}')

    def sample(self, batch_seqs: List[str], iterations: int=8) -> Tuple[List[str], torch.Tensor]:
        B = len(batch_seqs)
        input_ids = self._tokenize(batch_seqs)
        memory = [[batch_seqs[i]] for i in range(B)]
        log_probs_total = torch.zeros(B, device=self.device)
        for ite in range(iterations):
            if self.ablation_mode == 'no_mutator':
                L = input_ids.shape[1]
                att_prob = torch.ones(B, L, device=self.device) / L
            else:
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
            if self.ablation_mode == 'no_esm':
                aa_logits = torch.zeros(B, len(self.aa_token_ids), device=self.device)
                aa_probs = F.softmax(aa_logits / self.temperature, dim=-1)
            else:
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
            log_prob_at_site = log_prob[torch.arange(B, device=self.device), mut_site]
            for b in range(B):
                if new_seqs[b] in memory[b]:
                    log_prob_at_site[b] = log_prob_at_site[b] * 0.5
                else:
                    memory[b].append(new_seqs[b])
            log_probs_total = log_probs_total + log_prob_at_site
        return (new_seqs, log_probs_total)
