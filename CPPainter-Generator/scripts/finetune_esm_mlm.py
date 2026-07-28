import os
import argparse
import random
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import EsmTokenizer, EsmForMaskedLM

def parse_args():
    p = argparse.ArgumentParser(description='Fine-tune ESM-2 MLM on CPP sequences')
    p.add_argument('--train_file', type=str, default='./data/rl_seeds.txt', help='One sequence per line (CPPainter-GenPool CPPs)')
    p.add_argument('--base_model', type=str, default='./external/hf_models/esm2_t6_8M_UR50D')
    p.add_argument('--output_dir', type=str, default='./generator/models/esm2_t6_8M_CPP_finetuned')
    p.add_argument('--max_length', type=int, default=41)
    p.add_argument('--mlm_prob', type=float, default=0.2, help='Masking probability (AMPainter uses 0.2)')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=0.0003, help='Learning rate (AMPainter uses 3e-4)')
    p.add_argument('--weight_decay', type=float, default=0.0005)
    p.add_argument('--seed', type=int, default=1234)
    return p.parse_args()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
STANDARD_AA = set('ACDEFGHIKLMNPQRSTVWY')

def load_sequences(path):
    seqs = []
    for line in Path(path).read_text().splitlines():
        s = line.strip().upper()
        if s and all((c in STANDARD_AA for c in s)):
            seqs.append(s)
    return seqs

class CPPDataset(Dataset):

    def __init__(self, seqs, tokenizer, max_length):
        self.seqs = seqs
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        enc = self.tokenizer(self.seqs[idx], padding='max_length', truncation=True, max_length=self.max_length, return_tensors='pt')
        return {'input_ids': enc['input_ids'].squeeze(0), 'attention_mask': enc['attention_mask'].squeeze(0)}

def mlm_mask_tokens(input_ids, tokenizer, mlm_prob, device):
    labels = input_ids.clone()
    prob_matrix = torch.full(labels.shape, mlm_prob, device=device)
    special_ids = [tokenizer.cls_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.mask_token_id]
    special_ids = [i for i in special_ids if i is not None]
    special_mask = torch.zeros(labels.shape, dtype=torch.bool, device=device)
    for sid in special_ids:
        special_mask |= input_ids == sid
    prob_matrix.masked_fill_(special_mask, value=0.0)
    masked_indices = torch.bernoulli(prob_matrix).bool()
    labels[~masked_indices] = -100
    indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8, device=device)).bool() & masked_indices
    input_ids[indices_replaced] = tokenizer.mask_token_id
    indices_random = torch.bernoulli(torch.full(labels.shape, 0.5, device=device)).bool() & masked_indices & ~indices_replaced
    aa_token_ids = torch.tensor([tokenizer.convert_tokens_to_ids(aa) for aa in 'ACDEFGHIKLMNPQRSTVWY'], device=device)
    random_aa = aa_token_ids[torch.randint(len(aa_token_ids), labels.shape, device=device)]
    input_ids[indices_random] = random_aa[indices_random]
    return (input_ids, labels)

def main():
    args = parse_args()
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('=' * 70)
    print('Fine-tune ESM-2-t6 MLM on CPP sequences')
    print('=' * 70)
    for k, v in vars(args).items():
        print(f'  {k:<14} = {v}')
    print(f'  device         = {device}')
    print('-' * 70)
    seqs = load_sequences(args.train_file)
    print(f'Loaded {len(seqs)} CPP sequences from {Path(args.train_file).name}')
    lens = [len(s) for s in seqs]
    print(f'  Length: min={min(lens)}, max={max(lens)}, mean={np.mean(lens):.1f}')
    print(f'\nLoading base ESM-2 MLM from {Path(args.base_model).name} ...')
    tokenizer = EsmTokenizer.from_pretrained(args.base_model)
    model = EsmForMaskedLM.from_pretrained(args.base_model).to(device)
    n_params = sum((p.numel() for p in model.parameters()))
    print(f'  Loaded {n_params / 1000000.0:.1f}M params')
    dataset = CPPDataset(seqs, tokenizer, args.max_length)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f'\nStarting fine-tuning ({args.epochs} epochs, {len(loader)} batches/epoch) ...')
    model.train()
    global_step = 0
    for epoch in range(args.epochs):
        epoch_losses = []
        for batch_idx, batch in enumerate(loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            masked_ids, labels = mlm_mask_tokens(input_ids.clone(), tokenizer, args.mlm_prob, device)
            outputs = model(input_ids=masked_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
            global_step += 1
            if batch_idx % 20 == 0:
                print(f'  epoch {epoch} batch {batch_idx:3d}/{len(loader)} | loss={loss.item():.4f}')
        mean_loss = np.mean(epoch_losses)
        print(f'[Epoch {epoch} DONE] mean MLM loss = {mean_loss:.4f}')
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f'\n✓ Fine-tuned model saved to {out_dir}')
    print(f'  → Use it via: --esm_path {out_dir}')
    print('=' * 70)
if __name__ == '__main__':
    main()
