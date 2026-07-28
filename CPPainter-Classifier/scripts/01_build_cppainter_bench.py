import argparse
import hashlib
import json
import logging
import random
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
STANDARD_AAS = set('ACDEFGHIKLMNPQRSTVWY')
MIN_LENGTH = 5
NEG_SAMPLE_SEED = 42
SPLIT_SEED = 42
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-7s | %(message)s', datefmt='%H:%M:%S', handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger('build_bench')

def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def is_clean_sequence(seq: str) -> bool:
    if not isinstance(seq, str) or not seq:
        return False
    s = seq.upper().strip()
    return all((c in STANDARD_AAS for c in s))

def stream_swissprot_fasta(fasta_path: Path):
    cur_id, cur_seq = (None, [])
    with open(fasta_path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith('>'):
                if cur_id is not None:
                    yield (cur_id, ''.join(cur_seq))
                cur_id = line[1:]
                cur_seq = []
            elif line:
                cur_seq.append(line)
        if cur_id is not None:
            yield (cur_id, ''.join(cur_seq))

def build_positives(cppsite_csv: Path):
    log.info('─' * 70)
    log.info('Step 1-4: Build positive samples from CPPsite 3.0')
    log.info('─' * 70)
    df = pd.read_csv(cppsite_csv)
    n0 = len(df)
    log.info('  Step 1: Read CPPsite 3.0 raw entries: %d rows', n0)
    if 'pepseq' not in df.columns:
        raise ValueError(f"Expected column 'pepseq' in {cppsite_csv}, got {list(df.columns)}")
    seqs = df['pepseq'].astype(str).str.strip().str.upper().tolist()
    seen = set()
    deduped = []
    for s in seqs:
        if s not in seen:
            seen.add(s)
            deduped.append(s)
    log.info('  Step 2: After dedupe: %d (%+d)', len(deduped), len(deduped) - n0)
    clean = [s for s in deduped if is_clean_sequence(s)]
    log.info('  Step 3: After non-standard AA filter: %d (%+d)', len(clean), len(clean) - len(deduped))
    long_enough = [s for s in clean if len(s) >= MIN_LENGTH]
    log.info('  Step 4: After length>=%d filter: %d (%+d)', MIN_LENGTH, len(long_enough), len(long_enough) - len(clean))
    return long_enough

def sample_negatives(swissprot_fasta: Path, l_max: int, n_target: int, exclude: set):
    log.info('─' * 70)
    log.info('Step 5-7: Build negative samples from SwissProt')
    log.info('─' * 70)
    log.info('  Step 5: L_max = max(positive lengths) = %d', l_max)
    log.info('  Step 6: Stream SwissProt FASTA and collect candidates ...')
    candidates = []
    for header, seq in stream_swissprot_fasta(swissprot_fasta):
        s = seq.strip().upper()
        if MIN_LENGTH <= len(s) <= l_max and is_clean_sequence(s) and (s not in exclude):
            candidates.append(s)
    log.info('    Candidates collected: %d', len(candidates))
    candidates_sorted = sorted(set(candidates))
    log.info('    Unique candidates: %d', len(candidates_sorted))
    rng = random.Random(NEG_SAMPLE_SEED)
    if len(candidates_sorted) < n_target:
        raise RuntimeError(f'Not enough candidates: {len(candidates_sorted)} < {n_target}')
    sampled = rng.sample(candidates_sorted, n_target)
    log.info('  Step 7: Sampled %d negatives (random_state=%d)', n_target, NEG_SAMPLE_SEED)
    return sampled

def adjust_split_to_4402_1100(train_df: pd.DataFrame, test_df: pd.DataFrame):
    test_neg = test_df[test_df['Label'] == 0]
    if len(test_neg) == 0:
        raise RuntimeError('No negative in test set, cannot perform 4402/1100 adjustment.')
    test_neg_sorted = test_neg.sort_values('Sequence').reset_index(drop=True)
    moved_seq = test_neg_sorted.iloc[0]['Sequence']
    log.info('  Moving 1 negative from test to train:')
    log.info('    Sequence (first %d chars): %s%s', min(50, len(moved_seq)), moved_seq[:50], '...' if len(moved_seq) > 50 else '')
    log.info('    Length: %d', len(moved_seq))
    test_df_new = test_df[test_df['Sequence'] != moved_seq].reset_index(drop=True)
    if len(test_df_new) != len(test_df) - 1:
        idx_to_drop = test_df[test_df['Sequence'] == moved_seq].index[0]
        test_df_new = test_df.drop(idx_to_drop).reset_index(drop=True)
    train_df_new = pd.concat([train_df, pd.DataFrame([{'Sequence': moved_seq, 'Label': 0}])], ignore_index=True)
    return (train_df_new, test_df_new, moved_seq)

def main():
    parser = argparse.ArgumentParser(description='Build CPPainter-Bench from CPPsite 3.0 + SwissProt.')
    parser.add_argument('--project-root', type=Path, default=Path('.'))
    args = parser.parse_args()
    project = args.project_root
    cppsite_csv = project / 'data' / 'external' / 'cppsite3' / 'Natural_CPP3_download.csv'
    swissprot_fasta = project / 'data' / 'external' / 'uniprot_v2' / 'uniprot_sprot.fasta'
    out_dir = project / 'CPPainter-Classifier' / 'data' / 'cppainter_bench'
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info('=' * 70)
    log.info('CPPainter Day 1 - Script 01: Build CPPainter-Bench')
    log.info('=' * 70)
    log.info('Source files:')
    log.info('  CPPsite 3.0:   %s', cppsite_csv)
    log.info('  SwissProt:     %s', swissprot_fasta)
    log.info('Output dir:')
    log.info('  %s', out_dir)
    log.info('Hyperparameters:')
    log.info('  MIN_LENGTH        = %d', MIN_LENGTH)
    log.info('  NEG_SAMPLE_SEED   = %d', NEG_SAMPLE_SEED)
    log.info('  SPLIT_SEED        = %d', SPLIT_SEED)
    log.info('=' * 70)
    for src in [cppsite_csv, swissprot_fasta]:
        if not src.exists():
            log.error('Source file missing: %s', src)
            return 1
    pos_seqs = build_positives(cppsite_csv)
    n_pos = len(pos_seqs)
    log.info('  ✓ Final positive samples: %d', n_pos)
    l_max = max((len(s) for s in pos_seqs))
    pos_set = set(pos_seqs)
    neg_seqs = sample_negatives(swissprot_fasta, l_max, n_pos, pos_set)
    log.info('  ✓ Final negative samples: %d', len(neg_seqs))
    log.info('─' * 70)
    log.info('Step 8: Construct full balanced dataset')
    log.info('─' * 70)
    full_df = pd.DataFrame({'Sequence': pos_seqs + neg_seqs, 'Label': [1] * n_pos + [0] * len(neg_seqs)})
    log.info('  Full dataset: %d sequences (%d pos + %d neg)', len(full_df), n_pos, len(neg_seqs))
    log.info('  Step 8 (sklearn): 8:2 stratified split (random_state=%d)', SPLIT_SEED)
    train_df, test_df = train_test_split(full_df, train_size=0.8, random_state=SPLIT_SEED, stratify=full_df['Label'])
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    train_pos = int((train_df.Label == 1).sum())
    train_neg = int((train_df.Label == 0).sum())
    test_pos = int((test_df.Label == 1).sum())
    test_neg = int((test_df.Label == 0).sum())
    log.info('  sklearn output: train=%d (%d pos + %d neg), test=%d (%d pos + %d neg)', len(train_df), train_pos, train_neg, len(test_df), test_pos, test_neg)
    log.info('─' * 70)
    log.info('Step 9: Adjust split to 4402/1100 (move 1 negative from test → train)')
    log.info('─' * 70)
    train_df, test_df, moved_seq = adjust_split_to_4402_1100(train_df, test_df)
    final_train_pos = int((train_df.Label == 1).sum())
    final_train_neg = int((train_df.Label == 0).sum())
    final_test_pos = int((test_df.Label == 1).sum())
    final_test_neg = int((test_df.Label == 0).sum())
    log.info('  Final: train=%d (%d pos + %d neg), test=%d (%d pos + %d neg)', len(train_df), final_train_pos, final_train_neg, len(test_df), final_test_pos, final_test_neg)
    assert len(train_df) == 4402, f'train expected 4402, got {len(train_df)}'
    assert len(test_df) == 1100, f'test expected 1100, got {len(test_df)}'
    assert final_train_pos == final_train_neg == 2201, f'train should be 2201+2201, got {final_train_pos}+{final_train_neg}'
    assert final_test_pos == final_test_neg == 550, f'test should be 550+550, got {final_test_pos}+{final_test_neg}'
    overlap = set(train_df.Sequence) & set(test_df.Sequence)
    if overlap:
        log.warning('  ⚠ train/test overlap: %d sequences', len(overlap))
    else:
        log.info('  ✓ No train/test overlap')
    log.info('─' * 70)
    log.info('Writing outputs')
    log.info('─' * 70)
    full_path = out_dir / 'CPPainter-Bench.csv'
    train_path = out_dir / 'CPPainter-Bench-train.csv'
    test_path = out_dir / 'CPPainter-Bench-test.csv'
    full_df.to_csv(full_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    log.info('  Written:')
    log.info('    %s (%d rows)', full_path, len(full_df))
    log.info('    %s (%d rows)', train_path, len(train_df))
    log.info('    %s (%d rows)', test_path, len(test_df))
    full_sha = sha256_of_file(full_path)
    train_sha = sha256_of_file(train_path)
    test_sha = sha256_of_file(test_path)
    log.info('  SHA256 (output files):')
    log.info('    %s -> %s', 'CPPainter-Bench.csv', full_sha)
    log.info('    %s -> %s', 'CPPainter-Bench-train.csv', train_sha)
    log.info('    %s -> %s', 'CPPainter-Bench-test.csv', test_sha)
    stats = {'script': '01_build_cppainter_bench.py', 'version': 'Day 1 (4402/1100 adjusted)', 'sources': {'cppsite3': {'path': str(cppsite_csv), 'sha256': sha256_of_file(cppsite_csv)}, 'swissprot': {'path': str(swissprot_fasta), 'sha256': sha256_of_file(swissprot_fasta)}}, 'hyperparameters': {'MIN_LENGTH': MIN_LENGTH, 'NEG_SAMPLE_SEED': NEG_SAMPLE_SEED, 'SPLIT_SEED': SPLIT_SEED, 'L_max': l_max}, 'pipeline_counts': {'step1_raw_cppsite_rows': len(pd.read_csv(cppsite_csv)), 'step2_after_dedupe': len(set(pos_seqs)) if False else None, 'step3_after_nonstd_filter': None, 'step4_after_length_filter': n_pos, 'step5_l_max': l_max, 'step7_n_negatives': len(neg_seqs), 'step8_sklearn_split': {'train': {'total': train_pos + train_neg, 'pos': train_pos, 'neg': train_neg}, 'test': {'total': test_pos + test_neg, 'pos': test_pos, 'neg': test_neg}}, 'step9_adjustment': {'moved_sequence': moved_seq, 'moved_seq_length': len(moved_seq), 'moved_label': 0, 'from': 'test', 'to': 'train', 'rule': 'first negative in test sorted alphabetically by Sequence'}, 'final': {'train': {'total': len(train_df), 'pos': final_train_pos, 'neg': final_train_neg}, 'test': {'total': len(test_df), 'pos': final_test_pos, 'neg': final_test_neg}}}, 'outputs': {'full': {'path': str(full_path), 'n': len(full_df), 'sha256': full_sha}, 'train': {'path': str(train_path), 'n': len(train_df), 'sha256': train_sha}, 'test': {'path': str(test_path), 'n': len(test_df), 'sha256': test_sha}}}
    stats_path = out_dir / 'stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    log.info('  Stats: %s', stats_path)
    log.info('─' * 70)
    log.info('Done.')
    log.info('─' * 70)
    return 0
if __name__ == '__main__':
    sys.exit(main())
