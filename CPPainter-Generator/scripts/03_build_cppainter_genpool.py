import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
import pandas as pd
STANDARD_AAS = set('ACDEFGHIKLMNPQRSTVWY')
MIN_LENGTH = 5
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-7s | %(message)s', datefmt='%H:%M:%S', handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger('build_genpool')
SOURCES = [{'name': 'CPPainter-Bench', 'subdir': 'cppainter_bench', 'csv_name': 'CPPainter-Bench.csv'}, {'name': 'CPPCGM-Bench', 'subdir': 'cppcgm_bench', 'csv_name': 'CPPCGM-Bench.csv'}, {'name': 'SiameseCPP-Bench', 'subdir': 'siamesecpp_bench', 'csv_name': 'SiameseCPP-Bench.csv'}, {'name': 'MLCPP2-Bench', 'subdir': 'mlcpp2_bench', 'csv_name': 'MLCPP2-Bench.csv'}]
EXCLUDE = {'name': 'CellPPD-99', 'subdir': 'cellppd_99', 'csv_name': 'CellPPD-99.csv'}

def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def is_clean_sequence(seq: str) -> bool:
    if not isinstance(seq, str) or not seq:
        return False
    return all((c in STANDARD_AAS for c in seq.upper().strip()))

def main():
    parser = argparse.ArgumentParser(description='Build CPPainter-GenPool from positive samples.')
    parser.add_argument('--project-root', type=Path, default=Path('.'))
    args = parser.parse_args()
    project = args.project_root
    classifier_data = project / 'CPPainter-Classifier' / 'data'
    generator_data = project / 'CPPainter-Generator' / 'data'
    log.info('=' * 70)
    log.info('CPPainter Day 1 - Script 03: Build CPPainter-GenPool')
    log.info('=' * 70)
    log.info('Step 1: Collect positives from source datasets')
    log.info('─' * 70)
    collected = {}
    sha_records = {}
    for src in SOURCES:
        src_path = classifier_data / src['subdir'] / src['csv_name']
        if not src_path.exists():
            log.error('Source file missing: %s', src_path)
            log.error('  Run Script 01 (CPPainter-Bench) and Script 02 v3 first.')
            return 1
        df = pd.read_csv(src_path)
        if 'Label' not in df.columns or 'Sequence' not in df.columns:
            log.error('%s: missing Sequence/Label columns', src['name'])
            return 1
        df['Sequence'] = df['Sequence'].astype(str).str.strip().str.upper()
        pos = df[df.Label == 1]
        clean_pos = {s for s in pos.Sequence if is_clean_sequence(s)}
        collected[src['name']] = clean_pos
        sha_records[src['name']] = sha256_of_file(src_path)
        log.info('  %-20s %5d unique positives', src['name'], len(clean_pos))
    log.info('─' * 70)
    log.info('Step 2: Union positives (deduplicate)')
    all_pos = set()
    for seqs in collected.values():
        all_pos |= seqs
    log.info('  Total unique across 4 sources: %d', len(all_pos))
    in_count = {s: 0 for s in all_pos}
    for seqs in collected.values():
        for s in seqs:
            in_count[s] += 1
    n_in_1 = sum((1 for c in in_count.values() if c == 1))
    n_in_2 = sum((1 for c in in_count.values() if c == 2))
    n_in_3 = sum((1 for c in in_count.values() if c == 3))
    n_in_4 = sum((1 for c in in_count.values() if c == 4))
    log.info('  Sources-per-sequence:')
    log.info('    in 1 source:  %d', n_in_1)
    log.info('    in 2 sources: %d', n_in_2)
    log.info('    in 3 sources: %d', n_in_3)
    log.info('    in 4 sources: %d', n_in_4)
    log.info('─' * 70)
    log.info('Step 3: Length filter (MIN_LENGTH = %d)', MIN_LENGTH)
    short = {s for s in all_pos if len(s) < MIN_LENGTH}
    log.info('  Removed %d sequences with length < %d', len(short), MIN_LENGTH)
    all_pos = all_pos - short
    log.info('  After filter: %d', len(all_pos))
    log.info('─' * 70)
    log.info('Step 4: Subtract %s (anti-leakage)', EXCLUDE['name'])
    excl_path = generator_data / EXCLUDE['subdir'] / EXCLUDE['csv_name']
    if not excl_path.exists():
        log.error('Excluded source missing: %s', excl_path)
        return 1
    excl_df = pd.read_csv(excl_path)
    excl_df['Sequence'] = excl_df['Sequence'].astype(str).str.strip().str.upper()
    excl_set = set(excl_df['Sequence'])
    overlap = all_pos & excl_set
    log.info('  CellPPD-99: %d sequences', len(excl_set))
    log.info('  Overlap with pool: %d sequences (will be removed)', len(overlap))
    final_pool = all_pos - excl_set
    sha_excl = sha256_of_file(excl_path)
    log.info('  Final: %d → %d sequences', len(all_pos), len(final_pool))
    log.info('─' * 70)
    log.info('Step 5: Save CPPainter-GenPool')
    out_dir = generator_data / 'cppainter_gen_pool'
    out_dir.mkdir(parents=True, exist_ok=True)
    final_list = sorted(final_pool)
    out_df = pd.DataFrame({'Sequence': final_list})
    out_path = out_dir / 'CPPainter-GenPool.csv'
    out_df.to_csv(out_path, index=False)
    sha_out = sha256_of_file(out_path)
    log.info('  Wrote %d sequences → %s', len(out_df), out_path)
    log.info('  Output SHA256: %s', sha_out)
    lens = out_df.Sequence.str.len()
    log.info('  Length stats: min=%d, max=%d, mean=%.1f, median=%.1f', int(lens.min()), int(lens.max()), float(lens.mean()), float(lens.median()))
    ekrprt_seq = 'EKRPRTAFSSEQLARLKREFNENRYLTTERRRQQLSSELGLNEAQIKIWFQNKRAKIKKST'
    n_ekrprt = (out_df.Sequence == ekrprt_seq).sum()
    log.info('  EKRPRT (Antennapedia) in GenPool: %d %s', n_ekrprt, '(present, as expected from CPPainter-Bench/MLCPP2-Bench)' if n_ekrprt > 0 else '(absent)')
    manifest = {'name': 'CPPainter-GenPool', 'version': 'Day 1 (uses original author data via Script 02)', 'purpose': 'Generator training pool: positives from 4 benchmarks minus CellPPD-99 seeds', 'construction': {'sources': [{'name': src['name'], 'n_positives': len(collected[src['name']]), 'csv_path': str(classifier_data / src['subdir'] / src['csv_name']), 'csv_sha256': sha_records[src['name']]} for src in SOURCES], 'union_size': len(all_pos) + len(short), 'after_length_filter': len(all_pos), 'length_filter_removed': len(short), 'provenance_breakdown': {'in_1_source': n_in_1, 'in_2_sources': n_in_2, 'in_3_sources': n_in_3, 'in_4_sources': n_in_4}, 'excluded': {'name': EXCLUDE['name'], 'csv_path': str(excl_path), 'csv_sha256': sha_excl, 'n': len(excl_set), 'n_overlap_removed': len(overlap)}, 'final_size': len(final_pool)}, 'output': {'path': str(out_path), 'n': len(out_df), 'sha256': sha_out}, 'length_stats': {'min': int(lens.min()), 'max': int(lens.max()), 'mean': float(lens.mean()), 'median': float(lens.median()), 'std': float(lens.std())}, 'ekrprt_in_pool': int(n_ekrprt)}
    manifest_path = out_dir / 'manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    log.info('  Manifest: %s', manifest_path)
    log.info('─' * 70)
    log.info('Done.')
    return 0
if __name__ == '__main__':
    sys.exit(main())
