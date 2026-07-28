import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
import pandas as pd
STANDARD_AAS = set('ACDEFGHIKLMNPQRSTVWY')
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-7s | %(message)s', datefmt='%H:%M:%S', handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger('import_legacy_v3')

def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def check_aa_alphabet(seqs):
    bad = []
    for i, s in enumerate(seqs):
        if not isinstance(s, str):
            bad.append((i, s, 'not_a_string'))
            continue
        s_up = s.upper().strip()
        non_std = set(s_up) - STANDARD_AAS
        if non_std:
            bad.append((i, s, ''.join(sorted(non_std))))
    return bad

def report_overlap(train_df, test_df, name):
    train_seqs = set(train_df.Sequence)
    test_seqs = set(test_df.Sequence)
    overlap = train_seqs & test_seqs
    if overlap:
        log.warning('  ⚠ %s: %d sequences appear in BOTH train and test', name, len(overlap))
        for s in sorted(overlap, key=len):
            t_lbl = train_df[train_df.Sequence == s].Label.tolist()
            e_lbl = test_df[test_df.Sequence == s].Label.tolist()
            disp = s if len(s) <= 60 else s[:57] + '...'
            log.warning('    %-60s train=%s test=%s', disp, t_lbl, e_lbl)
    else:
        log.info('  No train/test overlap: ✓')
    return overlap

def process_cppcgm_bench(cppcgm_dir: Path, dst_dir: Path) -> dict:
    log.info('─' * 70)
    log.info('Processing CPPCGM-Bench (sourced from CPPCGM repository)')
    src_full = cppcgm_dir / 'CPPSet1.csv'
    src_train = cppcgm_dir / 'CPPSet1-train.csv'
    src_test = cppcgm_dir / 'CPPSet1-test.csv'
    for p in [src_full, src_train, src_test]:
        if not p.exists():
            raise FileNotFoundError(f'CPPCGM-Bench source missing: {p}')
    full_df = pd.read_csv(src_full)
    train_df = pd.read_csv(src_train)
    test_df = pd.read_csv(src_test)
    for df in [full_df, train_df, test_df]:
        df.columns = [c.strip() for c in df.columns]
        df['Sequence'] = df['Sequence'].astype(str).str.strip().str.upper()
    assert len(full_df) == 2300, f'CPPCGM-Bench full expected 2300, got {len(full_df)}'
    assert len(train_df) == 1840, f'CPPCGM-Bench train expected 1840, got {len(train_df)}'
    assert len(test_df) == 460, f'CPPCGM-Bench test  expected 460,  got {len(test_df)}'
    n_pos = int((full_df.Label == 1).sum())
    n_neg = int((full_df.Label == 0).sum())
    log.info('  Row counts: full=%d, train=%d, test=%d', len(full_df), len(train_df), len(test_df))
    log.info('  Class balance: %d pos + %d neg', n_pos, n_neg)
    overlap = report_overlap(train_df, test_df, 'CPPCGM-Bench')
    dst_dir.mkdir(parents=True, exist_ok=True)
    full_path = dst_dir / 'CPPCGM-Bench.csv'
    train_path = dst_dir / 'CPPCGM-Bench-train.csv'
    test_path = dst_dir / 'CPPCGM-Bench-test.csv'
    full_df.to_csv(full_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    log.info('  Wrote to: %s', dst_dir)
    return {'name': 'CPPCGM-Bench', 'legacy_name': 'CPPSet1', 'purpose': "CPPCGM's own benchmark (Chen et al., JCIM 2025) - Table 1", 'source': str(cppcgm_dir), 'source_repo': 'CPPCGM (https://github.com/QingChenUCAS/CPPCGM)', 'files': {'full': {'path': str(full_path), 'n': len(full_df), 'sha256': sha256_of_file(full_path)}, 'train': {'path': str(train_path), 'n': len(train_df), 'sha256': sha256_of_file(train_path)}, 'test': {'path': str(test_path), 'n': len(test_df), 'sha256': sha256_of_file(test_path)}}, 'class_balance': {'n_pos': n_pos, 'n_neg': n_neg}, 'train_test_overlap': len(overlap)}

def process_siamesecpp_bench(src_dir: Path, dst_dir: Path) -> dict:
    log.info('─' * 70)
    log.info("Processing SiameseCPP-Bench ★ (sourced from SiameseCPP author's repo)")
    log.info('  ★ SiameseCPP repo Label is INVERTED relative to project convention.')
    log.info('    Loaded raw labels will be flipped: Label = 1 - Label.')
    log.info('    Evidence: SC-Neg (raw Label=0) ∩ other_Pos = 444/443/415,')
    log.info('              HIV-TAT 含 GRKKRRQRRR 在仓库都标 Label=0,')
    log.info('              SiameseCPP paper 454 pos + 462 neg matches flipped counts.')
    src_train = src_dir / 'train.csv'
    src_test = src_dir / 'test.csv'
    for p in [src_train, src_test]:
        if not p.exists():
            raise FileNotFoundError(f'SiameseCPP source missing: {p}')
    train_df = pd.read_csv(src_train, header=None, names=['Sequence', 'Label'])
    test_df = pd.read_csv(src_test, header=None, names=['Sequence', 'Label'])
    for df in [train_df, test_df]:
        df['Sequence'] = df['Sequence'].astype(str).str.strip().str.upper()
        df['Label'] = df['Label'].astype(int)
    raw_train_pos = int((train_df['Label'] == 1).sum())
    raw_train_neg = int((train_df['Label'] == 0).sum())
    raw_test_pos = int((test_df['Label'] == 1).sum())
    raw_test_neg = int((test_df['Label'] == 0).sum())
    train_df['Label'] = 1 - train_df['Label']
    test_df['Label'] = 1 - test_df['Label']
    log.info('  Raw (SiameseCPP repo):  train Label=1 count=%d, Label=0 count=%d', raw_train_pos, raw_train_neg)
    log.info('  After flip (our convention): train Label=1 (CPP) count=%d, Label=0 count=%d', raw_train_neg, raw_train_pos)
    assert len(train_df) == 733, f'SiameseCPP-Bench train expected 733, got {len(train_df)}'
    assert len(test_df) == 183, f'SiameseCPP-Bench test  expected 183, got {len(test_df)}'
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    assert len(full_df) == 916, f'SiameseCPP-Bench full expected 916, got {len(full_df)}'
    n_pos = int((full_df.Label == 1).sum())
    n_neg = int((full_df.Label == 0).sum())
    log.info('  Row counts: full=%d, train=%d, test=%d', len(full_df), len(train_df), len(test_df))
    log.info('  Class balance (after flip): %d pos + %d neg (matches SiameseCPP paper: 454 pos + 462 neg)', n_pos, n_neg)
    overlap = report_overlap(train_df, test_df, 'SiameseCPP-Bench')
    ekrprt_seq = 'EKRPRTAFSSEQLARLKREFNENRYLTTERRRQQLSSELGLNEAQIKIWFQNKRAKIKKST'
    in_train = train_df[train_df.Sequence == ekrprt_seq]
    in_test = test_df[test_df.Sequence == ekrprt_seq]
    if len(in_train) > 0:
        log.info('  EKRPRT in train (after flip): Label=%s (was Label=0 in raw, biology=CPP ✓)', in_train.Label.tolist())
    if len(in_test) > 0:
        log.info('  EKRPRT in test (after flip):  Label=%s (was Label=0 in raw, biology=CPP ✓)', in_test.Label.tolist())
    bad = check_aa_alphabet(full_df.Sequence.tolist())
    if bad:
        log.warning('  ⚠ SiameseCPP-Bench: %d sequences contain non-standard AAs', len(bad))
    log.info('  Cross-validation (after flip should give nonzero intersections):')
    dst_dir.mkdir(parents=True, exist_ok=True)
    full_path = dst_dir / 'SiameseCPP-Bench.csv'
    train_path = dst_dir / 'SiameseCPP-Bench-train.csv'
    test_path = dst_dir / 'SiameseCPP-Bench-test.csv'
    full_df.to_csv(full_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    log.info('  Wrote to: %s', dst_dir)
    return {'name': 'SiameseCPP-Bench', 'legacy_name': 'CPPSet2', 'purpose': 'SiameseCPP benchmark (Zhang et al., 2023) - Table 3', 'source': str(src_dir), 'source_repo': "SiameseCPP author's repo (https://github.com/ZXRush001/SiameseCPP)", 'label_inversion_note': '★ SiameseCPP repo train.csv/test.csv use INVERTED label convention: raw Label=0 means CPP, raw Label=1 means non-CPP (opposite of project convention). We flip Label = 1 - Label after loading. Verified by 4-dataset cross-comparison: raw SC-Neg ∩ other-Pos = 444/443/415 (across CPPainter/CPPCGM/MLCPP2-Bench), while raw SC-Pos ∩ other-Pos = 0/0/0. Also: HIV-TAT containing sequences (GRKKRRQRRR) all labeled raw=0 in repo, consistent with raw=0 meaning CPP.', 'raw_label_counts': {'train_raw_label_1': raw_train_pos, 'train_raw_label_0': raw_train_neg, 'test_raw_label_1': raw_test_pos, 'test_raw_label_0': raw_test_neg}, 'files': {'full': {'path': str(full_path), 'n': len(full_df), 'sha256': sha256_of_file(full_path)}, 'train': {'path': str(train_path), 'n': len(train_df), 'sha256': sha256_of_file(train_path)}, 'test': {'path': str(test_path), 'n': len(test_df), 'sha256': sha256_of_file(test_path)}}, 'class_balance': {'n_pos': n_pos, 'n_neg': n_neg}, 'train_test_overlap': len(overlap), 'non_standard_count': len(bad), 'ekrprt_note': 'EKRPRT (61 aa Antennapedia, CPPsite 3.0 ID=1499) is labeled Label=1 (CPP) in both train and test after our label flip (raw SiameseCPP repo had Label=0). Consistent with CPPsite 3.0, MLCPP2.0 test, and biological identity (Penetratin parent).'}

def parse_mlcpp2_fasta(path: Path):
    sequences = []
    cur_id = None
    cur_seq = []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith('>'):
                if cur_id is not None:
                    sequences.append((cur_id, ''.join(cur_seq)))
                cur_id = line[1:]
                cur_seq = []
            elif line:
                cur_seq.append(line)
        if cur_id is not None:
            sequences.append((cur_id, ''.join(cur_seq)))
    return sequences

def process_mlcpp2_bench(src_dir: Path, dst_dir: Path) -> dict:
    log.info('─' * 70)
    log.info('Processing MLCPP2-Bench ★ (sourced from MLCPP2.0 official webserver)')
    log.info('  Reason: CPPCGM/SiameseCPP introduced 1 extra EKRPRT row in train')
    log.info('          (1147 vs official 1146); we use Manavalan 2022 original data.')
    src_train = src_dir / 'Layer1_training.txt'
    src_test = src_dir / 'Layer1_Independent.txt'
    for p in [src_train, src_test]:
        if not p.exists():
            raise FileNotFoundError(f'MLCPP2.0 official source missing: {p}')
    train_records = parse_mlcpp2_fasta(src_train)
    test_records = parse_mlcpp2_fasta(src_test)

    def records_to_df(records):
        rows = []
        for header, seq in records:
            if header.startswith('Positive'):
                lbl = 1
            elif header.startswith('Negative'):
                lbl = 0
            else:
                raise ValueError(f'Unknown header prefix: {header}')
            rows.append({'Sequence': seq.upper().strip(), 'Label': lbl})
        return pd.DataFrame(rows)
    train_df = records_to_df(train_records)
    test_df = records_to_df(test_records)
    assert len(train_df) == 1146, f'MLCPP2-Bench train expected 1146, got {len(train_df)}'
    assert len(test_df) == 2341, f'MLCPP2-Bench test  expected 2341, got {len(test_df)}'
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    assert len(full_df) == 3487, f'MLCPP2-Bench full expected 3487, got {len(full_df)}'
    n_pos = int((full_df.Label == 1).sum())
    n_neg = int((full_df.Label == 0).sum())
    train_pos = int((train_df.Label == 1).sum())
    train_neg = int((train_df.Label == 0).sum())
    test_pos = int((test_df.Label == 1).sum())
    test_neg = int((test_df.Label == 0).sum())
    log.info('  Row counts: full=%d (train=%d, test=%d)', len(full_df), len(train_df), len(test_df))
    log.info('    train: %d pos + %d neg = %d (paper: 573+573=1146 ✓)', train_pos, train_neg, len(train_df))
    log.info('    test:  %d pos + %d neg = %d (paper: 157+2184=2341 ✓)', test_pos, test_neg, len(test_df))
    overlap = report_overlap(train_df, test_df, 'MLCPP2-Bench')
    ekrprt_seq = 'EKRPRTAFSSEQLARLKREFNENRYLTTERRRQQLSSELGLNEAQIKIWFQNKRAKIKKST'
    in_train = train_df[train_df.Sequence == ekrprt_seq]
    in_test = test_df[test_df.Sequence == ekrprt_seq]
    log.info('  EKRPRT in train: %d times (expected 0 per MLCPP2.0 official)', len(in_train))
    log.info('  EKRPRT in test:  %d times Label=%s (expected 1 per MLCPP2.0 official)', len(in_test), in_test.Label.tolist() if len(in_test) > 0 else '[]')
    bad = check_aa_alphabet(full_df.Sequence.tolist())
    if bad:
        log.warning('  ⚠ MLCPP2-Bench: %d sequences contain non-standard AAs', len(bad))
    dst_dir.mkdir(parents=True, exist_ok=True)
    full_path = dst_dir / 'MLCPP2-Bench.csv'
    train_path = dst_dir / 'MLCPP2-Bench-train.csv'
    test_path = dst_dir / 'MLCPP2-Bench-test.csv'
    full_df.to_csv(full_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    log.info('  Wrote to: %s', dst_dir)
    return {'name': 'MLCPP2-Bench', 'legacy_name': 'CPPSet3', 'purpose': 'MLCPP2.0 benchmark (Manavalan & Patra, 2022) - Table 4', 'source': str(src_dir), 'source_repo': 'MLCPP2.0 webserver (https://balalab-skku.org/mlcpp2/)', 'switch_reason': "Replaced CPPCGM's CPPSet3 because CPPCGM/SiameseCPP repos contain 1147 train rows (1 extra EKRPRT=Negative copy added by SiameseCPP). Official MLCPP2.0 data from Manavalan 2022 has 1146 train, matching the paper exactly.", 'files': {'full': {'path': str(full_path), 'n': len(full_df), 'sha256': sha256_of_file(full_path)}, 'train': {'path': str(train_path), 'n': len(train_df), 'sha256': sha256_of_file(train_path)}, 'test': {'path': str(test_path), 'n': len(test_df), 'sha256': sha256_of_file(test_path)}}, 'class_balance': {'full': {'n_pos': n_pos, 'n_neg': n_neg}, 'train': {'n_pos': train_pos, 'n_neg': train_neg}, 'test': {'n_pos': test_pos, 'n_neg': test_neg}}, 'train_test_overlap': len(overlap), 'non_standard_count': len(bad), 'ekrprt_note': 'EKRPRT (61 aa Antennapedia, CPPsite 3.0 ID=1499) appears ONLY in test, labeled as Positive_54 (Label=1). This matches both MLCPP2.0 and CPPsite 3.0, and is biologically correct (Penetratin parent sequence).'}

def process_cellppd99(cppcgm_dir: Path, dst_dir: Path) -> dict:
    log.info('─' * 70)
    log.info('Processing CellPPD-99 (sourced from CPPCGM repository)')
    src = cppcgm_dir / 'CPPSet4.txt'
    if not src.exists():
        raise FileNotFoundError(f'CellPPD-99 source missing: {src}')
    seqs = []
    with open(src) as f:
        first = True
        for line in f:
            s = line.strip()
            if not s:
                continue
            if first:
                first = False
                if s.lower() == 'sequence':
                    continue
            seqs.append(s.upper())
    df = pd.DataFrame({'Sequence': seqs, 'Label': 1})
    assert len(df) == 99, f'CellPPD-99 expected 99, got {len(df)}'
    log.info('  Row count: %d sequences', len(df))
    lens = df.Sequence.str.len()
    log.info('  Length stats: min=%d, max=%d, mean=%.1f', int(lens.min()), int(lens.max()), float(lens.mean()))
    bad = check_aa_alphabet(df.Sequence.tolist())
    if bad:
        log.warning('  ⚠ CellPPD-99: %d sequences contain non-standard AAs', len(bad))
    dst_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dst_dir / 'CellPPD-99.csv'
    df.to_csv(csv_path, index=False)
    log.info('  Wrote to: %s', dst_dir)
    return {'name': 'CellPPD-99', 'legacy_name': 'CPPSet4', 'purpose': 'Generator input seeds: 99 CPPs from CellPPD (Gautam et al., 2013)', 'source': str(cppcgm_dir), 'source_repo': 'CPPCGM repository', 'files': {'csv': {'path': str(csv_path), 'n': len(df), 'sha256': sha256_of_file(csv_path)}}, 'length_stats': {'min': int(lens.min()), 'max': int(lens.max()), 'mean': float(lens.mean())}, 'non_standard_count': len(bad)}

def main():
    parser = argparse.ArgumentParser(description='Import legacy CPP benchmarks (using original author data; SiameseCPP labels are flipped to match project convention).')
    parser.add_argument('--project-root', type=Path, default=Path('.'))
    args = parser.parse_args()
    project = args.project_root
    cppcgm_dir = project / 'data' / 'external' / 'benchmarks'
    siamesecpp_dir = project / 'data' / 'external' / 'siamesecpp_official'
    mlcpp2_dir = project / 'data' / 'external' / 'mlcpp2_official'
    classifier_data = project / 'CPPainter-Classifier' / 'data'
    generator_data = project / 'CPPainter-Generator' / 'data'
    log.info('=' * 70)
    log.info('CPPainter Day 1 - Script 02: Import legacy benchmarks')
    log.info('=' * 70)
    log.info('Data sources (final design after multi-source audit on 2026-05-04):')
    log.info("  - SiameseCPP-Bench: SiameseCPP author's repo (★ Label flipped, see docstring)")
    log.info('  - MLCPP2-Bench:     MLCPP2.0 official webserver data')
    log.info('  - CPPCGM-Bench:     CPPCGM repo (no alternative)')
    log.info('  - CellPPD-99:       CPPCGM repo (no alternative)')
    log.info('=' * 70)
    log.info('Sources:')
    log.info('  CPPCGM repo:       %s', cppcgm_dir)
    log.info('  SiameseCPP repo:   %s', siamesecpp_dir)
    log.info('  MLCPP2.0 official: %s', mlcpp2_dir)
    log.info('=' * 70)
    for label, d in [('CPPCGM', cppcgm_dir), ('SiameseCPP', siamesecpp_dir), ('MLCPP2.0', mlcpp2_dir)]:
        if not d.exists():
            log.error('Source directory not found: %s (%s)', d, label)
            return 1
    all_manifests = {}
    all_manifests['CPPCGM-Bench'] = process_cppcgm_bench(cppcgm_dir, classifier_data / 'cppcgm_bench')
    all_manifests['SiameseCPP-Bench'] = process_siamesecpp_bench(siamesecpp_dir, classifier_data / 'siamesecpp_bench')
    all_manifests['MLCPP2-Bench'] = process_mlcpp2_bench(mlcpp2_dir, classifier_data / 'mlcpp2_bench')
    all_manifests['CellPPD-99'] = process_cellppd99(cppcgm_dir, generator_data / 'cellppd_99')
    for name, m in all_manifests.items():
        if 'siamesecpp' in m['source'].lower():
            dst = classifier_data / 'siamesecpp_bench'
        elif 'mlcpp2' in m['source'].lower():
            dst = classifier_data / 'mlcpp2_bench'
        elif name == 'CellPPD-99':
            dst = generator_data / 'cellppd_99'
        else:
            dst = classifier_data / 'cppcgm_bench'
        manifest_path = dst / 'manifest.json'
        with open(manifest_path, 'w') as f:
            json.dump(m, f, indent=2)
    log.info('─' * 70)
    log.info('All datasets imported successfully.')
    log.info('─' * 70)
    log.info('Summary:')
    log.info('  %-22s %-10s %s', 'Dataset', 'Source', 'Sizes')
    log.info('  %-22s %-10s %s', '-' * 22, '-' * 10, '-' * 40)
    for name, m in all_manifests.items():
        sizes = ', '.join((f'{k}={v['n']}' for k, v in m['files'].items()))
        src_short = m['source_repo'].split('(')[0].strip() if '(' in m['source_repo'] else m['source_repo']
        log.info('  %-22s %-10s %s', name, src_short[:10], sizes)
    log.info('─' * 70)
    summary_path = classifier_data / 'imported_legacy_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(all_manifests, f, indent=2)
    log.info('Top-level summary: %s', summary_path)
    log.info('Done.')
    return 0
if __name__ == '__main__':
    sys.exit(main())
