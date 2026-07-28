import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path
try:
    import torch
    import pandas as pd
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False
PLMS = [{'name': 'ProtBert', 'subdir': 'Rostlab__prot_bert', 'tok_family': 'bert', 'hidden_size': 1024, 'approx_params': '420M'}, {'name': 'ProtBert-BFD', 'subdir': 'Rostlab__prot_bert_bfd', 'tok_family': 'bert', 'hidden_size': 1024, 'approx_params': '420M'}, {'name': 'ProtElectra-BFD', 'subdir': 'Rostlab__prot_electra_discriminator_bfd', 'tok_family': 'bert', 'hidden_size': 1024, 'approx_params': '420M'}, {'name': 'ESM-2 (t6, 8M)', 'subdir': 'esm2_t6_8M_UR50D', 'tok_family': 'esm', 'hidden_size': 320, 'approx_params': '8M'}]
N_BENCH = 16
MAX_LEN = 70
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-7s | %(message)s', datefmt='%H:%M:%S', handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger('verify_4plm')

def aa_to_input(seq: str, family: str) -> str:
    seq_up = seq.upper().strip()
    if family == 'bert':
        return ' '.join(list(seq_up))
    elif family == 'esm':
        return seq_up
    else:
        raise ValueError(f'Unknown tokenizer family: {family}')

def gpu_mem_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated(0) / (1024 * 1024)

def gpu_mem_peak_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated(0) / (1024 * 1024)

def verify_one_plm(spec: dict, hf_root: Path, sample_seqs: list, device) -> dict:
    name = spec['name']
    log.info('─' * 70)
    log.info('Verifying: %s (%s, ~%s params)', name, spec['subdir'], spec['approx_params'])
    plm_dir = hf_root / spec['subdir']
    if not plm_dir.exists():
        return {'name': name, 'ok': False, 'error': f'Model directory not found: {plm_dir}'}
    log.info('  Model dir: %s', plm_dir)
    result = {'name': name, 'subdir': spec['subdir'], 'ok': False, 'details': {}}
    try:
        log.info('  [Test 1/6] Loading tokenizer ...')
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(plm_dir), do_lower_case=False)
        log.info('    ✓ Tokenizer loaded: %s (vocab=%d)', type(tokenizer).__name__, tokenizer.vocab_size)
        result['details']['tokenizer_class'] = type(tokenizer).__name__
        result['details']['vocab_size'] = tokenizer.vocab_size
        log.info('  [Test 2/6] Loading base encoder ...')
        from transformers import AutoModel
        model = AutoModel.from_pretrained(str(plm_dir))
        n_params = sum((p.numel() for p in model.parameters()))
        log.info('    ✓ Base encoder loaded: %s (%.1fM params)', type(model).__name__, n_params / 1000000.0)
        result['details']['model_class'] = type(model).__name__
        result['details']['n_params'] = int(n_params)
        log.info('  [Test 3/6] Loading with SequenceClassification head (num_labels=2) ...')
        from transformers import AutoModelForSequenceClassification
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model_cls = AutoModelForSequenceClassification.from_pretrained(str(plm_dir), num_labels=2)
        log.info('    ✓ Classification model loaded: %s', type(model_cls).__name__)
        result['details']['cls_model_class'] = type(model_cls).__name__
        log.info('  [Test 4/6] Tokenize a real CPPainter-Bench sequence ...')
        sample_seq = sample_seqs[0]
        tok_input = aa_to_input(sample_seq, spec['tok_family'])
        encoded = tokenizer(tok_input, return_tensors='pt', padding='max_length', truncation=True, max_length=MAX_LEN)
        log.info('    ✓ Tokenized seq (len=%d): input_ids shape=%s, first 10 ids=%s', len(sample_seq), list(encoded['input_ids'].shape), encoded['input_ids'][0, :10].tolist())
        result['details']['sample_seq'] = sample_seq
        result['details']['sample_seq_len'] = len(sample_seq)
        log.info('  [Test 5a/6] Forward on CPU ...')
        model_cls.eval()
        with torch.no_grad():
            out = model_cls(**encoded)
        logits = out.logits
        log.info('    ✓ CPU forward OK: logits shape=%s', list(logits.shape))
        assert logits.shape == (1, 2), f'Expected logits shape (1, 2), got {tuple(logits.shape)}'
        if device.type == 'cuda':
            log.info('  [Test 5b/6] Forward on CUDA:0 ...')
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            mem_before = gpu_mem_mb()
            model_cls.to(device)
            mem_after_load = gpu_mem_mb()
            encoded_gpu = {k: v.to(device) for k, v in encoded.items()}
            with torch.no_grad():
                out_gpu = model_cls(**encoded_gpu)
            log.info('    ✓ CUDA forward OK: logits shape=%s', list(out_gpu.logits.shape))
            log.info('    GPU mem: model load = %.0f MB, peak = %.0f MB', mem_after_load - mem_before, gpu_mem_peak_mb())
            result['details']['gpu_model_mb'] = round(mem_after_load - mem_before, 1)
            result['details']['gpu_peak_mb_single'] = round(gpu_mem_peak_mb(), 1)
        else:
            log.warning('  [Test 5b/6] CUDA not available - SKIP GPU forward')
        if device.type == 'cuda':
            log.info('  [Test 6/6] Throughput micro-benchmark (%d seqs)...', N_BENCH)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            seqs_for_bench = sample_seqs[:N_BENCH]
            inputs_for_bench = [aa_to_input(s, spec['tok_family']) for s in seqs_for_bench]
            batch_enc = tokenizer(inputs_for_bench, return_tensors='pt', padding='max_length', truncation=True, max_length=MAX_LEN)
            batch_enc = {k: v.to(device) for k, v in batch_enc.items()}
            with torch.no_grad():
                _ = model_cls(**batch_enc)
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                for _ in range(3):
                    _ = model_cls(**batch_enc)
            torch.cuda.synchronize()
            t_total = time.time() - t0
            seqs_per_sec = N_BENCH * 3 / t_total
            log.info('    ✓ Throughput: %.1f seqs/sec on cuda:0', seqs_per_sec)
            log.info('    GPU peak (batch=%d): %.0f MB', N_BENCH, gpu_mem_peak_mb())
            result['details']['throughput_seqs_per_sec'] = round(seqs_per_sec, 1)
            result['details']['gpu_peak_mb_batch16'] = round(gpu_mem_peak_mb(), 1)
            sec_per_epoch = 4401 / seqs_per_sec
            log.info('    Estimated 1 epoch on 4401 seqs: %.1f sec (%.1f min)', sec_per_epoch, sec_per_epoch / 60)
            result['details']['est_sec_per_epoch_4401'] = round(sec_per_epoch, 1)
        del model, model_cls
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        result['ok'] = True
        log.info('  ✓ %s: ALL TESTS PASSED', name)
        return result
    except Exception as e:
        log.error('  ✗ %s: FAILED with %s', name, type(e).__name__)
        log.error('    Error: %s', str(e))
        log.error('    Traceback:\n%s', traceback.format_exc())
        result['error'] = f'{type(e).__name__}: {e}'
        return result

def main():
    parser = argparse.ArgumentParser(description='Verify all 4 PLMs load + run on RTX 5090 before Day 2 training.')
    parser.add_argument('--project-root', type=Path, default=Path('.'))
    args = parser.parse_args()
    if not HAS_DEPS:
        log.error('Missing required dependencies (torch, pandas).')
        log.error('  Install with: conda activate cppcgm_ampainter')
        return 1
    project = args.project_root
    hf_root = project / 'data' / 'external' / 'hf_models'
    bench_csv = project / 'CPPainter-Classifier' / 'data' / 'cppainter_bench' / 'CPPainter-Bench-train.csv'
    out_report = project / 'CPPainter-Classifier' / 'data' / '4plm_verify_report.json'
    log.info('=' * 70)
    log.info('CPPainter Day 1 - Script 04: Verify 4 PLMs')
    log.info('=' * 70)
    log.info('Project root:   %s', project)
    log.info('HF models root: %s', hf_root)
    log.info('Sample source:  %s', bench_csv)
    log.info('Max length:     %d (matches v4.1 CPPainter-Bench config)', MAX_LEN)
    log.info('Bench batch:    %d', N_BENCH)
    log.info('=' * 70)
    log.info('Environment:')
    log.info('  Python:     %s', sys.version.split()[0])
    log.info('  PyTorch:    %s', torch.__version__)
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        gpu_name = torch.cuda.get_device_name(0)
        gpu_total_mb = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        log.info('  CUDA:       available')
        log.info('  Device:     %s (%.0f MB total)', gpu_name, gpu_total_mb)
    else:
        device = torch.device('cpu')
        log.warning('  CUDA NOT available — falling back to CPU (very slow!)')
    try:
        import transformers
        log.info('  Transformers: %s', transformers.__version__)
    except ImportError:
        log.error('  transformers not installed!')
        return 1
    log.info('─' * 70)
    if not bench_csv.exists():
        log.error('Sample source not found: %s', bench_csv)
        log.error('  Did Script 01 run successfully?')
        return 1
    df = pd.read_csv(bench_csv)
    pos_df = df[df.Label == 1]
    if len(pos_df) < N_BENCH:
        log.error('Not enough positive samples in %s: %d < %d', bench_csv, len(pos_df), N_BENCH)
        return 1
    sample_seqs = pos_df.Sequence.head(N_BENCH).tolist()
    log.info('Loaded %d sample positive sequences from CPPainter-Bench-train.', len(sample_seqs))
    log.info('  Length range: [%d, %d]', min((len(s) for s in sample_seqs)), max((len(s) for s in sample_seqs)))
    results = []
    for spec in PLMS:
        try:
            r = verify_one_plm(spec, hf_root, sample_seqs, device)
        except KeyboardInterrupt:
            log.warning('Interrupted by user.')
            raise
        except Exception as e:
            log.error('Unexpected error verifying %s: %s', spec['name'], e)
            r = {'name': spec['name'], 'ok': False, 'error': f'Unexpected: {type(e).__name__}: {e}'}
        results.append(r)
    log.info('─' * 70)
    log.info('Summary:')
    log.info('─' * 70)
    log.info('%-22s %-6s %-12s %-12s %-12s', 'Model', 'Status', 'Params', 'GPU MB', 'Seq/sec')
    log.info('─' * 70)
    n_ok = 0
    for r in results:
        if r['ok']:
            d = r['details']
            params_str = f'{d['n_params'] / 1000000.0:.1f}M'
            gpu_str = f'{d.get('gpu_peak_mb_batch16', 'n/a')}'
            sps_str = f'{d.get('throughput_seqs_per_sec', 'n/a')}'
            log.info('%-22s %-6s %-12s %-12s %-12s', r['name'], '✓', params_str, gpu_str, sps_str)
            n_ok += 1
        else:
            log.info('%-22s %-6s  %s', r['name'], '✗', r.get('error', 'unknown'))
    log.info('─' * 70)
    log.info('%d / %d PLMs passed all tests.', n_ok, len(results))
    report = {'script': '04_verify_4plm_load.py', 'version': 'v4.1 Day 1', 'device': gpu_name if device.type == 'cuda' else 'cpu', 'torch': torch.__version__, 'results': results, 'n_passed': n_ok, 'n_total': len(results)}
    out_report.parent.mkdir(parents=True, exist_ok=True)
    with open(out_report, 'w') as f:
        json.dump(report, f, indent=2)
    log.info('Report written: %s', out_report)
    if n_ok == len(results):
        log.info('All PLMs verified. Ready for Day 2 training.')
        return 0
    else:
        log.error('Some PLMs failed. Fix before launching Day 2 training.')
        return 1
if __name__ == '__main__':
    sys.exit(main())
