# CPPainter-Classifier / Models

This directory holds the trained classifier checkpoints used by the CPPainter 5-PLM ensemble.

---

## Included in the repository

| File                        | Size  | Description                                          |
|:----------------------------|:------|:-----------------------------------------------------|
| `esm2_t6_classifier.pt`     | 29 MB | ESM-2 t6 (8M parameters) fine-tuned for CPP classification |

This file is committed to the git repository and is ready to use out of the box (see the "Quickstart" section of the main `README.md`).

---

## Must be downloaded separately

Four additional classifier checkpoints exceed GitHub's 100 MB per-file limit and are hosted on Google Drive:

| File                            | Size    | Description                                                    |
|:--------------------------------|:--------|:---------------------------------------------------------------|
| `classifier_esm2_t12.pt`        | 128 MB  | ESM-2 t12 (35M parameters) fine-tuned for CPP classification   |
| `classifier_esm2_t30.pt`        | 566 MB  | ESM-2 t30 (150M parameters) fine-tuned for CPP classification  |
| `classifier_protbert.pt`        | 1.6 GB  | ProtBert (420M parameters) fine-tuned for CPP classification   |
| `classifier_protbert_bfd.pt`    | 1.6 GB  | ProtBert-BFD (420M parameters) fine-tuned for CPP classification |

**Total download size: ~3.9 GB**

### Download

All four checkpoints are available in a single Google Drive folder:

**<https://drive.google.com/drive/folders/1CStsm2de6TSII6zUcA_ECceh0s49kUdN?hl=zh-cn>**

### Installation

After downloading, place all four `.pt` files directly into this directory (`CPPainter-Classifier/models/`).

Verify the four files are present with the expected sizes:

    ls -lh CPPainter-Classifier/models/

Expected output:

    -rw-r--r-- 1 user user  29M esm2_t6_classifier.pt          (bundled)
    -rw-r--r-- 1 user user 128M classifier_esm2_t12.pt         (downloaded)
    -rw-r--r-- 1 user user 566M classifier_esm2_t30.pt         (downloaded)
    -rw-r--r-- 1 user user 1.6G classifier_protbert.pt         (downloaded)
    -rw-r--r-- 1 user user 1.6G classifier_protbert_bfd.pt     (downloaded)

---

## Verification (load test)

To confirm each downloaded checkpoint loads correctly, run:

    python -c "
    import torch
    for name in ['esm2_t12', 'esm2_t30', 'protbert', 'protbert_bfd']:
        ckpt = torch.load(
            f'CPPainter-Classifier/models/classifier_{name}.pt',
            map_location='cpu', weights_only=False
        )
        n_params = sum(v.numel() for v in ckpt.values() if hasattr(v, 'numel'))
        print(f'{name}: loaded OK, {n_params/1e6:.1f}M params')
    "

Expected output (approximate parameter counts):

    esm2_t12: loaded OK, 35.4M params
    esm2_t30: loaded OK, 148.8M params
    protbert: loaded OK, 419.9M params
    protbert_bfd: loaded OK, 419.9M params

---

## Notes

- The bundled `esm2_t6_classifier.pt` is sufficient for the quickstart example and for scoring individual sequences on CPU.
- All four larger checkpoints are required to reproduce the full 5-PLM ensemble results reported in the manuscript (see `docs/README.md` for reproduction steps).
- The four larger checkpoints are stored in fp32 (full precision) to preserve exact reproducibility of the reported metrics.

---

## Troubleshooting

**Google Drive download is slow or blocked**
If you cannot access Google Drive from your network, please open a GitHub issue at <https://github.com/hhhh136/CPPainter/issues> or contact the corresponding author to arrange an alternative transfer.

**Checkpoint file is corrupted (torch.load fails)**
The file was not fully downloaded. Delete the file and re-download. For the 1.6 GB ProtBert files, consider using a download manager with resume support.
