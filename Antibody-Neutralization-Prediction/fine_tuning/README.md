# AntiBERTy fine-tuning for antibody neutralization classification

This directory contains the supplied training, embedding-extraction
and inference code. It is intended to accompany the research
manuscript, not to replace the archived datasets, trained
checkpoints or original experimental records.

## Contents

| File or directory | Description |
| --- | --- |
| `antiberty_finetune/` | Training implementation, model heads, data loading, loss and configuration. See its technical README. |
| `inference_finetuned_antiberty/inference.py` | Checkpoint loading, inference, evaluation and embedding utilities. |
| `inference_finetuned_antiberty/predict_original.py` | Original standalone inference implementation, retained for reference. |
| `antiberty_finetune_cnn_cdrs.py` | CNN training entry point for concatenated CDR sequences. |
| `antiberty_finetune_cnn_heavy_light.py` | CNN training entry point for concatenated VH and VL sequences. |
| `extract_embeddings_before_predictions.py` | Backbone embeddings from pretrained AntiBERTy. |
| `predictions_finetuned_antiberty.py` | Evaluation, predictions and embeddings from a supplied checkpoint. |
| `environment.yml` | Original environment export with the machine-specific installation prefix removed. |
| `requirements-portable.txt` | Candidate minimal dependencies, derived from the original environment export; not installation-tested. |

## Repository placement

Place this folder directly inside the repository. By default,
the scripts look for datasets relative to the parent of this
directory; they do not depend on a particular user's home directory.

```text
repository/
├── fine_tuning/
├── datasets/
├── models/
└── results/
```

These are suggested locations, not files included in this archive.
Actual paths can instead be supplied using the environment
variables below.

## Environment

The original environment is retained for provenance. It contains
Linux- and CUDA-specific dependencies and might require adjustment
on other systems.

The portable requirements list is a starting point for a Python
3.12 environment with the corresponding platform-specific
PyTorch distribution.

The original export records Python 3.12.2, AntiBERTy 0.1.3,
PyTorch 2.5.1+cu121 and transformers 4.50.0.

The installed AntiBERTy package supplies its original checkpoint
and vocabulary according to the existing code.

No dependency installation or training has been tested in
preparing this archive.

## File configuration

Set the following environment variables in your shell or IDE
if the default file locations are unsuitable. Relative overrides
are resolved from your current working directory; absolute
overrides on your own machine are also accepted without
editing the source code.

| Variable | Used by | Default or requirement |
| --- | --- | --- |
| `ANTIBERTY_TRAIN_CSV` | CNN training scripts | `datasets/sarscov2_train.csv` |
| `ANTIBERTY_VAL_CSV` | CNN training scripts | `datasets/sarscov2_valid.csv` |
| `ANTIBERTY_UNK_CSV` | Pre-fine-tuning embeddings | `datasets/UNK_processed.csv` |
| `ANTIBERTY_MODEL_DIR` | Both prediction entry points | Required; directory containing the checkpoint and its configuration |
| `ANTIBERTY_TEST_CSV` | Both prediction entry points | Required for the main prediction script; original entry point defaults to `datasets/sarscov2_test.csv` |
| `ANTIBERTY_UNLABELED_CSV` | Both prediction entry points | Optional for the main prediction script; supply the path to an unlabeled dataset when needed |
| `ANTIBERTY_OUTPUT_DIR` | All entry points | Separate directories under `results/` unless overridden |
| `ANTIBERTY_SEQ_COL` | Main prediction script | `heavy_light_sequence` |
| `ANTIBERTY_LABEL_COL` | Main prediction script | `WT_label` |

The public training, validation and test datasets use
`WT_label` as the binary classification label.

## Shared artifacts for publication

The public training, validation and test datasets are
available in the main repository.

Trained model checkpoints and associated publicly available
evaluation artifacts are provided through the accompanying
Zenodo archive.

Keep checkpoints with their matching configuration and
vocabulary/tokenizer files.
