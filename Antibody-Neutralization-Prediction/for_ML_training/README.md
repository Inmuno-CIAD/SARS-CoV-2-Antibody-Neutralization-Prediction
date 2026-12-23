# Classical machine learning for antibody neutralization classification

This directory contains the classical machine learning implementation used to classify antibody neutralization activity from precomputed sequence-derived embeddings. It supports SVM, Random Forest, XGBoost, LightGBM and KNN classifiers, with optional scaling, dimensionality reduction, feature selection and class balancing.

## Directory structure

```text
classical_ml_training/
├── ml_training/
│   ├── __init__.py
│   ├── io_utils.py
│   ├── metrics.py
│   ├── preprocessing.py
│   └── training.py
├── run_train_example.py
├── requirements.txt
├── .gitignore
└── README.md
```

| File | Purpose |
| --- | --- |
| `ml_training/io_utils.py` | Loads embeddings and labels and aligns them by identifier. |
| `ml_training/metrics.py` | Computes binary classification metrics and writes evaluation tables. |
| `ml_training/preprocessing.py` | Implements optional oversampling, scaling and dimensionality reduction or feature selection. |
| `ml_training/training.py` | Provides the shared training pipeline and classifier-specific wrappers. |
| `run_train_example.py` | Configures and runs the five classifiers using the supplied example settings. |

## Dependencies

The code requires Python 3.9 or later and the libraries listed in `requirements.txt`. This file lists the direct dependencies without pinning their versions. For exact reproducibility, use the package versions associated with the original experimental environment and trained models.

## Input files and configuration

Place this directory directly inside the main research repository. Configure input and output paths using the environment variables below. The example uses `first_test` as the binary label column.

| Environment variable | Description |
| --- | --- |
| `ML_TRAIN_EMB_CSV` | Required path to the training embedding CSV. |
| `ML_VAL_EMB_CSV` | Required path to the validation embedding CSV. |
| `ML_TRAIN_LABEL_CSV` | Training labels CSV; defaults to `datasets/sarscov2_train.csv` relative to the repository root. |
| `ML_VAL_LABEL_CSV` | Validation labels CSV; defaults to `datasets/sarscov2_valid.csv` relative to the repository root. |
| `ML_OUTPUT_DIR` | Output directory; defaults to `results/classical_ml/` relative to the repository root. |

The embedding files must contain the `ID` column and numeric feature columns. The label files must contain the corresponding `ID` and binary label column. Input files should correspond to the intended training and validation splits. The original loader aligns the two tables using an inner join; verify unique identifiers and complete matching before analysis. Datasets and embeddings are not included in this source directory.

## Outputs

For each classifier, the script saves:

- A validation metrics CSV containing accuracy, precision, recall, F1 score, balanced accuracy, Matthews correlation coefficient (MCC), ROC-AUC, average precision and confusion matrix counts.
- A serialized joblib file containing the fitted classifier and its preprocessing pipeline.

The file names follow the existing pattern:

```text
{PREFIX}_{MODEL}_{CONFIG}_val.csv
{PREFIX}_{MODEL}_{CONFIG}_model.joblib
```

The code computes predictions for validation internally but does not export a per-sample prediction CSV. The output prefix identifies the example configuration. The output directory is created if it does not exist.

## Example training script

The `run_train_example.py` script provides an illustrative example of how to train the supported classifiers. Hyperparameters and preprocessing settings can be adjusted according to the embedding representation and experimental configuration. The example is not intended to represent the definitive hyperparameter settings for every model reported in the study.

## Reproducibility

Oversampling, when enabled, is applied only to the training data. Preprocessing is fitted on the training data, and the validation data are used for evaluation. To reproduce the reported results, use the corresponding experimental configuration, data splits, embeddings and software versions.
