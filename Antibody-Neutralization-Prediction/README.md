# Sequence-based prediction of SARS-CoV-2 antibody neutralization

This repository provides the source code and curated public datasets
for a sequence-based approach to predicting antibody neutralization
activity against ancestral SARS-CoV-2 (WT).

The approach integrates fine-tuned antibody language models
(AntiBERTy-CNN) with classical machine learning classifiers trained
on sequence-derived embeddings.

## Model development

Two sequence representations were used:

- Concatenated heavy and light variable domains (VH+VL).
- Concatenated complementarity-determining regions (CDRs).

AntiBERTy-CNN models were fine-tuned for binary neutralization
classification. Backbone embeddings extracted from the respective
fine-tuned models were used to train five classical machine learning
classifiers for each sequence representation: Support Vector Machine
(SVM), Random Forest (RF), XGBoost (XGB), LightGBM (LGBM), and
K-Nearest Neighbors (KNN).

## Repository structure

| Directory | Description |
| --- | --- |
| `fine_tuning/` | AntiBERTy-CNN training, inference, and embedding extraction. |
| `for_ML_training/` | Classical machine learning training and evaluation using precomputed embeddings. |
| `datasets/` | Public training, validation, and test datasets. |
| `models/` | Documentation for accessing the trained models and associated artifacts. |

See the README files in each directory for implementation details.

## Public datasets

The curated dataset contains 6,907 paired antibody sequences
with experimentally reported neutralization activity against
ancestral SARS-CoV-2.

| Dataset | Number of antibodies |
| --- | ---: |
| Training | 5,526 |
| Validation | 691 |
| Test | 690 |
| **Total** | **6,907** |

The binary classification label is stored in the `WT_label` column
(1 = neutralizing; 0 = non-neutralizing). The datasets also include
paired sequences, sequence representations, CDRs, and literature
provenance in the `Reference` column.

## Software environment

The root `requirements.txt` lists the general dependencies and
versions recorded in the supplied Python 3.12.7 Conda environment.

```bash
python -m pip install -r requirements.txt
```

Fine-tuning and classical machine learning were conducted in
separate software environments. For reproduction of the original
experiments, consult the dependency specifications provided
in the corresponding directories. Install a PyTorch build
appropriate for the operating system and accelerator.

Use the `WT_label` column for training and evaluation with the
public datasets. Configure input and output paths for the downloaded
data, embeddings, and models as described in the module documentation.

## Trained models

The selected AntiBERTy-CNN checkpoints, ten fitted classical
machine learning pipelines, and associated publicly available
evaluation artifacts are provided through the accompanying
Zenodo archive. See the documentation in `models/` for details.

## Data availability

The source code and curated public datasets are provided in this
repository. The private CIAD antibody repertoire and its derived
embeddings and individual predictions are not publicly available.
