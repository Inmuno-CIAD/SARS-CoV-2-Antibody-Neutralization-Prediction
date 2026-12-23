# Trained models for SARS-CoV-2 antibody neutralization prediction

The trained models and associated publicly available evaluation
artifacts are available through the accompanying Zenodo archive.

## Download

**Zenodo archive:** [https://doi.org/10.5281/zenodo.25548957](https://doi.org/10.5281/zenodo.25548957)

**DOI:** 10.5281/zenodo.25548957

Download the model files from Zenodo and extract any compressed
archives before use. Configure the model paths in the corresponding
scripts to match the extracted files.

## AntiBERTy-CNN models

Two fine-tuned AntiBERTy-CNN models are provided:

- Concatenated heavy and light variable domains (VH+VL).
- Concatenated complementarity-determining regions (CDRs).

Keep each checkpoint with its associated model configuration,
run configuration, tokenizer files, and vocabulary.

## Classical machine learning models

Five classifiers were trained for each sequence representation
using backbone embeddings extracted from the respective
fine-tuned AntiBERTy-CNN models:

- Support Vector Machine (SVM)
- Random Forest (RF)
- XGBoost (XGB)
- LightGBM (LGBM)
- K-Nearest Neighbors (KNN)

The ten fitted machine learning pipelines are provided as
serialized joblib files.

## Data and code availability

The source code and public training, validation, and test datasets
are available in the main GitHub repository.

The trained model files are hosted on Zenodo rather than stored
directly in this repository.
