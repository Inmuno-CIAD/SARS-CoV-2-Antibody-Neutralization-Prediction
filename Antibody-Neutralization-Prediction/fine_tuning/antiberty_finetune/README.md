# AntiBERTy Fine-Tuning Pipeline for Antibody Neutralization

This repository contains a modular and reproducible pipeline for
fine-tuning the AntiBERTy model to predict antibody neutralization
activity from amino acid sequences.

The code is designed for:
- Binary classification (neutralizing vs non-neutralizing antibodies)
- Imbalanced datasets
- Extraction of backbone and head-level embeddings
- Reproducible experiments suitable for scientific publications


## 1. OVERVIEW

The pipeline is based on the AntiBERTy pretrained antibody language model.
A configurable prediction head (MLP or 1D CNN) is attached on top of the
backbone and fine-tuned using supervised labels.

Key features:
- Optional freezing of backbone layers (transfer learning)
- Support for MLP and CNN-based heads
- Focal Loss for imbalanced classification
- Streaming generation of embeddings (memory efficient)
- Automatic checkpointing and metric logging


## 2. PROJECT STRUCTURE

```text
antiberty_finetune/
│
├── antiberty_finetune.py
│   Main class implementing model loading, fine-tuning,
│   evaluation, and embedding extraction.
│
├── neutralization_heads.py
│   Definition of prediction heads:
│   - MLPHead
│   - CNN1DNeutralizationHead
│
├── losses.py
│   Custom loss functions:
│   - FocalLoss
│
├── data_utils.py
│   Dataset and DataLoader utilities:
│   - CSV loading
│   - Optional class balancing
│
├── config.py
│   Global configuration:
│   - Paths to AntiBERTy checkpoint and vocabulary
│   - Timestamp utilities
│
├── __init__.py
│   Marks the directory as a Python package
│
└── README.md
    Project description and usage instructions
```


## 3. MODEL ARCHITECTURE

Backbone:
- AntiBERTy pretrained antibody language model
- Outputs token-level embeddings (B, L, H)

Prediction Heads:
1) MLPHead
   - Masked mean pooling over sequence
   - Configurable number of hidden layers
   - Binary classification output

2) CNN1DNeutralizationHead
   - 1D convolution over sequence dimension
   - Max or average pooling
   - Optional second pooling layer
   - Global average pooling before classification

Loss Function:
- Focal Loss
  - Handles class imbalance
  - Focuses learning on hard-to-classify samples


## 4. EMBEDDINGS

The pipeline supports two types of embeddings:

1) BACKBONE embeddings
   - Mean-pooled AntiBERTy embeddings
   - Can be extracted before and after fine-tuning

2) HEAD embeddings
   - Feature representations just before the final linear layer
   - Only available after fine-tuning

Embeddings are saved using streaming to CSV files to avoid
high memory usage on large datasets.


## 5. REQUIREMENTS

- Python >= 3.9
- PyTorch
- transformers
- antiberty
- scikit-learn
- imbalanced-learn
- pandas
- numpy
- tqdm

GPU (CUDA or Apple MPS) is recommended but not required.


## 6. EXAMPLE USAGE

Example script for fine-tuning with an MLP head:

```python
from antiberty_finetune.antiberty_finetune import AntiBERTy_finetuning
from antiberty_finetune.data_utils import create_dataloaders
import torch.nn as nn

# Paths to labeled CSV files (relative to the repository root)
train_csv = "datasets/sarscov2_train.csv"
val_csv   = "datasets/sarscov2_valid.csv"

# Sequence and label columns
seq_col   = "heavy_light_sequence"
label_col = "WT_label"

# Create dataloaders
train_dl, val_dl, data = create_dataloaders(
    train_csv_path=train_csv,
    val_csv_path=val_csv,
    seq_col=seq_col,
    label_col=label_col,
    batch_size=32
)

# Define MLP head configuration
head_params = {
    "num_hidden_layers": 1,
    "hidden_layer_dims": [128],
    "activation_fn": nn.ReLU,
    "dropout_rate": 0.3
}

# Initialize fine-tuning runner
runner = AntiBERTy_finetuning(
    head_type="mlp",
    head_params=head_params
)

# Train model
results = runner.fine_tune(
    train_dataloader=train_dl,
    val_dataloader=val_dl,
    data=data,
    log_dir="./results",
    epochs=40,
    learning_rate=3e-5,
    patience=3,
    save_embeddings=True
)

print("Training finished.")
```
