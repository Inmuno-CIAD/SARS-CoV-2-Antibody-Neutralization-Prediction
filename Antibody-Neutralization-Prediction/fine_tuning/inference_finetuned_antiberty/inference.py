#!/usr/bin/env python
# coding: utf-8
"""
AntiBERTy_finetune inference script (prediction + optional evaluation + embedding export)

What this script does:
1) Loads a fine-tuned AntiBERTy checkpoint (backbone + head).
2) Runs prediction on:
   - Labeled TEST CSV (computes metrics + saves predictions)
   - Unlabeled CSV (saves predictions)
3) Exports embeddings (streaming to CSV):
   - BACKBONE embeddings: masked mean pooling over the last-4-layer-averaged hidden states
   - HEAD embeddings (pre-logit):
        * CNN: features after pooling/dropout, before final Linear
        * MLP: features before the last Linear layer
"""
import os
import csv
import json
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import transformers
from antiberty import AntiBERTy

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, matthews_corrcoef
)

# Device setup
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Using device:", DEVICE)

# Model heads
class MLPHead(nn.Module):
    """
    MLP head for binary classification.
    Uses masked mean pooling (if attention_mask is provided) to convert
    token-level embeddings (B, L, H) into a single vector per sequence (B, H).
    """
    def __init__(self, input_dim, num_hidden_layers, hidden_layer_dims, activation_fn, dropout_rate):
        super().__init__()
        layers = []
        current_dim = input_dim
        # SELU works best with AlphaDropout; otherwise standard Dropout
        dropout_layer = nn.AlphaDropout if activation_fn is nn.SELU else nn.Dropout
        # Configurable hidden layers
        for i in range(num_hidden_layers):
            layers.append(nn.Linear(current_dim, hidden_layer_dims[i]))
            layers.append(activation_fn())
            layers.append(dropout_layer(p=dropout_rate))
            current_dim = hidden_layer_dims[i]
 
        # Final layer: binary logits
        layers.append(nn.Linear(current_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x, attention_mask=None):
        # x: (B, L, H)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()  # (B, L, 1)
            x = x * mask
            pooled = x.sum(dim=1) / (mask.sum(dim=1) + 1e-8)  # (B, H)
        else:
            pooled = x.mean(dim=1)  # (B, H)
        return self.mlp(pooled)  # (B, 1)


class CNN1DNeutralizationHead(nn.Module):
    """
    1D CNN head for binary classification.
    Applies optional masking (attention_mask) before convolution.
    """
    def __init__(self, input_dim, num_filters, kernel_size,
                 pooling_strategy="max", add_second_pooling=True, dropout_rate=0.6):
        super().__init__()

        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=num_filters,
                               kernel_size=kernel_size, padding=1)
        self.relu = nn.ReLU()
        self.pool1 = nn.MaxPool1d(2) if pooling_strategy == "max" else nn.AvgPool1d(2)
        self.add_second_pooling = add_second_pooling
        self.pool2 = self.pool1 if add_second_pooling else None
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(num_filters, 1)

    def forward(self, x, attention_mask=None):
        # x: (B, L, H)
        if x.dim() != 3:
            raise ValueError(f"Expected x as (B, L, H), got {x.shape}")

        x = x.permute(0, 2, 1)  # (B, H, L)

        # Mask padding tokens before conv
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).float()  # (B, 1, L)
            x = x * mask

        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool1(x)
        if self.pool2 is not None:
            x = self.pool2(x)
        x = self.dropout(x)
        x = x.mean(dim=2)  # global average pooling -> (B, num_filters)
        return self.fc(x)  # (B, 1)

# Tokenization utilities
def to_antiberty_tokens(seqs):
    """Convert AA sequence strings into AntiBERTy spaced-token format."""
    return [" ".join(list(s)) for s in seqs]

def masked_mean_pooling(hidden_states, attention_mask):
    """Masked mean pooling for backbone embeddings (B, L, H) -> (B, H)."""
    mask = attention_mask.unsqueeze(-1).float() # (B, L, 1)
    return (hidden_states * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)

def load_run_config(model_dir):
    cfg_path = os.path.join(model_dir, "run_config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"run_config.json not found in: {model_dir}")

    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    # minimal validation
    if "head_type" not in cfg or "head_params" not in cfg or "runtime_config" not in cfg:
        raise ValueError("run_config.json must contain: head_type, head_params, runtime_config")

    return cfg

# Load model and tokenizer
def load_trained_model(model_dir):
    """
    Loads:
      - AntiBERTy backbone from model_dir (config + base weights)
      - Attaches the SAME head architecture used in training
      - Loads full checkpoint state_dict (pytorch_model.bin) with strict=True
      - Loads tokenizer from model_dir (preferred) or vocab.txt (fallback)
      - Loads head architecture directly from run_config.json

    Returns a dict-like object with:
      loaded["model"], loaded["tokenizer"], loaded["head_type"], loaded["runtime"]
    where loaded["runtime"] has threshold/batch_size/max_length from run_config.json.
    """
    # Load finetune architecture
    cfg = load_run_config(model_dir)

    head_type = cfg["head_type"]
    head_params = cfg["head_params"]
    rt = cfg["runtime_config"]

    runtime = {
        "threshold": float(rt["threshold"]),
        "batch_size": int(rt["batch_size"]),
        "max_length": int(rt["max_length"]),
    }

    # Load backbone (config + weights)
    model = AntiBERTy.from_pretrained(model_dir).to(DEVICE)

    # Attach head 
    if head_type == "cnn_1D":
        model.neutralization_head = CNN1DNeutralizationHead(
            input_dim=model.config.hidden_size,
            **head_params
        ).to(DEVICE)
    elif head_type == "mlp":
        model.neutralization_head = MLPHead(
            input_dim=model.config.hidden_size,
            **head_params
        ).to(DEVICE)
    else:
        raise ValueError("head_type must be 'cnn_1D' or 'mlp'.")

    # Load full state dict
    state_path = os.path.join(model_dir, "pytorch_model.bin")
    state_dict = torch.load(state_path, map_location=DEVICE)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Load tokenizer
    # Prefer saved tokenizer folder (save_pretrained) if available
    try:
        tokenizer = transformers.BertTokenizer.from_pretrained(model_dir, do_lower_case=False)
    except Exception:
        # Fallback to vocab.txt if that is how it was stored
        vocab_path = os.path.join(model_dir, "vocab.txt")
        tokenizer = transformers.BertTokenizer(vocab_file=vocab_path, do_lower_case=False)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "head_type": head_type,
        "runtime": runtime
    }


# Prediction (labeled or unlabeled)
@torch.no_grad()
def predict_csv(csv_path, output_csv, seq_col, loaded, label_col=None, id_col="ID"):
    """
    Predict probabilities and labels from a CSV.
    - If label_col is provided (TEST), it will include true labels in output. 
    - If label_col is None, it will run unlabeled inference only.
    """
    # Log config from run_config.json
    threshold = loaded["runtime"]["threshold"]
    batch_size = loaded["runtime"]["batch_size"]
    max_length = loaded["runtime"]["max_length"]
    model = loaded["model"]
    tokenizer = loaded["tokenizer"]
    
    df = pd.read_csv(csv_path)
    # DEBUG
    if seq_col not in df.columns:
        raise KeyError(f"seq_col='{seq_col}' not found in {csv_path}")
    if id_col not in df.columns:
        raise KeyError(f"id_col='{id_col}' not found in {csv_path}")
    if label_col is not None and label_col not in df.columns:
        raise KeyError(f"label_col='{label_col}' not found in {csv_path}")

    sequences = df[seq_col].astype(str).tolist()
    ids = df[id_col].astype(str).tolist()

    y_true = None
    if label_col is not None:
        y_true = df[label_col].values.astype(int)
    
    if seq_col not in df.columns:
        raise KeyError(f"seq_col='{seq_col}' not found in {csv_path}")
    if id_col not in df.columns:
        raise KeyError(f"id_col='{id_col}' not found in {csv_path}")
    if label_col is not None and label_col not in df.columns:
        raise KeyError(f"label_col='{label_col}' not found in {csv_path}")


    all_probs, all_preds = [], []

    for i in tqdm(range(0, len(sequences), batch_size), desc="Predicting"):
        batch_seqs = sequences[i:i+batch_size]
        batch_tokens = to_antiberty_tokens(batch_seqs)

        tok = tokenizer(
            batch_tokens,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_length # 512
        )
        tok = {k: v.to(DEVICE) for k, v in tok.items()}

        outputs = model(**tok, output_hidden_states=True)
        # Average last 4 layers
        hs = outputs.hidden_states
        hidden_states = torch.mean(torch.stack(hs[-4:]), dim=0)  # (B, L, H)

        logits = model.neutralization_head(hidden_states, tok["attention_mask"])  # (B,1)
        probs = torch.sigmoid(logits.squeeze(-1)).detach().cpu().numpy()
        preds = (probs > threshold).astype(int)

        all_probs.extend(probs.tolist())
        all_preds.extend(preds.tolist())

    out = pd.DataFrame({
        id_col: ids,
        "prob_neutralizing": all_probs,
        "predicted_label": all_preds
    })
    if y_true is not None:
        out.insert(1, "true_label", y_true)
    
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    out.to_csv(output_csv, index=False)
    print("Saved predictions →", output_csv)

    return out

# Evaluation of labeled prediction
def evaluate_predictions(df_pred, label_col="true_label", prob_col="prob_neutralizing", pred_col="predicted_label"):
    """
    Compute evaluation metrics from a prediction dataframe (labeled).
    Assumes df_pred already contains:
      - true_label (0/1)
      - predicted_label (0/1)
      - prob_neutralizing (0..1)
    """
    y_true = df_pred[label_col].values.astype(int)
    y_pred = df_pred[pred_col].values.astype(int)
    y_prob = df_pred[prob_col].values.astype(float)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "auc_roc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }
    return metrics

# Embedding extraction
@torch.no_grad()
def extract_embeddings(csv_path, output_dir, loaded, prefix, seq_col, id_col="ID"):
    """
    Extract and save:
    - Backbone embeddings: masked mean pooling over last hidden states -> (B, H)
    - Head embeddings:
        * CNN: features after pooling (before final Linear) -> (B, num_filters)
        * MLP: features before last Linear -> (B, last_hidden_dim)
    """
    batch_size = loaded["runtime"]["batch_size"]
    max_length = loaded["runtime"]["max_length"]

    model = loaded["model"]
    tokenizer = loaded["tokenizer"]
    head_type = loaded["head_type"]

    df = pd.read_csv(csv_path)
    #DEBUG
    if seq_col not in df.columns:
        raise KeyError(f"seq_col='{seq_col}' not found in {csv_path}")
    if id_col not in df.columns:
        raise KeyError(f"id_col='{id_col}' not found in {csv_path}")
    
    sequences = df[seq_col].astype(str).tolist()
    ids = df[id_col].astype(str).tolist()

    os.makedirs(output_dir, exist_ok=True)

    backbone_path = os.path.join(output_dir, f"{prefix}_emb_backbone.csv")
    head_path = os.path.join(output_dir, f"{prefix}_emb_head.csv")

    with open(backbone_path, "w", newline="") as f_back, open(head_path, "w", newline="") as f_head:
        backbone_writer, head_writer = None, None

        for i in tqdm(range(0, len(sequences), batch_size), desc="Embeddings"):
            batch_seqs = sequences[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]

            batch_tokens = to_antiberty_tokens(batch_seqs)
            tok = tokenizer(
                batch_tokens,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=max_length
            )
            tok = {k: v.to(DEVICE) for k, v in tok.items()}

            outputs = model(**tok, output_hidden_states=True)
            
            hs = outputs.hidden_states
            hidden_states = torch.mean(torch.stack(hs[-4:]), dim=0)  # (B, L, H)

            # Backbone embeddings (masked mean pooling)
            backbone_emb = masked_mean_pooling(hidden_states, tok["attention_mask"]).cpu().numpy()

            if backbone_writer is None:
                backbone_writer = csv.writer(f_back)
                backbone_writer.writerow([id_col] + [f"feat_{j}" for j in range(backbone_emb.shape[1])])

            for sid, vec in zip(batch_ids, backbone_emb):
                backbone_writer.writerow([sid] + vec.tolist())

            # Head embeddings (pre-logit)
            if head_type == "cnn_1D":
                head = model.neutralization_head

                x = hidden_states.permute(0, 2, 1)  # (B,H,L)
                # apply mask before conv (consistent)
                mask = tok["attention_mask"].unsqueeze(1).float()  # (B,1,L)
                x = x * mask

                x = head.conv1(x)
                x = head.relu(x)
                x = head.pool1(x)
                if head.pool2 is not None:
                    x = head.pool2(x)
                x = head.dropout(x)
                head_emb = x.mean(dim=2).cpu().numpy()  # (B, num_filters)

            elif head_type == "mlp":
                head = model.neutralization_head

                pooled = masked_mean_pooling(hidden_states, tok["attention_mask"])  # (B,H)
                x = pooled
                modules = list(head.mlp.children())
                for layer in modules[:-1]: # all except final Linear
                    x = layer(x)
                head_emb = x.detach().cpu().numpy()

            else:
                raise ValueError("head_type must be 'cnn_1D' or 'mlp'.")

            if head_writer is None:
                head_writer = csv.writer(f_head)
                head_writer.writerow([id_col] + [f"feat_{j}" for j in range(head_emb.shape[1])])

            for sid, vec in zip(batch_ids, head_emb):
                head_writer.writerow([sid] + vec.tolist())

    print("Saved embeddings:")
    print(" -", backbone_path)
    print(" -", head_path)
    return backbone_path, head_path
