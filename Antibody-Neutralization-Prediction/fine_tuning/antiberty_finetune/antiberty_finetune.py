import os
import csv
import numpy as np
import pandas as pd
from tqdm import tqdm
import json

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    matthews_corrcoef,
)
import transformers
from antiberty import AntiBERTy

from .config import CHECKPOINT_PATH, VOCAB_FILE, get_timestamp
from .losses import FocalLoss
from .neutralization_heads import MLPHead, CNN1DNeutralizationHead


class AntiBERTy_finetuning():
    """
    Wrapper class for fine-tuning the AntiBERTy backbone on a binary
    neutralization prediction task.
    """
    def __init__(self, head_type, head_params):
        """
        Initialize AntiBERTy fine-tuning setup: selects device, loads pretrained backbone, attaches the chosen head,
        and optionally freezes backbone layers.
        """
        # Device selection: MPS (Mac), CUDA (Linux HPC), or CPU
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("Using MPS (Apple Silicon GPU)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("Using CUDA")
        else:
            self.device = torch.device("cpu")
            print("Using CPU")

        #  Warning for MPS
        if torch.backends.mps.is_available():
            print("Warning: MPS does NOT support deterministic algorithms"
                  "Results may vary slightly run-to-run")
        
        # Load Antiberty and tokenizer
        print(f"Using device: {self.device}")
        self.model = AntiBERTy.from_pretrained(CHECKPOINT_PATH).to(self.device)
        print(self.model)
        self.tokenizer = transformers.BertTokenizer(vocab_file=VOCAB_FILE, do_lower_case=False)

        # Store experiment configuration
        self.head_type = head_type
        self.head_params = head_params

        # Attach the configurable prediction head (MLP or CNN)
        if head_type == 'mlp':
            self.model.neutralization_head = MLPHead(
                input_dim=self.model.config.hidden_size,
                num_hidden_layers=head_params.get('num_hidden_layers'),
                hidden_layer_dims=head_params.get('hidden_layer_dims'),
                activation_fn=head_params.get('activation_fn'),
                dropout_rate=head_params.get('dropout_rate')
            ).to(self.device)

        elif head_type == 'cnn_1D':
            self.model.neutralization_head = CNN1DNeutralizationHead(
                input_dim=self.model.config.hidden_size,
                num_filters=head_params.get('num_filters'),
                kernel_size=head_params.get('kernel_size'),
                pooling_strategy=head_params.get('pooling_strategy'),
                add_second_pooling=head_params.get('add_second_pooling'),
                dropout_rate=head_params.get('dropout_rate')
            ).to(self.device)
        
        else:
            raise ValueError(f"Unknown head_type: {head_type}. Use 'mlp' or 'cnn_1D'.")

        # Freeze backbone layers (optional transfer learning)
        for param in self.model.bert.encoder.layer[:1].parameters():
            param.requires_grad = False # AntiBERTy backbone layers (pretrained model) are NOT updated during training

        #frozen = sum(not p.requires_grad for p in self.model.parameters())
        #trainable = sum(p.requires_grad for p in self.model.parameters())
        #for name, param in self.model.named_parameters():
        #    if param.requires_grad:
        #        print("  -", name)

        self.model.eval()

    def save_model(self, output_dir):
        """
        Save a full model checkpoint. This includes:
            - Model weights (pytorch_model.bin)
            - Tokenizer files
            - Model configuration (config.json)
        The checkpoint can be reloaded later for inference or continued training.
        """
        # Save model weights + tokenizer + config (checkpoint)
        try:
            os.makedirs(output_dir, exist_ok=True)
            print(f"Saving the entire model to: {output_dir}")
            torch.save(self.model.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))
            print(f"Saving tokenizer to: {output_dir}")
            self.tokenizer.save_pretrained(output_dir)
            print(f"Saving model configuration to: {output_dir}")
            config = self.model.config.to_dict()
            with open(os.path.join(output_dir, "config.json"), "w") as f:
                json.dump(config, f, indent=4)
            print(f"Model, tokenizer, and configuration saved to {output_dir}")
        except Exception as e:
            print(f"Error saving model: {e}")
            raise
    
    def save_run_config(self, output_dir, run_config: dict):
        """
        Save minimal inference config next to the checkpoint so inference
        can rebuild the head exactly like training.
        """
        os.makedirs(output_dir, exist_ok=True)

        # head_params serializable
        serializable_head_params = self.head_params.copy()
        if "activation_fn" in serializable_head_params and callable(serializable_head_params["activation_fn"]):
            serializable_head_params["activation_fn"] = serializable_head_params["activation_fn"].__name__

        payload = {
            "head_type": self.head_type,
            "head_params": serializable_head_params,
            "runtime_config": {
                "threshold": float(run_config.get("threshold", 0.5)),
                "batch_size": int(run_config.get("batch_size", 16)),
                "max_length": int(run_config.get("max_length", 512)),
            }
        }

        with open(os.path.join(output_dir, "run_config.json"), "w") as f:
            json.dump(payload, f, indent=2)


    def save_embeddings_csv(self, embeddings_dict, output_dir, prefix):
        """
        Save precomputed embeddings to CSV files.

        Each embedding matrix is written as a separate CSV file, optionally including sequence IDs. 
        This function assumes embeddings are already available in memory and is mainly used as a utility function.
        """
        #(OPTIONAL) Save embeddings already computed in-memory (utility)
        os.makedirs(output_dir, exist_ok=True)
        saved_files = {}

        ids = embeddings_dict.get("ids", None)

        for key, value in embeddings_dict.items():
            if key == "ids":
                continue
            if isinstance(value, np.ndarray):
                df = pd.DataFrame(value)
                if ids is not None:
                    df.insert(0, "ID", ids)
                file_name = f"{prefix}_{key}.csv"
                df.to_csv(os.path.join(output_dir, file_name), index=False)
                saved_files[key] = file_name
            else:
                saved_files[key] = value

        return saved_files

    def _encode_batch(self, sequences, max_length=512):
        """
        Tokenize and pass the sequences through the AntiBERTy backbone.
        Returns: 
        - hidden_states(B, L, H) 
        - attention_mask(B, L)
        """

        # Tokenization + backbone forward pass (no grad)
        self.model.eval()

        sequences_joined = [" ".join(list(s)) for s in sequences]
        tokenizer_out = self.tokenizer(
            sequences_joined,
            return_tensors="pt",
            padding='longest',
            truncation=True,
            max_length=max_length
        )
        tokens = tokenizer_out["input_ids"].to(self.device)
        attention_mask = tokenizer_out["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=tokens,
                attention_mask=attention_mask,
                output_hidden_states=True
            )

            # Average of the last 4 layers
            hs = outputs.hidden_states
            hidden_states = torch.mean(torch.stack(hs[-4:]), dim=0)  # (B, L, H)

        return hidden_states, attention_mask

    ####BEFORE#####
    #def embed_backbone(self, sequences_batch):
    #    """
    #    Backbone embeddings for a batch of sequences. 
    #    Returns a numpy array (B, H).
    #    """
    #    # Backbone pooled embeddings (mean pooling)
    #    hidden_states, _ = self._encode_batch(sequences_batch)
    #    pooled = torch.mean(hidden_states, dim=1)  # (B, H)
    #    return pooled.cpu().numpy()
    
    ### TEST #####
    def embed_backbone(self, sequences_batch):
        """
        Backbone embeddings for a batch of sequences. 
        Returns a numpy array (B, H).
        Uses masked mean pooling to ignore padding tokens and match inference.
        """
        hidden_states, attention_mask = self._encode_batch(sequences_batch)  # (B,L,H), (B,L)

        mask = attention_mask.unsqueeze(-1).float()  # (B,L,1)
        pooled = (hidden_states * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)  # (B,H)

        return pooled.cpu().numpy()


    def embed_with_head_output(self, sequences_batch):
        """
        Head embeddings (before the last linear layer) for a batch.
        Returns a NumPy array (B, D_head).
        """
        # Extract "pre-logit" embeddings from the head
        hidden_states, attention_mask = self._encode_batch(sequences_batch)

        if isinstance(self.model.neutralization_head, CNN1DNeutralizationHead):
            # Manually reproduce the forward up to the last linear layer
            x = hidden_states.permute(0, 2, 1)  # (B, H, L)
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(1).float() # (B,1,L)
                x = x * mask

            x = self.model.neutralization_head.conv1(x)
            x = self.model.neutralization_head.relu(x)
            x = self.model.neutralization_head.pool1(x)

            if self.model.neutralization_head.add_second_pooling:
                x = self.model.neutralization_head.pool2(x)

            x = self.model.neutralization_head.dropout(x)
            x = torch.mean(x, dim=2)  # Global average pooling -> (B, num_filters)
            head_embedding = x.detach().cpu().numpy()

        elif isinstance(self.model.neutralization_head, MLPHead):
            mask = attention_mask.unsqueeze(-1).float()  # (B,L,1)
            pooled = (hidden_states * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)  # (B,H)
            x = pooled
            modules = list(self.model.neutralization_head.mlp.children())
            # Apply all layers except the last Linear (pre-logit)
            for layer in modules[:-1]:
                x = layer(x)
            head_embedding = x.detach().cpu().numpy()
        else:
            raise ValueError("Unknown head type.")

        return head_embedding

    def save_backbone_embeddings(self, sequences, ids, log_dir, filename, batch_size=16):
        """
        Generates backbone embeddings in batches and writes them directly
        to a CSV file. Avoids accumulating everything in RAM.
        """
        os.makedirs(log_dir, exist_ok=True)
        file_path = os.path.join(log_dir, filename)

        with open(file_path, "w", newline="") as f:
            writer = None
            for i in tqdm(range(0, len(sequences), batch_size),
                          desc=f"BACKBONE {filename}"):
                batch_seqs = sequences[i:i+batch_size]
                batch_ids = ids[i:i+batch_size]
                emb = self.embed_backbone(batch_seqs)  # (B, H)

                if writer is None:
                    writer = csv.writer(f)
                    header = ["ID"] + [f"feat_{j}" for j in range(emb.shape[1])]
                    writer.writerow(header)

                for seq_id, vec in zip(batch_ids, emb):
                    writer.writerow([seq_id] + vec.tolist())

        return filename

    def save_head_embeddings(self, sequences, ids, log_dir, filename, batch_size=16):
        """
        Generates HEAD embeddings in batches and writes them directly
        to a CSV file. Only used after fine-tuning.
        """
        os.makedirs(log_dir, exist_ok=True)
        file_path = os.path.join(log_dir, filename)

        with open(file_path, "w", newline="") as f:
            writer = None
            for i in tqdm(range(0, len(sequences), batch_size),
                          desc=f"HEAD {filename}"):
                batch_seqs = sequences[i:i+batch_size]
                batch_ids = ids[i:i+batch_size]
                emb = self.embed_with_head_output(batch_seqs)  # (B, D_head)

                if writer is None:
                    writer = csv.writer(f)
                    header = ["ID"] + [f"feat_{j}" for j in range(emb.shape[1])]
                    writer.writerow(header)

                for seq_id, vec in zip(batch_ids, emb):
                    writer.writerow([seq_id] + vec.tolist())

        return filename

    def get_all_embeddings(self, train_data, val_data, log_dir, prefix="", hidden_layer=-1):
        """
        Generates and saves:
        - BACKBONE embeddings (before and/or after fine-tuning)
        - HEAD embeddings (only after fine-tuning)
        Everything is saved as a CSV file.
        """

        # Generate and save embeddings for train/val splits
        train_sequences, _, train_ids = train_data
        val_sequences, _, val_ids = val_data

        results = {}

        backbone_train_file = f"{prefix}_train_BACKBONE.csv"
        backbone_val_file = f"{prefix}_val_BACKBONE.csv"

        print(f"Processing BACKBONE embeddings... {prefix}")
        self.save_backbone_embeddings(
            train_sequences, train_ids, log_dir, backbone_train_file, batch_size=16
        )
        self.save_backbone_embeddings(
            val_sequences, val_ids, log_dir, backbone_val_file, batch_size=16
        )

        results["train_backbone_embeddings"] = backbone_train_file
        results["val_backbone_embeddings"] = backbone_val_file

        if "after" in prefix:
            head_train_file = f"{prefix}_train_HEAD.csv"
            head_val_file = f"{prefix}_val_HEAD.csv"

            print(f"Processing HEAD embeddings... {prefix}")
            self.save_head_embeddings(
                train_sequences, train_ids, log_dir, head_train_file, batch_size=16
            )
            self.save_head_embeddings(
                val_sequences, val_ids, log_dir, head_val_file, batch_size=16
            )

            results["train_head_embeddings"] = head_train_file
            results["val_head_embeddings"] = head_val_file

        return results

    def fine_tune(self, train_dataloader, val_dataloader, data, log_dir, sampling_strategy=None, epochs=40, batch_size=16, 
                  learning_rate=1e-4, patience=3, weight_decay=5e-3, save_embeddings=False, run_config=None, max_length=512):
        
        """
        Fine-tune AntiBERTy for binary neutralization prediction using a configurable head (MLP or 1D-CNN).

        1) (Optional) Saves initial embeddings before training (backbone (from pretrained model); and head only after training).
        2) Trains the model for up to `epochs` epochs:
            - For each batch: tokenizes sequences, runs AntiBERTy backbone, averages the last 4 hidden layers,
                applies the neutralization head to get logits, computes loss, backpropagates, and updates weights.
        3) Evaluates on the validation set each epoch (no gradients) and computes classification metrics.
        4) Applies learning-rate scheduling (ReduceLROnPlateau) based on validation loss.
        5) Saves a checkpoint whenever validation MCC improves; stops early if MCC does not improve for `patience` epochs.
        6) (Optional) Saves final embeddings after training.

        Inputs:
        - train_dataloader (torch.utils.data.DataLoader): Batches of (sequence, label). Sequences are strings (amino acid sequences), labels are 0/1.
        - val_dataloader (torch.utils.data.DataLoader): Same format as train_dataloader, used for evaluation each epoch.
        - data (dict):
            Must contain:
                data["train"] = (train_sequences, train_labels, train_ids)
                data["validation"] = (val_sequences, val_labels, val_ids)
            Used only for embedding export (when save_embeddings=True).
        - log_dir (str): Directory where best checkpoints and embedding CSVs are written.
        - sampling_strategy (str or None): Metadata field (e.g., 'oversample', 'undersample'), not applied inside this method.
        - epochs (int): Maximum number of training epochs.
        - batch_size (int): Metadata field (DataLoader batch size is what actually controls training batches).
        - learning_rate (float): Learning rate used by AdamW.
        - patience (int): Early stopping patience measured in epochs without MCC improvement.
        - weight_decay (float): L2 regularization term for AdamW.
        - save_embeddings (bool): If True, exports embeddings to CSV before and after training.

        Core computations:
        - Tokenization: Sequences are converted into "space-separated characters" (e.g., 'A C D E ...') and tokenized with
            the AntiBERTy vocabulary. Uses fixed max_length=512 for stability.
        - Backbone representation: Computes hidden states and averages the last 4 layers -> shape (B, L, H).
        - Head forward: neutralization_head(hidden_states, attention_mask) -> logits of shape (B, 1).
        - Loss: Uses FocalLoss on logits (binary classification).
        - Prediction threshold: Uses a fixed threshold (0.50) on sigmoid(logits) to compute hard labels for metrics.

        Model selection:
        - Best model is selected by highest validation MCC (Matthews correlation coefficient).
        - When MCC improves, the previous best checkpoint (if any) is removed and the new best checkpoint is saved.
        
        Outputs:
        - results (dict):
            Includes hyperparameters, final metrics, confusion matrix, full training history, and (optional)
            filenames of saved embeddings before/after fine-tuning.
        """
        # (Optional) Save initial embeddings before training
        if save_embeddings:
            print("Getting initial embeddings before fine-tuning...")
            embeddings_before_finetune = self.get_all_embeddings(
                data["train"], data["validation"], log_dir,
                hidden_layer=-1, prefix="before_finetune"
            )
        else:
            embeddings_before_finetune = {}
        
        # Compute class weights (for imbalance awareness)
        train_labels = [label for _, label in train_dataloader.dataset]
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(train_labels),
            y=train_labels
        )
        class_weights = torch.tensor(class_weights, dtype=torch.float).to(self.device)

        print(
            f"Class weights: "
            f"Class 0 (non-neutralizing): {class_weights[0]:.4f}, "
            f"Class 1 (neutralizing): {class_weights[1]:.4f}"
        )

        # Define loss, optimizer, and LR scheduler
        loss_fn = FocalLoss(alpha=0.4, gamma=2).to(self.device)

        self.model.train()
        optimizer = AdamW(self.model.parameters(), lr=learning_rate,
                          weight_decay=weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode='min',
                                      factor=0.5, patience=2)
        
        # Training loop control (best checkpoint + early stop)
        best_val_mcc = -1
        patience_counter = 0
        best_model_dir = None

        history = {
            'train_loss': [], 'train_accuracy': [], 'train_precision': [],
            'train_recall': [], 'train_f1': [], 'train_mcc': [],
            'val_loss': [], 'val_accuracy': [], 'val_precision': [],
            'val_recall': [], 'val_f1': [], 'val_mcc': [], 'val_roc_auc': []
        }

        cfg_in = run_config or {}
        threshold = float(cfg_in.get("threshold", 0.50))
        
        # Epoch loop (train -> validate -> checkpoint)
        for epoch in range(epochs):
            # TRAINING PHASE
            self.model.train()
            total_train_loss = 0
            all_train_targets = []
            all_train_predictions = []

            for seqs, targets in tqdm(train_dataloader,
                                      desc=f"Training Epoch {epoch + 1}/{epochs}"):
                # Prepare sequences and tokenize (fixed max_length)
                sequences = [" ".join(list(seq)) for seq in seqs]
                tok_max_len = max_length 

                tokenizer_out = self.tokenizer(
                    sequences,
                    return_tensors="pt",
                    padding='longest',
                    truncation=True,
                    max_length=tok_max_len
                )
                tokens = tokenizer_out["input_ids"].to(self.device)
                attention_mask = tokenizer_out["attention_mask"].to(self.device)
                targets = targets.to(self.device).float()

                # Forward pass (backbone -> hidden states -> head logits)
                optimizer.zero_grad()
                outputs = self.model(
                    input_ids=tokens,
                    attention_mask=attention_mask,
                    output_hidden_states=True
                )

                hs = outputs.hidden_states
                hidden_states = torch.mean(torch.stack(hs[-4:]), dim=0) # (B, L, H)

                logits = self.model.neutralization_head(hidden_states, attention_mask)
                
                #Backprop + update
                loss = loss_fn(logits.squeeze(-1), targets)
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item()

                # Collect hard predictions for metrics
                predictions = (torch.sigmoid(logits.squeeze()) > threshold).long().cpu().numpy().reshape(-1)
                all_train_predictions.extend(predictions)
                all_train_targets.extend(targets.cpu().numpy())

            # Compute training metrics (end of epoch)
            avg_train_loss = total_train_loss / len(train_dataloader)
            train_accuracy = accuracy_score(all_train_targets, all_train_predictions)
            train_precision = precision_score(all_train_targets, all_train_predictions, zero_division=0)
            train_recall = recall_score(all_train_targets, all_train_predictions, zero_division=0)
            train_f1 = f1_score(all_train_targets, all_train_predictions, zero_division=0)
            train_mcc = matthews_corrcoef(all_train_targets, all_train_predictions)
            
            # VALIDATION PHASE
            self.model.eval()
            total_val_loss = 0
            all_val_targets = []
            all_val_predictions = []
            all_val_logits = []

            with torch.no_grad():
                for seqs, targets in tqdm(val_dataloader, desc="Validation"):
                    # Tokenize validation sequences (fixed max_length)
                    sequences = [" ".join(list(seq)) for seq in seqs]
                    tok_max_len = max_length

                    tokenizer_out = self.tokenizer(
                        sequences,
                        return_tensors="pt",
                        padding='longest',
                        truncation=True,
                        max_length=tok_max_len
                    )
                    tokens = tokenizer_out["input_ids"].to(self.device)
                    attention_mask = tokenizer_out["attention_mask"].to(self.device)
                    targets = targets.to(self.device).float()
                    
                    # Forward pass + loss
                    outputs = self.model(
                        input_ids=tokens,
                        attention_mask=attention_mask,
                        output_hidden_states=True
                    )

                    hs = outputs.hidden_states
                    hidden_states = torch.mean(torch.stack(hs[-4:]), dim=0)

                    logits = self.model.neutralization_head(hidden_states, attention_mask)

                    loss = loss_fn(logits.squeeze(-1), targets)
                    total_val_loss += loss.item()
                    
                    # Collect predictions and raw logits 
                    predictions = (torch.sigmoid(logits.squeeze()) > threshold).long().cpu().numpy().reshape(-1)
                    all_val_predictions.extend(predictions)
                    all_val_targets.extend(targets.cpu().numpy())
                    all_val_logits.extend(logits.squeeze().cpu().numpy())

            # Compute validation metrics
            avg_val_loss = total_val_loss / len(val_dataloader)
            val_accuracy = accuracy_score(all_val_targets, all_val_predictions)
            val_precision = precision_score(all_val_targets, all_val_predictions, zero_division=0)
            val_recall = recall_score(all_val_targets, all_val_predictions, zero_division=0)
            val_f1 = f1_score(all_val_targets, all_val_predictions, zero_division=0)
            val_mcc = matthews_corrcoef(all_val_targets, all_val_predictions)
            val_probs = torch.sigmoid(torch.tensor(all_val_logits)).cpu().numpy()
            val_roc_auc = roc_auc_score(all_val_targets, val_probs)
            cm = confusion_matrix(all_val_targets, all_val_predictions)
            tn, fp, fn, tp = cm.ravel()
            
            # Epoch summary
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.4f} | "
                f"Train F1: {train_f1:.4f} | Train MCC: {train_mcc:.4f}\n"
                f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.4f} | "
                f"Val F1: {val_f1:.4f} | Val MCC: {val_mcc:.4f} | Val AUC: {val_roc_auc:.4f}\n"
                f"Validation Confusion Matrix: TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}"
            )
            
            # Save history for later plots/logs
            history['train_loss'].append(avg_train_loss)
            history['train_accuracy'].append(train_accuracy)
            history['train_precision'].append(train_precision)
            history['train_recall'].append(train_recall)
            history['train_f1'].append(train_f1)
            history['train_mcc'].append(train_mcc)
            history['val_loss'].append(avg_val_loss)
            history['val_accuracy'].append(val_accuracy)
            history['val_precision'].append(val_precision)
            history['val_recall'].append(val_recall)
            history['val_f1'].append(val_f1)
            history['val_mcc'].append(val_mcc)
            history['val_roc_auc'].append(val_roc_auc)
            
            # LR scheduling (ReduceLROnPlateau uses val loss)
            scheduler.step(avg_val_loss)

            # Checkpointing + early stopping based on MCC
            if val_mcc > best_val_mcc:
                best_val_mcc = val_mcc
                patience_counter = 0

                if best_model_dir is not None and os.path.exists(best_model_dir):
                    import shutil
                    shutil.rmtree(best_model_dir)

                best_model_dir = os.path.join(log_dir, f"best_model_epoch_{epoch + 1}")
                # Save model weights + tokenizer + config
                self.save_model(best_model_dir)

                # Save config for inference
                cfg_in = run_config or {}
                run_cfg = {
                    "threshold": float(cfg_in.get("threshold", threshold)),
                    "batch_size": int(cfg_in.get("batch_size", batch_size)),
                    "max_length": int(cfg_in.get("max_length", max_length)),
                }

                self.save_run_config(best_model_dir, run_cfg)

            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        # (Optional) Save final embeddings after training
        if save_embeddings:
            print("Getting final embeddings after fine-tuning...")
            embeddings_after_finetune = self.get_all_embeddings(
                data["train"], data["validation"], log_dir,
                hidden_layer=-1, prefix="after_finetune"
            )
        else:
            embeddings_after_finetune = {}

        # Create a serializable version of head_params
        serializable_head_params = self.head_params.copy()
        if 'activation_fn' in serializable_head_params:
            serializable_head_params['activation_fn'] = serializable_head_params['activation_fn'].__name__
        
        # Final results (metrics, history, artifacts)
        results = {
            "timestamp": get_timestamp(),
            "head_type": self.head_type,
            "neutralization_head": str(self.model.neutralization_head),
            "model_head_params": serializable_head_params,
            "runtime_config": {
            "batch_size": batch_size,
            "max_length": max_length,
            "threshold": threshold,
            },
            "final_epoch": epoch + 1,
            "hyperparameters": {
                "epochs": epochs,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "patience": patience,
                "weight_decay": weight_decay,
                "sampling_strategy": sampling_strategy
            },
            "loss_function": {
                "name": "FocalLoss",
                "params": loss_fn.get_params()
            },
            "final_metrics": {
                "train_loss": history['train_loss'][-1],
                "train_accuracy": history['train_accuracy'][-1],
                "train_precision": history['train_precision'][-1],
                "train_recall": history['train_recall'][-1],
                "train_f1": history['train_f1'][-1],
                "train_mcc": history['train_mcc'][-1],
                "val_loss": history['val_loss'][-1],
                "val_accuracy": history['val_accuracy'][-1],
                "val_precision": history['val_precision'][-1],
                "val_recall": history['val_recall'][-1],
                "val_f1": history['val_f1'][-1],
                "val_mcc": history['val_mcc'][-1],
                "val_roc_auc": history['val_roc_auc'][-1],
            },
            "confusion_matrix": {
                "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)
            },
            "embeddings_before_finetune": embeddings_before_finetune,
            "embeddings_after_finetune": embeddings_after_finetune,
            "history": history
        }

        return results