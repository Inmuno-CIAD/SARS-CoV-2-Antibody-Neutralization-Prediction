#!/usr/bin/env python
# coding: utf-8

"""
Extract BEFORE-FINETUNING AntiBERTy embeddings for unlabeled (UNK) antibody sequences.

Generates:
1) UNK_before_finetune_heavy_light_BACKBONE.csv
2) UNK_before_finetune_CDRs_BACKBONE.csv

Uses exactly the same backbone embedding procedure used during training:
- Original pretrained AntiBERTy
- Average of the last 4 hidden layers
- Masked mean pooling
- max_length = 512
"""

import os
from pathlib import Path
import csv
import pandas as pd
from tqdm import tqdm

import torch
import transformers
from antiberty import AntiBERTy

# ============================================================
# DEVICE
# ============================================================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Using device:", DEVICE)


# ============================================================
# PATHS
# ============================================================

# Original AntiBERTy installation
import antiberty

project_path = os.path.dirname(os.path.realpath(antiberty.__file__))
trained_models_dir = os.path.join(project_path, "trained_models")

CHECKPOINT_PATH = os.path.join(
    trained_models_dir,
    "AntiBERTy_md_smooth"
)

VOCAB_FILE = os.path.join(
    trained_models_dir,
    "vocab.txt"
)


# Dataset and output paths (overridable without changing the code)
REPO_ROOT = Path(__file__).resolve().parent.parent
UNK_CSV = os.environ.get("ANTIBERTY_UNK_CSV", str(REPO_ROOT / "datasets" / "UNK_processed.csv"))
OUTPUT_DIR = os.environ.get("ANTIBERTY_OUTPUT_DIR", str(REPO_ROOT / "results" / "embeddings_before_finetuning"))

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

BATCH_SIZE = 32
MAX_LENGTH = 512


# ============================================================
# LOAD ORIGINAL ANTIBERTY
# ============================================================

print("\nLoading ORIGINAL AntiBERTy...")

model = AntiBERTy.from_pretrained(
    CHECKPOINT_PATH
).to(DEVICE)

tokenizer = transformers.BertTokenizer(
    vocab_file=VOCAB_FILE,
    do_lower_case=False
)

model.eval()

print("Original AntiBERTy loaded.")


# ============================================================
# TOKENIZATION
# ============================================================

def to_antiberty_tokens(sequences):
    """
    Convert AA sequences into AntiBERTy spaced-token format.
    Example:
        EVQLVES...
    becomes
        E V Q L V E S ...
    """
    return [" ".join(list(str(seq))) for seq in sequences]


# ============================================================
# MASKED MEAN POOLING
# ============================================================

def masked_mean_pooling(hidden_states, attention_mask):

    mask = attention_mask.unsqueeze(-1).float()

    pooled = (
        (hidden_states * mask).sum(dim=1)
        /
        (mask.sum(dim=1) + 1e-8)
    )

    return pooled


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

@torch.no_grad()
def extract_embeddings(
    df,
    sequence_column,
    output_file,
    id_column="ID"
):

    print(
        f"\nExtracting BEFORE fine-tuning embeddings: "
        f"{sequence_column}"
    )

    sequences = df[sequence_column].astype(str).tolist()
    ids = df[id_column].astype(str).tolist()

    output_path = os.path.join(
        OUTPUT_DIR,
        output_file
    )

    with open(output_path, "w", newline="") as f:

        writer = None

        for i in tqdm(
            range(0, len(sequences), BATCH_SIZE),
            desc=sequence_column
        ):

            batch_sequences = sequences[
                i:i + BATCH_SIZE
            ]

            batch_ids = ids[
                i:i + BATCH_SIZE
            ]

            # --------------------------------------------
            # Tokenize
            # --------------------------------------------

            batch_tokens = to_antiberty_tokens(
                batch_sequences
            )

            tok = tokenizer(
                batch_tokens,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=MAX_LENGTH
            )

            tok = {
                key: value.to(DEVICE)
                for key, value in tok.items()
            }

            # --------------------------------------------
            # AntiBERTy forward pass
            # --------------------------------------------

            outputs = model(
                **tok,
                output_hidden_states=True
            )

            # --------------------------------------------
            # Average last 4 layers
            # SAME AS TRAINING
            # --------------------------------------------

            hs = outputs.hidden_states

            hidden_states = torch.mean(
                torch.stack(hs[-4:]),
                dim=0
            )

            # hidden_states:
            # (batch, sequence_length, 512)

            # --------------------------------------------
            # Masked mean pooling
            # SAME AS TRAINING
            # --------------------------------------------

            embeddings = masked_mean_pooling(
                hidden_states,
                tok["attention_mask"]
            )

            embeddings = (
                embeddings
                .detach()
                .cpu()
                .numpy()
            )

            # --------------------------------------------
            # Write CSV
            # --------------------------------------------

            if writer is None:

                writer = csv.writer(f)

                header = (
                    [id_column]
                    +
                    [
                        f"feat_{j}"
                        for j in range(
                            embeddings.shape[1]
                        )
                    ]
                )

                writer.writerow(header)

            for antibody_id, vector in zip(
                batch_ids,
                embeddings
            ):

                writer.writerow(
                    [antibody_id]
                    +
                    vector.tolist()
                )

    print("Saved:")
    print(output_path)

    return output_path


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\nReading unlabeled (UNK) dataset...")

    df = pd.read_csv(UNK_CSV)

    print("Number of antibodies:", len(df))

    # --------------------------------------------------------
    # Check columns
    # --------------------------------------------------------

    required_columns = [
        "ID",
        "heavy_light_sequence",
        "CDRs_H1L1"
    ]

    missing = [
        c for c in required_columns
        if c not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing columns in the UNK input file: {missing}"
        )

    # ========================================================
    # 1. VH/VL BEFORE FINE-TUNING
    # ========================================================

    extract_embeddings(
        df=df,
        sequence_column="heavy_light_sequence",
        output_file=(
            "UNK_before_finetune_"
            "heavy_light_BACKBONE.csv"
        )
    )

    # ========================================================
    # 2. CDRs BEFORE FINE-TUNING
    # ========================================================

    extract_embeddings(
        df=df,
        sequence_column="CDRs_H1L1",
        output_file=(
            "UNK_before_finetune_"
            "CDRs_BACKBONE.csv"
        )
    )

    print("\nDONE")
