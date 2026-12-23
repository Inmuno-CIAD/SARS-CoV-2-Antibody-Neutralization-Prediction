import pandas as pd


def load_embedding_and_labels(emb_file, lab_file, label_name, id_column="ID"):
    """
    Load an embedding CSV and one label column, aligned by ID.

    This avoids label leakage by taking X only from the embedding file columns,
    while y is taken only from the requested label in the labels file.
    """
    emb = pd.read_csv(emb_file)
    lab = pd.read_csv(lab_file)

    merged = pd.merge(emb, lab, on=id_column)

    if label_name not in merged.columns:
        raise ValueError(f"The label '{label_name}' does not exist in labels file.")

    embedding_cols = [c for c in emb.columns if c != id_column]
    X = merged[embedding_cols].copy()
    y = merged[label_name].copy()
    ids = merged[id_column].copy()

    return X, y, ids
