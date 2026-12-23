from collections import Counter
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

class CustomDataset(Dataset):
    """
    PyTorch Dataset wrapper for sequence–label pairs.
    This dataset:
        - Stores raw sequence strings and binary labels.
        - Supports indexing (__getitem__) and length (__len__)
            for seamless integration with PyTorch DataLoader.
    """
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels
    def __len__(self):
        return len(self.sequences)
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]
    
def load_data_from_csv(train_csv_path=None, val_csv_path=None, test_csv_path=None, seq_col="seq", label_col="label", sampling_strategy=None):
    """
    Load train/validation/test data from CSV files.

    This function:
        - Reads sequence and label columns from CSV files.
        - Extracts sequence IDs (assumes an 'ID' column exists).
        - Optionally applies class balancing (over- or under-sampling)on the training set only.
        - Returns data in a unified dictionary format.
    """
    data = {}
    
    if train_csv_path:
        train_df = pd.read_csv(train_csv_path)
        train_sequences = train_df[seq_col].tolist()
        train_labels = train_df[label_col].tolist()
        
        # # Sequence identifiers (used for embedding export). Assume 'ID' column exists and use it
        train_ids = train_df['ID'].tolist()
        
        # Train dataset loading (optional class balancing)
        print(f"Original training data distribution: {Counter(train_labels)}") 
        # Optional class balancing (applied only to training data)
        if sampling_strategy == 'oversample' or sampling_strategy == 'undersample': 
            # Create a DataFrame with all columns to resample together
            df_to_resample = pd.DataFrame({
                seq_col: train_sequences,
                label_col: train_labels,
                'ID': train_ids  # Include the IDs here
            })
            
            if sampling_strategy == 'oversample': 
                sampler = RandomOverSampler(random_state=42)
            else:
                sampler = RandomUnderSampler(random_state=42)
            
            # Resample the DataFrame, including the IDs
            resampled_df, _ = sampler.fit_resample(df_to_resample, train_labels)

            # Update the lists with the resampled data
            train_sequences = resampled_df[seq_col].tolist()
            train_labels = resampled_df[label_col].tolist()
            train_ids = resampled_df['ID'].tolist()

            print(f"Distribution after {sampling_strategy.capitalize()}: {Counter(train_labels)}") 

        data["train"] = (train_sequences, train_labels, train_ids)

    # Validation dataset loading (no resampling)    
    if val_csv_path:
        val_df = pd.read_csv(val_csv_path)
        val_sequences = val_df[seq_col].tolist()
        val_labels = val_df[label_col].tolist()
        # Assume 'ID' column exists and use it
        val_ids = val_df['ID'].tolist()
        data["validation"] = (val_sequences, val_labels, val_ids)

    # Test dataset loading (no labels expected)  
    if test_csv_path:
        test_df = pd.read_csv(test_csv_path)
        test_sequences = test_df[seq_col].tolist()
        test_ids = test_df["ID"].tolist()
        # Labels are set to None for test data 
        data["test"] = (test_sequences, test_ids, None)

    return data

def create_dataloaders(train_csv_path, val_csv_path, seq_col, label_col, batch_size=32, sampling_strategy=None): #use_sampler=False
    """
    Create PyTorch DataLoaders for training and validation.

    This function:
    - Loads data from CSV files.
    - Wraps sequences and labels into CustomDataset objects.
    - Uses a reproducible RandomSampler for training.
    - Returns train/validation DataLoaders and the raw data dictionary.
    """
    # Ensure reproducible sampling order
    torch.manual_seed(42)

    data = load_data_from_csv(
        train_csv_path=train_csv_path,
        val_csv_path=val_csv_path,
        seq_col=seq_col,
        label_col=label_col,
        sampling_strategy=sampling_strategy
        )
    # Unpack train and validation data
    train_sequences, train_labels, _ = data["train"]
    val_sequences, val_labels, _ = data["validation"]
    train_dataset = CustomDataset(sequences=train_sequences, labels=train_labels)
    val_dataset = CustomDataset(sequences=val_sequences, labels=val_labels)

    # Reproducible random sampling for training batches (optional but recommended for reproducibility)
    train_sampler = torch.utils.data.RandomSampler(train_dataset, generator=torch.Generator().manual_seed(42)) 
    
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler)
    
    # Validation data is not shuffled
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_dataloader, val_dataloader, data