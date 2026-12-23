import os
import random
import json
from datetime import datetime
import numpy as np
import torch
import antiberty


if torch.cuda.is_available():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    print("Deterministic algorithms enabled for CUDA.")
else:
    if torch.backends.mps.is_available():
        print("Running on MPS → deterministic CUDA algorithms skipped.")
    else:
        print("Running on CPU → deterministic CUDA algorithms skipped.")


def set_seed(seed):
    """
    Set random seed for reproducibility across Python, NumPy, and PyTorch.
    Ensures consistent results between runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# PATHS TO ANTIBERTY CHECKPOINT AND VOCAB
project_path = os.path.dirname(os.path.realpath(antiberty.__file__))
trained_models_dir = os.path.join(project_path, 'trained_models')
CHECKPOINT_PATH = os.path.join(trained_models_dir, 'AntiBERTy_md_smooth')
VOCAB_FILE = os.path.join(trained_models_dir, 'vocab.txt')

def log_results(log_file, results):
    """
    Append results dictionary to a JSON log file.
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logs = []
    if os.path.exists(log_file):
        try:
            with open(log_file, 'r') as f:
                logs = json.load(f)
        except json.JSONDecodeError:
            # If the file is corrupted, start with an empty list.
            print(f"Warning: Corrupted JSON file found at {log_file}. Starting a new log.")
            logs = []
    
    logs.append(results)
    with open(log_file, 'w') as f:
        json.dump(logs, f, indent=4)

def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")
