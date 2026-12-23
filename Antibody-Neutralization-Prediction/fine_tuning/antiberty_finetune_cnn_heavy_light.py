import os
from pathlib import Path
import torch
import torch.nn as nn

from antiberty_finetune.config import log_results
from antiberty_finetune.data_utils import create_dataloaders
from antiberty_finetune.antiberty_finetune import AntiBERTy_finetuning

if __name__ == '__main__':
    REPO_ROOT = Path(__file__).resolve().parent.parent
    train_csv_path = os.environ.get("ANTIBERTY_TRAIN_CSV", str(REPO_ROOT / "datasets" / "sarscov2_train.csv"))
    val_csv_path   = os.environ.get("ANTIBERTY_VAL_CSV", str(REPO_ROOT / "datasets" / "sarscov2_valid.csv"))

    seq_col   = "heavy_light_sequence"          # CDRs_H1L1, heavy_light_sequence
    label_col = "WT_label"

    BASE_LOG_DIR = os.environ.get("ANTIBERTY_OUTPUT_DIR", str(REPO_ROOT / "results" / "fine_tuning" / "heavy_light"))

    dropout_rate = 0.6

    THRESHOLD = 0.50
    BATCH_SIZE = 32
    MAX_LEN = 512

    cnn_experiments = []
    num_filters_list = [64]
    kernel_size_list = [7]
    pooling_strategies = ["max"]
    second_pooling_layers = [True]

    for num_filters in num_filters_list:
        for kernel_size in kernel_size_list:
            for pooling_strategy in pooling_strategies:
                for add_second_pooling in second_pooling_layers:
                    exp_name = (
                        f'CNN-F{num_filters}-K{kernel_size}-{pooling_strategy.upper()}-'
                        f'{"2Pool" if add_second_pooling else "1Pool"}-D{dropout_rate}'
                    )
                    cnn_experiments.append({
                        "name": exp_name,
                        "head_type": "cnn_1D",
                        "head_params": {
                            "num_filters": num_filters,
                            "kernel_size": kernel_size,
                            "pooling_strategy": pooling_strategy,
                            "add_second_pooling": add_second_pooling,
                            "dropout_rate": dropout_rate
                        }
                    })

    all_experiments = cnn_experiments

    train_dataloader, val_dataloader, data = create_dataloaders(
        train_csv_path, val_csv_path, seq_col, label_col,
        batch_size=BATCH_SIZE, sampling_strategy=None,
    )

    for exp in all_experiments:
        print(f"--- Starting experiment: {exp['name']} ---")

        exp_log_dir = os.path.join(BASE_LOG_DIR, exp["name"])
        os.makedirs(exp_log_dir, exist_ok=True)

        antiberty_runner = AntiBERTy_finetuning(
            head_type=exp["head_type"],
            head_params=exp["head_params"]
        )
        print("Neutralization head:", antiberty_runner.model.neutralization_head)

        results = antiberty_runner.fine_tune(
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            data=data,
            log_dir=exp_log_dir,
            sampling_strategy=None,
            epochs=40,
            batch_size=BATCH_SIZE,
            learning_rate=3e-5,
            patience=2,
            weight_decay=1e-3,
            save_embeddings=True,
            max_length=MAX_LEN, 
            run_config = {
                "threshold": THRESHOLD,
                "batch_size": BATCH_SIZE,
                "max_length": MAX_LEN
            }
        )

        results["experiment_name"] = exp["name"]
        log_results(
            os.path.join(BASE_LOG_DIR, "cnn_heavy_light.json"),
            results
        )
        print("--- FINISHED ---")
