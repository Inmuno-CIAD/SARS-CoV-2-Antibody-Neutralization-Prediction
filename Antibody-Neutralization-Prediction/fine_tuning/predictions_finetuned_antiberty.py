#!/usr/bin/env python
# coding: utf-8
import os
from pathlib import Path
import json

from inference_finetuned_antiberty.inference import (
    DEVICE,
    load_trained_model,
    predict_csv,
    evaluate_predictions,
    extract_embeddings
)


if __name__ == "__main__":


    # Paths 
    """
    Required paths:
      MODEL_DIR: finetuned AntiBERTy checkpoint folder (must contain run_config.json + pytorch_model.bin)
      OUTPUT_DIR: folder to save predictions + embeddings
      TEST_CSV: labeled test CSV (must contain: ID, SEQ_COL, LABEL_COL)
      UNLABELED_CSV: optional unlabeled CSV (must contain: ID, SEQ_COL)

    Columns:
      SEQ_COL: antibody sequence column
      LABEL_COL: binary neutralization label column (only used for TEST)
    """

    REPO_ROOT = Path(__file__).resolve().parent.parent
    MODEL_DIR = os.environ.get("ANTIBERTY_MODEL_DIR")
    TEST_CSV = os.environ.get("ANTIBERTY_TEST_CSV")
    if not MODEL_DIR or not TEST_CSV:
        raise SystemExit("Set ANTIBERTY_MODEL_DIR and ANTIBERTY_TEST_CSV before running.")
    OUTPUT_DIR = os.environ.get("ANTIBERTY_OUTPUT_DIR", str(REPO_ROOT / "results" / "predictions"))
    UNLABELED_CSV = os.environ.get("ANTIBERTY_UNLABELED_CSV") or None

    SEQ_COL = os.environ.get("ANTIBERTY_SEQ_COL", "heavy_light_sequence")  # heavy_light_sequence or "CDRs_H1L1"
    LABEL_COL = os.environ.get("ANTIBERTY_LABEL_COL", "WT_label")  # only for labeled test data
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Using device:", DEVICE)
    loaded = load_trained_model(MODEL_DIR)

    # DEBUG
    rt = loaded["runtime"]
    print("[INFO] Loaded runtime_config from run_config.json:")
    print(f"  head_type  = {loaded['head_type']}")
    print(f"  threshold  = {rt['threshold']}")
    print(f"  batch_size = {rt['batch_size']}")
    print(f"  max_length = {rt['max_length']}")

    # TEST EVALUATION: PREDICT + METRICS + EMBEDDINGS
    print("\nTEST prediction + evaluation...")

    df_test_pred = predict_csv(
        csv_path=TEST_CSV,
        output_csv=os.path.join(OUTPUT_DIR, "test_predictions.csv"),
        loaded=loaded,
        seq_col=SEQ_COL,
        label_col=LABEL_COL,
    )

    metrics = evaluate_predictions(df_test_pred)
    print("\nTEST METRICS")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    # Save metrics as JSON
    with open(os.path.join(OUTPUT_DIR, "test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nTEST embeddings extraction...")
    extract_embeddings(
        csv_path=TEST_CSV,
        output_dir=OUTPUT_DIR,
        loaded=loaded,
        seq_col=SEQ_COL,
        prefix="test"
    )

    # UNLABELED: PREDICT + EMBEDDINGS
    if UNLABELED_CSV:
        print("\nUNLABELED prediction...")

        predict_csv(
            csv_path=UNLABELED_CSV,
            output_csv=os.path.join(OUTPUT_DIR, "unlabeled_predictions.csv"),
            loaded=loaded,
            seq_col=SEQ_COL,
            label_col=None,
        )

        print("\nUNLABELED embeddings extraction...")
        extract_embeddings(
            csv_path=UNLABELED_CSV,
            output_dir=OUTPUT_DIR,
            loaded=loaded,
            seq_col=SEQ_COL,
            prefix="unlabeled"
        )
    else:
        print("No unlabeled CSV supplied; skipping unlabeled prediction and embeddings.")

    print("\n[DONE] All outputs saved to:", OUTPUT_DIR)
