import os
from pathlib import Path

from ml_training.io_utils import load_embedding_and_labels
from ml_training.training import train_KNN, train_RF, train_SVM, train_XGB, train_LGBM

"""
SCRIPT DESCRIPTION
This script runs the training of multiple classical machine learning
models to predict antibody neutralization from precomputed embeddings.

Before running the script, configure the following as needed:
    1) File paths (use the environment variables documented in README.md)
            - Training embeddings CSV
            - Validation embeddings CSV
            - Training labels CSV
            - Validation labels CSV
            - Output directory
    2) Label column name
    3) Output prefix (optional)
            - Modify the PREFIX variable to match the experiment name
    4) Model parameters (optional)
            - Hyperparameters can be adjusted directly in each model call

For each trained model, the script generates:
    1) Trained model files (.joblib)
    2) Validation metrics CSV files
""" 

# ==========================================================
# GLOBAL PATHS AND EXPERIMENT SETTINGS 
# ==========================================================

# Default paths are relative to the repository root.
REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_OUTDIR = Path(os.environ.get("ML_OUTPUT_DIR", str(REPO_ROOT / "results" / "classical_ml")))
PREFIX = "heavy_light_cnn_afterfinetune"

LABEL_COLUMN = "WT_label"  # Column name in the label CSV file that contains the target labels.

# The embedding location depends on the archived model run.
# Supply the two actual paths instead of relying on machine-specific paths.
TRAIN_EMB_PATH = os.environ.get("ML_TRAIN_EMB_CSV")
VAL_EMB_PATH = os.environ.get("ML_VAL_EMB_CSV")
if not TRAIN_EMB_PATH or not VAL_EMB_PATH:
    raise SystemExit("Set ML_TRAIN_EMB_CSV and ML_VAL_EMB_CSV before running.")

TRAIN_LABEL_PATH = os.environ.get("ML_TRAIN_LABEL_CSV", str(REPO_ROOT / "datasets" / "sarscov2_train.csv"))
VAL_LABEL_PATH = os.environ.get("ML_VAL_LABEL_CSV", str(REPO_ROOT / "datasets" / "sarscov2_valid.csv"))

BASE_OUTDIR.mkdir(parents=True, exist_ok=True)


def output_file(model_name, suffix):
    return str(BASE_OUTDIR / f"{PREFIX}_{model_name}_{suffix}.csv")


# ==========================================================
# LOAD DATA
# ==========================================================

X_train, y_train, train_ids = load_embedding_and_labels(
    TRAIN_EMB_PATH,
    TRAIN_LABEL_PATH,
    label_name=LABEL_COLUMN
)

X_val, y_val, val_ids = load_embedding_and_labels(
    VAL_EMB_PATH,
    VAL_LABEL_PATH,
    label_name=LABEL_COLUMN
)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)


# Example


pipe, metrics = train_SVM(
    X_train, y_train,
    X_val, y_val,
    outfile=output_file("SVM","heavy_light"),
    C=3,
    gamma=0.005,
    kernel="rbf",
    class_weight="balanced", 
    SCALING_METHOD="standard", 
    REDUCTION_METHOD="pca", 
    SELECTOR_ESTIMATOR=None,
    N_COMPONENTS=30,
    REDUCTION_THRESHOLD=None,
    USE_OVERSAMPLING = True 
)


pipe, metrics = train_RF(
    X_train, y_train,
    X_val, y_val,
    outfile=output_file("RF", "heavy_light"),
    n_estimators=300,
    max_depth=40, 
    bootstrap=True,
    max_features="sqrt",
    min_samples_leaf=2,
    class_weight="balanced",
    SCALING_METHOD=None, 
    REDUCTION_METHOD=None, 
     SELECTOR_ESTIMATOR=None,
    N_COMPONENTS=None, 
    REDUCTION_THRESHOLD="mean",
    USE_OVERSAMPLING = False
    )


pipe, metrics = train_XGB(
    X_train, y_train,
    X_val, y_val,
    outfile=output_file("XGB", "heavy_light"),
    learning_rate=0.01,
    max_depth=20,#20
    subsample=0.85,
    colsample_bytree=0.85,
    n_estimators=300,
    gamma=0,
    reg_lambda=3,
    reg_alpha=0.1,
    scale_pos_weight=1,
    SCALING_METHOD=None,
    REDUCTION_METHOD="pca",
     SELECTOR_ESTIMATOR=None,
    N_COMPONENTS=30,
    REDUCTION_THRESHOLD=None, 
    USE_OVERSAMPLING = True
    )


pipe, metrics = train_LGBM(
    X_train, y_train,
    X_val, y_val,
    outfile=output_file("LGBM", "heavy_light"),
    learning_rate=0.05,
    max_depth=15,
    subsample=0.85,
    min_child_samples=10,
    min_split_gain=0.01,
    colsample_bytree=0.85,
    n_estimators=600,
    num_leaves=30,
    reg_lambda=1,
    reg_alpha=0.1, 
    class_weight="balanced",
    SCALING_METHOD=None, 
    REDUCTION_METHOD= "pca", 
     SELECTOR_ESTIMATOR=None, 
    N_COMPONENTS=30,
    REDUCTION_THRESHOLD=None, 
    USE_OVERSAMPLING = False, 
    )


pipe, metrics = train_KNN(
    X_train, y_train,
    X_val, y_val,
    outfile=output_file("KNN", "heavy_light"),
    n_neighbors=15,
    weights="uniform",
    metric="euclidean",
    p=1,
    SCALING_METHOD="standard",
    REDUCTION_METHOD="selectfrommodel",
    SELECTOR_ESTIMATOR="rf", 
    N_COMPONENTS=None,
    REDUCTION_THRESHOLD="0.5*mean",
    USE_OVERSAMPLING=False,
)
