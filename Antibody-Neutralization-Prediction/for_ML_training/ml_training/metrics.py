import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix,
)


def compute_metrics(y_true, y_pred, y_prob=None):
    """Compute binary classification metrics used in the notebook."""
    labels = [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()

    has_two_classes = pd.Series(y_true).nunique() > 1

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob) if y_prob is not None and has_two_classes else np.nan,
        "avg_precision": average_precision_score(y_true, y_prob) if y_prob is not None and has_two_classes else np.nan,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def save_results_to_csv(results_dict, outfile):
    df = pd.DataFrame([results_dict])
    df.to_csv(outfile, index=False)
    print("Results saved to:", outfile)


def save_cv_results(grid, outfile):
    df = pd.DataFrame(grid.cv_results_)
    df.to_csv(outfile, index=False)
    print("CV results saved to:", outfile)
