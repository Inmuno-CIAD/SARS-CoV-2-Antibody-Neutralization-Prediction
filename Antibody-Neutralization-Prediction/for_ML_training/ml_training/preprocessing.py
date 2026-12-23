from collections import Counter

import numpy as np
from imblearn.over_sampling import RandomOverSampler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, chi2
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def oversample(X, y, use_oversampling=True, random_state=42):
    counter_before = Counter(y)
    n_neg_before = counter_before.get(0, 0)
    n_pos_before = counter_before.get(1, 0)

    print(f"Original data shape: {len(y)} samples")
    print(f"   - Non-neutralizing (0): {n_neg_before}")
    print(f"   - Neutralizing (1): {n_pos_before}")
    print(f"   - Ratio: {n_pos_before / max(n_neg_before, 1):.3f}")

    if not use_oversampling:
        print("Without oversampling\n")
        return X, y

    print("Oversampling ...")
    ros = RandomOverSampler(random_state=random_state)
    X_res, y_res = ros.fit_resample(X, y)

    counter_after = Counter(y_res)
    print(f"After oversampling: {len(y_res)} samples")
    print(f"   - Non-neutralizing (0): {counter_after[0]}")
    print(f"   - Neutralizing (1): {counter_after[1]}\n")

    return X_res, y_res


def build_scaler(scaling_method="standard"):
    if scaling_method is None:
        return None
    if scaling_method == "standard":
        return StandardScaler()
    if scaling_method == "minmax":
        return MinMaxScaler()
    raise ValueError(f"Invalid scaling method: {scaling_method}")


def parse_threshold(threshold, importances):
    if isinstance(threshold, str):
        if threshold == "mean":
            return np.mean(importances)
        if threshold == "median":
            return np.median(importances)
        if "*mean" in threshold:
            factor = float(threshold.replace("*mean", ""))
            return factor * np.mean(importances)
        raise ValueError(f"Invalid threshold: {threshold}")
    return threshold


def build_reducer(
    X_fit,
    y_fit,
    reduction_method=None,
    n_components=None,
    reduction_threshold=None,
    selector_estimator="rf",
    random_state=42,
):
    """Build dimensionality reduction or feature selection step."""
    if reduction_method is None:
        return None

    n_features = X_fit.shape[1]

    if reduction_method == "pca":
        if n_components is None:
            raise ValueError("n_components must be set when using PCA")
        return PCA(n_components=min(n_components, n_features), random_state=random_state)

    if reduction_method == "selectkbest":
        if n_components is None:
            raise ValueError("n_components must be set when using SelectKBest")
        # chi2 requires non-negative values. If your embeddings contain negative values,
        # prefer PCA or SelectFromModel.
        return SelectKBest(score_func=chi2, k=min(n_components, n_features))

    if reduction_method == "selectfrommodel":
        if reduction_threshold is None:
            raise ValueError("reduction_threshold must be set for SelectFromModel")

        if selector_estimator == "xgb":
            from xgboost import XGBClassifier

            estimator = XGBClassifier(
                n_estimators=400,
                learning_rate=0.1,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=random_state,
                n_jobs=-1,
            )
        elif selector_estimator == "rf":
            estimator = RandomForestClassifier(
                n_estimators=500,
                random_state=random_state,
                n_jobs=-1,
            )
        else:
            raise ValueError("selector_estimator must be 'rf' or 'xgb'")

        estimator.fit(X_fit, y_fit)
        threshold = parse_threshold(reduction_threshold, estimator.feature_importances_)
        return SelectFromModel(estimator, threshold=threshold, prefit=True)

    raise ValueError(f"Invalid reduction method: {reduction_method}")
