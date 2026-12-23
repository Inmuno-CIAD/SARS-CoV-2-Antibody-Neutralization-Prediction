import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .metrics import compute_metrics, save_results_to_csv
from .preprocessing import build_reducer, build_scaler, oversample


def get_positive_probability(model, X):
    """Return probability of class 1 when available."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def build_pipeline(
    clf,
    X_fit,
    y_fit,
    scaling_method="standard",
    reduction_method=None,
    n_components=None,
    reduction_threshold=None,
    selector_estimator="rf",
):
    steps = []

    scaler = build_scaler(scaling_method)
    if scaler is not None:
        steps.append(("scaler", scaler))

    reducer = build_reducer(
        X_fit=X_fit,
        y_fit=y_fit,
        reduction_method=reduction_method,
        n_components=n_components,
        reduction_threshold=reduction_threshold,
        selector_estimator=selector_estimator,
    )
    if reducer is not None:
        steps.append(("reduce", reducer))

    steps.append(("clf", clf))
    return Pipeline(steps)


def train_model(
    clf,
    X_train,
    y_train,
    X_val,
    y_val,
    outfile,
    model_name="model",
    scaling_method="standard",
    reduction_method=None,
    n_components=None,
    reduction_threshold=None,
    use_oversampling=True,
    selector_estimator="rf",
):
    print(f"\n=========== TRAINING {model_name} ===========")

    Xb, yb = oversample(X_train, y_train, use_oversampling=use_oversampling)

    pipe = build_pipeline(
        clf=clf,
        X_fit=Xb,
        y_fit=yb,
        scaling_method=scaling_method,
        reduction_method=reduction_method,
        n_components=n_components,
        reduction_threshold=reduction_threshold,
        selector_estimator=selector_estimator,
    )

    pipe.fit(Xb, yb)

    y_pred = pipe.predict(X_val)
    y_prob = get_positive_probability(pipe, X_val)
    metrics = compute_metrics(y_val, y_pred, y_prob)
    print("Validation metrics:", metrics)

    save_results_to_csv(metrics, outfile.replace(".csv", "_val.csv"))

    model_path = outfile.replace(".csv", "_model.joblib")
    joblib.dump(pipe, model_path)
    print("Model saved to:", model_path)

    return pipe, metrics


def train_SVM(
    X_train,
    y_train,
    X_val,
    y_val,
    outfile,
    C=5,
    gamma="scale",
    kernel="rbf",
    class_weight="balanced",
    SCALING_METHOD="standard",
    REDUCTION_METHOD=None,
    N_COMPONENTS=None,
    REDUCTION_THRESHOLD=None,
    USE_OVERSAMPLING=True,
    SELECTOR_ESTIMATOR="xgb",
):
    clf = SVC(
        C=C,
        gamma=gamma,
        kernel=kernel,
        probability=True,
        class_weight=class_weight,
    )
    return train_model(
        clf,
        X_train,
        y_train,
        X_val,
        y_val,
        outfile,
        model_name="SVM",
        scaling_method=SCALING_METHOD,
        reduction_method=REDUCTION_METHOD,
        n_components=N_COMPONENTS,
        reduction_threshold=REDUCTION_THRESHOLD,
        use_oversampling=USE_OVERSAMPLING,
        selector_estimator=SELECTOR_ESTIMATOR,
    )


def train_RF(
    X_train,
    y_train,
    X_val,
    y_val,
    outfile,
    n_estimators=700,
    max_depth=None,
    min_samples_leaf=1,
    bootstrap=True,
    max_features="sqrt",
    class_weight="balanced",
    SCALING_METHOD="standard",
    REDUCTION_METHOD=None,
    N_COMPONENTS=None,
    REDUCTION_THRESHOLD=None,
    USE_OVERSAMPLING=True,
    SELECTOR_ESTIMATOR="rf",
):
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        bootstrap=bootstrap,
        max_features=max_features,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1,
    )
    return train_model(
        clf,
        X_train,
        y_train,
        X_val,
        y_val,
        outfile,
        model_name="Random Forest",
        scaling_method=SCALING_METHOD,
        reduction_method=REDUCTION_METHOD,
        n_components=N_COMPONENTS,
        reduction_threshold=REDUCTION_THRESHOLD,
        use_oversampling=USE_OVERSAMPLING,
        selector_estimator=SELECTOR_ESTIMATOR,
    )


def train_XGB(
    X_train,
    y_train,
    X_val,
    y_val,
    outfile,
    learning_rate=0.03,
    max_depth=8,
    subsample=0.85,
    colsample_bytree=0.85,
    n_estimators=900,
    gamma=0.1,
    reg_lambda=1,
    reg_alpha=0.0,
    scale_pos_weight=1,
    SCALING_METHOD="standard",
    REDUCTION_METHOD=None,
    N_COMPONENTS=None,
    REDUCTION_THRESHOLD=None,
    USE_OVERSAMPLING=True,
    SELECTOR_ESTIMATOR="rf",
):
    from xgboost import XGBClassifier

    clf = XGBClassifier(
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        n_estimators=n_estimators,
        gamma=gamma,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    return train_model(
        clf,
        X_train,
        y_train,
        X_val,
        y_val,
        outfile,
        model_name="XGBoost",
        scaling_method=SCALING_METHOD,
        reduction_method=REDUCTION_METHOD,
        n_components=N_COMPONENTS,
        reduction_threshold=REDUCTION_THRESHOLD,
        use_oversampling=USE_OVERSAMPLING,
        selector_estimator=SELECTOR_ESTIMATOR,
    )


def train_LGBM(
    X_train,
    y_train,
    X_val,
    y_val,
    outfile,
    num_leaves=40,
    learning_rate=0.05,
    n_estimators=700,
    max_depth=-1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1,
    reg_alpha=0,
    min_child_samples=50,
    min_split_gain=0,
    class_weight=None,
    SCALING_METHOD="standard",
    REDUCTION_METHOD=None,
    N_COMPONENTS=None,
    REDUCTION_THRESHOLD=None,
    USE_OVERSAMPLING=True,
    SELECTOR_ESTIMATOR="rf",
):
    from lightgbm import LGBMClassifier

    clf = LGBMClassifier(
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        min_child_samples=min_child_samples,
        min_split_gain=min_split_gain,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1,
    )
    return train_model(
        clf,
        X_train,
        y_train,
        X_val,
        y_val,
        outfile,
        model_name="LightGBM",
        scaling_method=SCALING_METHOD,
        reduction_method=REDUCTION_METHOD,
        n_components=N_COMPONENTS,
        reduction_threshold=REDUCTION_THRESHOLD,
        use_oversampling=USE_OVERSAMPLING,
        selector_estimator=SELECTOR_ESTIMATOR,
    )


def train_KNN(
    X_train,
    y_train,
    X_val,
    y_val,
    outfile,
    n_neighbors=15,
    weights="distance",
    metric="minkowski",
    p=1,
    SCALING_METHOD="standard",
    REDUCTION_METHOD=None,
    N_COMPONENTS=None,
    REDUCTION_THRESHOLD=None,
    USE_OVERSAMPLING=True,
    SELECTOR_ESTIMATOR="rf",
):
    clf = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights,
        metric=metric,
        p=p,
    )
    return train_model(
        clf,
        X_train,
        y_train,
        X_val,
        y_val,
        outfile,
        model_name="KNN",
        scaling_method=SCALING_METHOD,
        reduction_method=REDUCTION_METHOD,
        n_components=N_COMPONENTS,
        reduction_threshold=REDUCTION_THRESHOLD,
        use_oversampling=USE_OVERSAMPLING,
        selector_estimator=SELECTOR_ESTIMATOR,
    )
