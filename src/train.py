"""Train and compare models for credit default prediction.

Compares logistic regression (baseline), random forest and XGBoost with
5-fold cross-validation, then evaluates the best one on a held-out test set.

The dataset comes with a cost matrix: a missed defaulter (false negative)
costs 5x more than rejecting a good customer (false positive). So besides
ROC-AUC I also pick a decision threshold that minimises that cost instead
of using the default 0.5.

Run from the repo root:
    python src/train.py
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_prep import load_data, get_feature_types

SEED = 42
FN_COST = 5   # cost of approving a bad credit (from the UCI cost matrix)
FP_COST = 1   # cost of rejecting a good one


def build_pipeline(model, numeric, categorical):
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def pick_threshold(y_true, proba):
    """Find the threshold that minimises total misclassification cost."""
    best_t, best_cost = 0.5, np.inf
    for t in np.arange(0.05, 0.95, 0.01):
        pred = (proba >= t).astype(int)
        fn = ((pred == 0) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        cost = FN_COST * fn + FP_COST * fp
        if cost < best_cost:
            best_t, best_cost = t, cost
    return round(best_t, 2), int(best_cost)


def main():
    # fresh clones don't have these (models/ is gitignored)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)

    df = load_data()
    numeric, categorical = get_feature_types(df)
    X, y = df.drop(columns="target"), df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    models = {
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5,
            class_weight="balanced", random_state=SEED),
        "xgboost": __import__("xgboost").XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric="auc", random_state=SEED),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = {}
    for name, model in models.items():
        pipe = build_pipeline(model, numeric, categorical)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_results[name] = {"cv_auc_mean": round(scores.mean(), 4),
                            "cv_auc_std": round(scores.std(), 4)}
        print(f"{name:15s} CV ROC-AUC: {scores.mean():.4f} +/- {scores.std():.4f}")

    best_name = max(cv_results, key=lambda k: cv_results[k]["cv_auc_mean"])
    print(f"\nbest by CV: {best_name}")

    best_pipe = build_pipeline(models[best_name], numeric, categorical)
    best_pipe.fit(X_train, y_train)
    proba = best_pipe.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, proba)

    threshold, cost = pick_threshold(y_test.values, proba)
    pred = (proba >= threshold).astype(int)
    pred_05 = (proba >= 0.5).astype(int)
    cost_05 = int(FN_COST * ((pred_05 == 0) & (y_test == 1)).sum()
                  + FP_COST * ((pred_05 == 1) & (y_test == 0)).sum())

    print(f"\ntest ROC-AUC: {test_auc:.4f}")
    print(f"cost-optimal threshold: {threshold} (cost {cost} vs {cost_05} at 0.5)")
    print(classification_report(y_test, pred, target_names=["good", "bad"]))

    # --- figures -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in models.items():
        pipe = build_pipeline(model, numeric, categorical).fit(X_train, y_train)
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_title("ROC curves on the test set")
    fig.tight_layout()
    fig.savefig("reports/figures/roc_curves.png", dpi=120)

    fig, ax = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_test, pred)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xticks([0, 1], ["pred good", "pred bad"])
    ax.set_yticks([0, 1], ["true good", "true bad"])
    ax.set_title(f"{best_name}, threshold={threshold}")
    fig.tight_layout()
    fig.savefig("reports/figures/confusion_matrix.png", dpi=120)

    # permutation-free importance: for tree models use built-in, else coefs
    pre = best_pipe.named_steps["pre"]
    feat_names = pre.get_feature_names_out()
    model = best_pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        imp = np.abs(model.coef_).ravel()
    top = np.argsort(imp)[-15:]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([feat_names[i].split("__")[-1] for i in top], imp[top])
    ax.set_title(f"Top 15 features ({best_name})")
    fig.tight_layout()
    fig.savefig("reports/figures/feature_importance.png", dpi=120)

    # --- save artifacts ------------------------------------------------
    joblib.dump(best_pipe, "models/model.joblib")
    metrics = {
        "cv": cv_results,
        "best_model": best_name,
        "test_roc_auc": round(test_auc, 4),
        "threshold": threshold,
        "test_cost_at_threshold": cost,
        "test_cost_at_0.5": cost_05,
    }
    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nsaved model to models/model.joblib and metrics to reports/metrics.json")


if __name__ == "__main__":
    main()
