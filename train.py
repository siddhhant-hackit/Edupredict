"""Batches (KMeans) + compares risk models & soft-voting ensemble with CV, keeps the best.
Usage: python train.py [your_file.csv]"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import (
    apply_model,
    clean_cols,
    detect_features,
    find_id,
    find_target,
    load,
    make_stats,
    prepare,
    target_to_fail,
)

warnings.filterwarnings("ignore")

NAMES = {
    3: ["Top Performers", "Steady Learners", "Needs Support"],
    4: ["Top Performers", "Steady Learners", "Needs Support", "At Risk"],
    5: ["Top Performers", "Strong", "Steady Learners", "Needs Support", "At Risk"],
    6: ["Elite", "Top Performers", "Strong", "Steady Learners", "Needs Support", "At Risk"],
}


def candidates(y):
    base = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ("Random Forest", RandomForestClassifier(300, class_weight="balanced", random_state=42)),
    ]
    try:
        from xgboost import XGBClassifier

        base.append(
            (
                "XGBoost",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=3,
                    learning_rate=0.1,
                    eval_metric="logloss",
                    scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),
                    random_state=42,
                ),
            )
        )
    except ImportError:
        print("XGBoost not installed, skipped (pip install xgboost)")

    models = dict(base)
    models["Ensemble (Voting)"] = VotingClassifier(estimators=base, voting="soft")
    return models


def _feature_importances(final_model, feats):
    if hasattr(final_model, "feature_importances_"):
        vals = final_model.feature_importances_
    elif hasattr(final_model, "coef_"):
        vals = np.abs(final_model.coef_[0])
    elif hasattr(final_model, "estimators_"):
        parts = []
        for est in final_model.estimators_:
            v = est.feature_importances_ if hasattr(est, "feature_importances_") else np.abs(est.coef_[0])
            parts.append(v / (v.sum() or 1.0))
        vals = np.mean(parts, axis=0)
    else:
        vals = np.ones(len(feats))
    vals = vals / (vals.sum() or 1.0) * 100
    return sorted(zip(feats, vals), key=lambda t: -t[1])


def train_bundle(source="data/students.csv", k_choice="auto", save_outputs=True):
    if isinstance(source, pd.DataFrame):
        raw = clean_cols(source)
    else:
        if not os.path.exists(source):
            if source != "data/students.csv":
                files = os.listdir("data") if os.path.isdir("data") else []
                raise FileNotFoundError(
                    f"File not found: {source}. Files inside data: {files}"
                )
            import generate_data

            generate_data.main()
        raw = clean_cols(load(source))

    target = find_target(raw)
    feats = detect_features(raw, target)
    if len(feats) < 2:
        raise ValueError("Need at least 2 numeric columns. Found: " + str(feats))

    df = prepare(raw, feats)
    stats = make_stats(df, feats)
    print("Features used :", feats)
    print("Target column :", target or "none (lowest 25% overall score = at risk)")
    ignored = [c for c in raw.columns if c not in feats and c != target]
    print("Not used (ids / text columns):", ignored)

    scaler = StandardScaler().fit(df[feats])
    X = scaler.transform(df[feats])
    sign = np.array([-1 if stats[f]["neg"] else 1 for f in feats])

    # 1) Batches: auto silhouette or explicit k in 3..6
    if isinstance(k_choice, int) or (isinstance(k_choice, str) and k_choice.isdigit()):
        k = int(np.clip(int(k_choice), 3, 6))
        km = KMeans(k, n_init=10, random_state=42).fit(X)
        sil = silhouette_score(X, km.labels_)
        print(f"Chosen batches (manual): {k}  silhouette={sil:.3f}")
    else:
        best = None
        for k_cand in range(3, min(7, len(df))):
            km_cand = KMeans(k_cand, n_init=10, random_state=42).fit(X)
            s = silhouette_score(X, km_cand.labels_)
            print(f"k={k_cand}  silhouette={s:.3f}")
            if best is None or s > best[0]:
                best = (s, k_cand, km_cand)
        _, k, km = best
        print(f"Chosen batches: {k}")

    rank = np.argsort(-(km.cluster_centers_ * sign).mean(axis=1))
    names = {int(c): NAMES[k][i] for i, c in enumerate(rank)}

    # 2) Target: 1 = Fail (at risk)
    y = None
    target_rule = "lowest 25% overall score treated as Fail"
    if target:
        fail, how = target_to_fail(raw[target])
        y = fail.astype(int)
        target_rule = how
        print(f"Target rule   : {how}")
        if y.sum() < 5 or (1 - y).sum() < 5:
            print("Warning: too few Pass or Fail rows, using lowest 25% overall score instead.")
            y = None
    if y is None:
        comp = (X * sign).mean(axis=1)
        y = (comp <= np.percentile(comp, 25)).astype(int)

    # 3) Compare models with stratified 5-fold CV (scaler refit inside each fold)
    models = candidates(y)
    n_splits = max(2, min(5, int(np.bincount(y).min())))
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=42)
    compare = []
    for name, m in models.items():
        r = cross_validate(
            make_pipeline(StandardScaler(), m),
            df[feats].values,
            y,
            cv=cv,
            scoring={
                "acc": "accuracy",
                "f1": "f1",
                "rec": "recall",
                "auc": "roc_auc",
                "brier": "neg_brier_score",
            },
        )
        compare.append(
            {
                "model": name,
                "acc": round(float(r["test_acc"].mean() * 100), 1),
                "f1": round(float(r["test_f1"].mean() * 100), 1),
                "rec": round(float(r["test_rec"].mean() * 100), 1),
                "auc": round(float(r["test_auc"].mean() * 100), 1),
                "brier": round(float(-r["test_brier"].mean()), 3),
            }
        )
    print("\nModel comparison (5-fold CV, % scores):")
    print(pd.DataFrame(compare).to_string(index=False))
    top = max(compare, key=lambda r: (r["f1"], r["auc"], -r["brier"]))
    bname = top["model"]
    print(f"\nBest model: {bname} (highest F1 for at-risk students)")

    # 4) Leak-free hold-out check on raw features, then final fit on all scaled data
    raw_X = df[feats].values
    Xtr, Xte, ytr, yte = train_test_split(raw_X, y, test_size=0.2, stratify=y, random_state=42)
    hold_pipe = make_pipeline(StandardScaler(), clone(models[bname])).fit(Xtr, ytr)
    pred = hold_pipe.predict(Xte)
    prob = hold_pipe.predict_proba(Xte)[:, 1]
    metrics = {
        "accuracy": round(accuracy_score(yte, pred) * 100, 1),
        "f1": round(f1_score(yte, pred) * 100, 1),
        "brier": round(float(brier_score_loss(yte, prob)), 3),
        "cv": top["acc"],
        "batches": k,
        "target_rule": target_rule,
    }
    print(metrics, "\nConfusion matrix [rows: Pass, Fail]:\n", confusion_matrix(yte, pred, labels=[0, 1]))

    final = clone(models[bname]).fit(X, y)
    imp = _feature_importances(final, feats)

    bundle = {
        "scaler": scaler,
        "kmeans": km,
        "model": final,
        "best": bname,
        "compare": compare,
        "pca": PCA(2).fit(X),
        "names": names,
        "order": [names[int(c)] for c in rank],
        "metrics": metrics,
        "features": feats,
        "stats": stats,
        "show": [f for f, _ in imp[:3]],
        "idcol": find_id(raw, feats, target),
        "bg": X[np.random.default_rng(0).choice(len(X), min(100, len(X)), replace=False)],
        "importance": [{"feature": f, "value": round(float(v), 1)} for f, v in imp],
    }

    scored = apply_model(df, bundle)
    if save_outputs:
        os.makedirs("model", exist_ok=True)
        os.makedirs("data", exist_ok=True)
        joblib.dump(bundle, "model/bundle.pkl")
        scored.to_csv("data/students_batched.csv", index=False)
        print("Saved model/bundle.pkl and data/students_batched.csv")
    return bundle, scored


def main(path="data/students.csv"):
    try:
        train_bundle(path)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/students.csv")
