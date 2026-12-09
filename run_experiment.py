"""Run one saved comparison using only the January–June 2025 labels."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from joblib import parallel_backend
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parent
CATEGORIES = ("zipcode", "bldgclass", "proxcode")


class SingleThreadCatBoost(CatBoostClassifier):
    """Use one thread for scoring as well as fitting."""

    def predict_proba(self, X, **kwargs):
        kwargs.setdefault("thread_count", 1)
        return super().predict_proba(X, **kwargs)


def development_data():
    columns = ["sale_date", "label", *FEATURE_NAMES]
    table = pd.read_csv(ROOT / "data" / "development.csv", usecols=columns,
                        dtype={name: str for name in CATEGORIES}, parse_dates=["sale_date"])
    dates = table["sale_date"]
    if not dates.between("2025-01-01", "2025-06-30").all() or set(table["label"]) != {0, 1}:
        raise ValueError("Expected binary labels and dates in January–June 2025")
    month = dates.dt.month.to_numpy()
    folds = [(np.flatnonzero(month < m), np.flatnonzero(month == m)) for m in (4, 5, 6)]
    for train, validate in folds:
        if set(table["label"].iloc[train]) != {0, 1} or set(table["label"].iloc[validate]) != {0, 1}:
            raise ValueError("Each training and validation period must contain both classes")
    return table, folds


def estimator_for(family, parameters, columns, seed):
    if family == "dummy":
        return DummyClassifier(strategy="prior")
    categories = [name for name in columns if name in CATEGORIES]
    if family == "catboost":
        return SingleThreadCatBoost(**parameters, random_seed=seed,
                                    thread_count=1, verbose=False, allow_writing_files=False)
    if family != "logistic":
        raise ValueError(f"Unknown model family: {family}")
    numeric = [name for name in columns if name not in categories]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore"), categories),
    ])
    # In scikit-learn 1.8, l1_ratio 0 is L2 and 1 is L1.
    settings = parameters.copy()
    settings["l1_ratio"] = {"l2": 0, "l1": 1}[settings.pop("penalty")]
    return make_pipeline(preprocess, LogisticRegression(
        **settings, solver="liblinear", max_iter=2000, random_state=seed))


def search_space(family, ranges):
    if family == "logistic":
        return {
            "logisticregression__C": loguniform(*ranges["C"]),
            "logisticregression__l1_ratio": [{"l2": 0, "l1": 1}[p] for p in ranges["penalty"]],
        }
    return {
        "iterations": randint(ranges["iterations"][0], ranges["iterations"][1] + 1),
        "depth": randint(ranges["depth"][0], ranges["depth"][1] + 1),
        "learning_rate": loguniform(*ranges["learning_rate"]),
        "l2_leaf_reg": loguniform(*ranges["l2_leaf_reg"]),
    }


def removal_reference(directory):
    configs = sorted(path for path in directory.glob("[1-4]_*.json")
                     if not path.name.endswith(".result.json"))
    if len(configs) != 4:
        raise ValueError("Run comparisons 1–4 before the garage removal")
    results = [json.loads(path.with_suffix(".result.json").read_text(encoding="utf-8"))
               for path in configs]
    return min(results, key=lambda result: (result["mean_brier"], result["run"]))


def run(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    table, folds = development_data()
    columns = [name for name in FEATURE_NAMES if name not in config["drop"]]
    family, parameters = config["family"], config["parameters"]
    reference = config["reference"]
    if family == "from_reference":
        prior = removal_reference(config_path.parent)
        family, parameters = prior["family"], prior["parameters"]
        reference = prior["run"]
    seed, workers = config["seed"], config["workers"]
    X = table[columns].copy()
    for name in CATEGORIES:
        if name in X:
            X[name] = X[name].fillna("Unknown")
    y = table["label"]
    model = estimator_for(family, parameters, columns, seed)
    fit_options = {"cat_features": [name for name in CATEGORIES if name in X]} if family == "catboost" else {}
    tuning = []
    if config["trials"]:
        search = RandomizedSearchCV(
            model, search_space(family, config["search"]), n_iter=config["trials"],
            cv=folds, scoring="neg_brier_score", random_state=seed, n_jobs=workers,
            refit=False, error_score="raise", verbose=2)
        with parallel_backend("threading"):
            search.fit(X, y, **fit_options)
        tuning = [{"settings": settings, "mean_brier": float(-score)}
                  for settings, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])]
        best = search.best_params_
        if family == "logistic":
            parameters = {"C": best["logisticregression__C"],
                          "penalty": "l1" if best["logisticregression__l1_ratio"] == 1 else "l2"}
        else:
            parameters = {**parameters, **best}
        model = estimator_for(family, parameters, columns, seed)

    scores, importances = [], []
    for train, validate in folds:
        fitted = clone(model).fit(X.iloc[train], y.iloc[train], **fit_options)
        X_val, y_val = X.iloc[validate], y.iloc[validate]
        probability = fitted.predict_proba(X_val)[:, list(fitted.classes_).index(1)]
        prediction = probability >= 0.50
        scores.append({
            "month": table["sale_date"].iloc[validate[0]].strftime("%Y-%m"),
            "train_rows": len(train), "train_positives": int(y.iloc[train].sum()),
            "validation_rows": len(validate), "validation_positives": int(y_val.sum()),
            "brier": brier_score_loss(y_val, probability),
            "roc_auc": roc_auc_score(y_val, probability),
            "accuracy": accuracy_score(y_val, prediction),
            "precision": precision_score(y_val, prediction, zero_division=0),
            "recall": recall_score(y_val, prediction, zero_division=0),
            "f1": f1_score(y_val, prediction, zero_division=0),
        })
        if family != "dummy":
            result = permutation_importance(fitted, X_val, y_val, scoring="neg_brier_score",
                                            n_repeats=5, random_state=seed, n_jobs=1)
            importances.append(result.importances_mean)

    output = {
        "run": config["run"], "reference": reference, "expectation": config["expectation"],
        "family": family, "parameters": parameters, "features": columns,
        "mean_brier": float(np.mean([row["brier"] for row in scores])), "folds": scores,
        "permutation_brier_increase": dict(zip(columns, np.mean(importances, axis=0))) if importances else {},
        "tuning_trials": tuning,
        "versions": {name: version(name) for name in ("scikit-learn", "catboost", "pandas", "numpy", "scipy")},
    }
    path = config_path.with_suffix(".result.json")
    path.write_text(json.dumps(output, indent=2, allow_nan=False, default=np.generic.item) + "\n",
                    encoding="utf-8")
    print(f"{config_path.stem}: {output['mean_brier']:.6f} -> {path.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="+", type=Path)
    with threadpool_limits(limits=1):
        for config_path in parser.parse_args().config:
            run(config_path)
