"""Fit the approved model and evaluate the reserved period once."""

import hashlib
import json
from datetime import date
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from threadpoolctl import threadpool_limits

from build_training_data import read_lots
from features import PLUTO_FIELDS, build_features
from run_experiment import CATEGORIES, ROOT, SingleThreadCatBoost, development_data, estimator_for

OUTPUT = ROOT / "final_model"
CONFIG = OUTPUT / "frozen_config.json"
RESULT = OUTPUT / "holdout_result.json"


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def model_frame(table, config):
    frame = table[config["features"]].copy()
    for name in frame:
        if name in CATEGORIES:
            frame[name] = frame[name].fillna(config["categorical_missing"])
        else:
            frame[name] = frame[name].astype(float)
    return frame


def psi_edges(series, bins):
    values = series.dropna()
    interior = np.unique(values.quantile(np.arange(1, bins) / bins))
    interior = interior[(interior > values.min()) & (interior < values.max())]
    return np.r_[-np.inf, interior, np.inf]


def psi_counts(series, edges):
    counts, _ = np.histogram(series.dropna(), bins=edges)
    return np.r_[counts, int(series.isna().sum())]


def drift(development, holdout, bins, pseudocount):
    features = {}
    for name, (edges, base) in bins.items():
        later = psi_counts(holdout[name], edges)
        p = (base + pseudocount) / (sum(base) + pseudocount * len(base))
        q = (later + pseudocount) / (sum(later) + pseudocount * len(later))
        features[name] = {
            "psi": float(np.sum((q - p) * np.log(q / p))),
            "development_bin_counts": base.tolist(),
            "holdout_bin_counts": later.tolist(),
        }
    return {
        "numeric": features,
        "missing_rates": {name: {"development": float(development[name].isna().mean()),
                                 "holdout": float(holdout[name].isna().mean())}
                          for name in development.columns},
        "unseen_category_rows": {
            name: int((holdout[name].notna() & ~holdout[name].isin(development[name].dropna())).sum())
            for name in CATEGORIES
        },
    }


def save_reliability_plot(points):
    # Plot on a fixed unit-square scale so the diagonal is visually meaningful.
    marks = []
    for tick in range(6):
        value = tick / 5
        x, y = 65 + 300 * value, 340 - 300 * value
        marks.append(f'<path d="M {x} 340 V 40 M 65 {y} H 365" stroke="#e2e8f0"/>')
        marks.append(f'<text x="{x}" y="359" text-anchor="middle">{value:g}</text>')
        marks.append(f'<text x="57" y="{y + 4}" text-anchor="end">{value:g}</text>')
    for point in points:
        x = 65 + 300 * point["mean_probability"]
        y = 340 - 300 * point["observed_share"]
        marks.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="#0369a1"/>')
    (OUTPUT / "reliability.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="410" height="398" viewBox="0 0 410 398" '
        'role="img" aria-label="Holdout reliability plot with observed share against mean predicted probability">'
        '<rect width="410" height="398" fill="white"/><g fill="#172554" font-family="sans-serif" font-size="12">'
        '<text x="215" y="24" font-size="16" text-anchor="middle">Holdout reliability</text>'
        + "".join(marks)
        + '<path d="M65 40 V340 H365" fill="none" stroke="#475569"/>'
        '<path d="M65 340 L365 40" stroke="#64748b" stroke-dasharray="5 4"/>'
        '<text x="215" y="382" text-anchor="middle">Mean predicted probability</text>'
        '<text transform="translate(18 190) rotate(-90)" text-anchor="middle">Observed positive share</text>'
        '</g></svg>\n', encoding="utf-8")


def main():
    if RESULT.exists():
        raise SystemExit("The one-time evaluation has already been reserved. See holdout_result.json.")

    raw_config = CONFIG.read_bytes()
    config = json.loads(raw_config)
    chosen = json.loads((ROOT / "experiments" / "5_drop_garage.result.json").read_text(encoding="utf-8"))
    if any(config[key] != chosen[key] for key in ("features", "parameters")):
        raise ValueError("The frozen model settings differ from the approved development run")

    development, _ = development_data()
    features = config["features"]
    train = model_frame(development, config)
    model = estimator_for("catboost", config["parameters"], features, config["seed"])
    model.fit(train, development["label"], cat_features=list(CATEGORIES))
    model_path = OUTPUT / "model.cbm"
    model.save_model(str(model_path))

    example_bbl = 4_031_820_022
    example_date = date(2025, 6, 15)
    lots = read_lots(ROOT / "data" / "raw" / "nyc_pluto_24v2_csv.zip", {example_bbl})
    lot = lots[example_bbl]
    example_features = build_features(lot, example_date)
    payload = {name: example_features[name] for name in features}
    example = model_frame(pd.DataFrame([payload]), config)
    restored = SingleThreadCatBoost()
    restored.load_model(str(model_path))
    probability = float(restored.predict_proba(example)[0, 1])
    if list(restored.feature_names_) != features or probability != model.predict_proba(example)[0, 1]:
        raise ValueError("The saved model does not reproduce the example")

    write_json(OUTPUT / "example.json", {
        "bbl": str(example_bbl), "address": lot["address"], "sale_date": example_date.isoformat(),
        "raw_lot": {name: lot[name] for name in PLUTO_FIELDS},
        "features": payload, "probability_above_median": probability,
    })

    development_features = development[features]
    psi_bins = {}
    for name in config["psi_features"]:
        edges = psi_edges(development_features[name], config["psi_quantiles"])
        psi_bins[name] = (edges, psi_counts(development_features[name], edges))
    metadata = {
        **config,
        "training_rows": len(development),
        "catboost_version": version("catboost"),
        "frozen_config_sha256": hashlib.sha256(raw_config).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "psi_internal_edges": {name: edges[1:-1].tolist() for name, (edges, _) in psi_bins.items()},
    }
    write_json(OUTPUT / "metadata.json", metadata)

    # Reserve the evaluation before opening the holdout. A second invocation stops here.
    with RESULT.open("x", encoding="utf-8") as handle:
        json.dump({"status": "evaluation_started", "config_sha256": metadata["frozen_config_sha256"]}, handle)
    holdout = pd.read_csv(
        ROOT / "data" / "holdout.csv", usecols=["sale_date", "label", *features],
        dtype={name: str for name in CATEGORIES}, parse_dates=["sale_date"],
    )
    if not holdout["sale_date"].between(*config["holdout_period"]).all() or set(holdout["label"]) != {0, 1}:
        raise ValueError("Holdout data is outside the frozen date range or is missing a class")
    y = holdout["label"]
    probabilities = restored.predict_proba(model_frame(holdout, config))[:, list(restored.classes_).index(1)]
    predicted = probabilities >= config["evaluation_threshold"]
    observed, average = calibration_curve(y, probabilities, n_bins=config["calibration_bins"], strategy="uniform")
    points = [{"mean_probability": float(x), "observed_share": float(y)} for x, y in zip(average, observed)]
    result = {
        "status": "complete", "config_sha256": metadata["frozen_config_sha256"],
        "holdout_rows": len(holdout), "development_positive_share": float(development["label"].mean()),
        "holdout_positive_share": float(y.mean()),
        "scores": {
            "brier_loss": brier_score_loss(y, probabilities), "roc_auc": roc_auc_score(y, probabilities),
            "accuracy": accuracy_score(y, predicted), "precision": precision_score(y, predicted),
            "recall": recall_score(y, predicted), "f1": f1_score(y, predicted),
        },
        "reliability": points,
        "drift": drift(development_features, holdout[features], psi_bins, config["psi_pseudocount"]),
    }
    staged = RESULT.with_suffix(".tmp")
    write_json(staged, result)
    staged.replace(RESULT)
    save_reliability_plot(points)
    print(json.dumps(result["scores"], indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
