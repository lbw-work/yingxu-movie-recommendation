"""Train and evaluate both completion-rate logistic regressions."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import pyarrow
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import (
    FILM_FEATURES, GENRE, USER_FEATURES, WATCH_COLUMNS, item_statistics, load_catalog,
    make_features, user_statistics, watch_events,
)

VARIANTS = {"film_only": FILM_FEATURES, "with_history": FILM_FEATURES + USER_FEATURES}
C_VALUES = (0.01, 0.1, 1.0, 10.0)
SCORED_SPLITS = ("train", "validation", "test")


def read_events(path, catalog):
    rows = pd.read_parquet(path, columns=WATCH_COLUMNS + ["watch_ge_80"])
    events = watch_events(rows, catalog)
    if len(events) == 0:
        raise ValueError(f"Empty viewing table: {path}")
    if not events["completed"].eq(rows["watch_ge_80"]).all():
        raise ValueError(f"Label disagrees with watched_pct >= 80: {path}")
    return events


def build_datasets(data_dir, catalog):
    splits = data_dir / "splits"
    events = {name: read_events(splits / f"{name}.parquet", catalog) for name in SCORED_SPLITS}
    histories = {name: read_events(splits / f"{name}_history.parquet", catalog) for name in ("validation", "test")}

    known_users = set()
    previous_end = None
    for name, rows in events.items():
        users = set(rows["user_id"])
        start = rows["last_watch_dt"].min()
        if not users.isdisjoint(known_users) or (previous_end is not None and start <= previous_end):
            raise ValueError(f"User or date overlap in {name} split.")
        known_users.update(users)
        previous_end = rows["last_watch_dt"].max()
    for name, history in histories.items():
        other_users = set().union(*(set(rows["user_id"]) for key, rows in events.items() if key != name))
        if history["last_watch_dt"].max() >= events[name]["last_watch_dt"].min():
            raise ValueError(f"{name} profile history overlaps its evaluation window.")
        if not other_users.isdisjoint(history["user_id"]):
            raise ValueError(f"{name} profile history contains users from another scored split.")

    train = events["train"]
    item_stats = item_statistics(train)
    features = {"train": make_features(
        train, catalog, item_statistics(train, before_day=True), user_statistics(train, before_day=True),
    )}
    for name, history in histories.items():
        features[name] = make_features(events[name], catalog, item_stats, user_statistics(history))
    return events, features, item_stats


def make_model(columns, c):
    numeric = [field for field in columns if field != GENRE]
    processors = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), numeric),
        ("genre", OneHotEncoder(handle_unknown="ignore"), [GENRE]),
    ])
    return make_pipeline(processors, LogisticRegression(C=c, max_iter=1000))


def select_model(train, train_y, validation, validation_y, columns):
    trials = []
    best = None
    for c in C_VALUES:
        pipeline = make_model(columns, c).fit(train[columns], train_y)
        scores = pipeline.predict_proba(validation[columns])[:, 1]
        loss = float(log_loss(validation_y, scores, labels=[0, 1]))
        trials.append({"c": c, "validation_log_loss": loss})
        if best is None or loss < best["loss"]:
            best = {"pipeline": pipeline, "c": c, "loss": loss}
    best["trials"] = trials
    return best


def measures(labels, probabilities):
    n = len(labels)
    return {
        "rows": n,
        "positive_rows": int(labels.sum()),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])) if n else None,
        "roc_auc": float(roc_auc_score(labels, probabilities)) if labels.nunique() == 2 else None,
    }


def evaluate(labels, probabilities, has_history):
    actual, predicted = calibration_curve(labels, probabilities, n_bins=10)
    return {
        "overall": measures(labels, probabilities),
        "with_history": measures(labels[has_history], probabilities[has_history]),
        "without_history": measures(labels[~has_history], probabilities[~has_history]),
        "calibration": [{"mean_probability": float(p), "observed_rate": float(y)}
                        for p, y in zip(predicted, actual)],
    }


def fit_models(events, features, item_stats):
    labels = {name: rows["completed"] for name, rows in events.items()}
    models = {
        name: select_model(features["train"], labels["train"], features["validation"], labels["validation"], columns)
        for name, columns in VARIANTS.items()
    }
    selected = min(models, key=lambda name: models[name]["loss"])
    item_rates = (item_stats["item_hits"] / item_stats["item_count"]).set_axis(item_stats["item_id"])
    metrics = {
        "selected_variant": selected,
        "variants": {name: {"selected_c": result["c"], "validation_trials": result["trials"]}
                     for name, result in models.items()},
    }
    for split in ("validation", "test"):
        history_mask = features[split]["has_history"].to_numpy(dtype=bool)
        baseline = events[split]["item_id"].map(item_rates).fillna(0.5).to_numpy()
        results = {"historical_rate": evaluate(labels[split], baseline, history_mask)}
        for name, result in models.items():
            probabilities = result["pipeline"].predict_proba(features[split][VARIANTS[name]])[:, 1]
            results[name] = evaluate(labels[split], probabilities, history_mask)
        metrics[split] = results
    return models[selected]["pipeline"], models[selected]["c"], VARIANTS[selected], metrics


def train(data_dir, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"Output already exists. Choose a new --output-dir: {output_dir}")
    catalog_path = data_dir / "movies.json"
    catalog = load_catalog(catalog_path)
    events, features, item_stats = build_datasets(data_dir, catalog)
    pipeline, c, columns, metrics = fit_models(events, features, item_stats)
    trained_at = datetime.now(timezone.utc)
    metadata = {
        "model_version": f"logistic-{trained_at:%Y%m%dT%H%M%S%fZ}",
        "catalog_sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
        "trained_through": events["train"]["last_watch_dt"].max().date().isoformat(),
        "trained_at": trained_at.isoformat(),
        "label": "watched_pct >= 80",
        "variant": metrics["selected_variant"],
        "c": c,
        "features": columns,
        "input_rows": {name: len(rows) for name, rows in events.items()},
        "versions": {
            "python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__, "joblib": joblib.__version__,
        },
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".logistic-") as temporary:
        result = Path(temporary) / "result"
        result.mkdir()
        joblib.dump({"pipeline": pipeline, "catalog": catalog, "item_stats": item_stats, "metadata": metadata},
                    result / "model.joblib")
        for name, value in [("metrics", metrics), ("metadata", metadata)]:
            (result / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result.rename(output_dir)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/logistic"))
    args = parser.parse_args()
    result = train(args.data_dir, args.output_dir)
    print(json.dumps({"selected_variant": result["selected_variant"],
                      "test_overall": {key: value["overall"] for key, value in result["test"].items()}}, indent=2))
