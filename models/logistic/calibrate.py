"""Fit sigmoid calibration on validation only; preserve the original model artifact."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss

from .features import make_features, user_statistics
from .predict import load_model, predict_probabilities
from .train import evaluate, read_events


def fit_calibrator(probabilities, labels):
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1.0).fit(logits, labels)
    if calibrator.coef_[0, 0] <= 0:
        raise ValueError("Calibration must preserve the original ranking; validation slope is not positive.")
    return calibrator


def score(labels, probabilities, has_history):
    result = evaluate(labels, probabilities, has_history)
    for key, mask in (("overall", np.ones(len(labels), dtype=bool)),
                      ("with_history", has_history), ("without_history", ~has_history)):
        actual, predicted = labels[mask], probabilities[mask]
        if len(actual):
            result[key].update({
                "accuracy": float(accuracy_score(actual, predicted >= 0.5)),
                "brier": float(brier_score_loss(actual, predicted)),
                "mean_probability": float(predicted.mean()),
                "majority_accuracy": float(max(actual.mean(), 1 - actual.mean())),
            })
    return result


def calibrate(artifact, data_dir, output_dir, display_catalog=None):
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    bundle = load_model(artifact, catalog_path=data_dir / "movies.json")
    if "calibrator" in bundle:
        raise ValueError("Use an uncalibrated source model.")
    events, features, raw = {}, {}, {}
    for split in ("validation", "test"):
        events[split] = read_events(data_dir / "splits" / f"{split}.parquet", bundle["catalog"])
        history = read_events(data_dir / "splits" / f"{split}_history.parquet", bundle["catalog"])
        if history["last_watch_dt"].max() >= events[split]["last_watch_dt"].min():
            raise ValueError(f"{split} history overlaps the scoring window.")
        features[split] = make_features(events[split], bundle["catalog"], bundle["item_stats"], user_statistics(history))
        raw[split] = predict_probabilities(bundle, features[split])
    if events["validation"]["last_watch_dt"].max() >= events["test"]["last_watch_dt"].min():
        raise ValueError("Validation and test dates overlap.")
    if set(events["validation"]["user_id"]) & set(events["test"]["user_id"]):
        raise ValueError("Validation and test users overlap.")
    calibrator = fit_calibrator(raw["validation"], events["validation"]["completed"])
    calibration = {
        "method": "sigmoid_logit", "fitted_on": "validation", "fit_rows": len(events["validation"]),
        "coefficient": float(calibrator.coef_[0, 0]), "intercept": float(calibrator.intercept_[0]),
        "source_model_version": bundle["metadata"]["model_version"],
        "note": "Validation is reused after model selection. Its calibrated scores are fitting diagnostics. Test labels are never used for calibration.",
    }
    bundle["calibrator"] = calibrator
    bundle["metadata"] = {**bundle["metadata"], "calibration": calibration,
                          "model_version": bundle["metadata"]["model_version"] + "-calibrated",
                          "calibrated_at": datetime.now(timezone.utc).isoformat()}
    variant = bundle["metadata"]["variant"]
    metrics = {"selected_variant": variant, "calibration": calibration,
               "label": bundle["metadata"]["label"], "classification_threshold": 0.5}
    display_ids = ({row["item_id"] for row in json.loads(display_catalog.read_text())}
                   if display_catalog is not None else None)
    if display_ids is not None:
        metrics["display_catalog"] = {"item_count": len(display_ids)}
    constant = float(events["validation"]["completed"].mean())
    item_stats = bundle["item_stats"]
    item_rates = (item_stats["item_hits"] / item_stats["item_count"]).set_axis(item_stats["item_id"])
    for split in ("validation", "test"):
        labels = events[split]["completed"]
        has_history = features[split]["has_history"].to_numpy(dtype=bool)
        predictions = {
            "uncalibrated": raw[split], variant: predict_probabilities(bundle, features[split]),
            "constant_validation_rate": np.full(len(labels), constant),
            "historical_rate": events[split]["item_id"].map(item_rates).fillna(0.5).to_numpy(),
        }
        metrics[split] = {name: score(labels, p, has_history) for name, p in predictions.items()}
        if display_ids is not None:
            mask = events[split]["item_id"].isin(display_ids).to_numpy()
            if not mask.any():
                raise ValueError(f"No display-catalog rows in {split}.")
            metrics["display_catalog"][split] = {
                name: score(labels[mask], p[mask], has_history[mask]) for name, p in predictions.items()
            }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".calibrated-") as temporary:
        result = Path(temporary) / "result"
        result.mkdir()
        joblib.dump(bundle, result / "model.joblib")
        for name, value in (("metadata", bundle["metadata"]), ("metrics", metrics)):
            (result / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        result.rename(output_dir)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--display-catalog", type=Path)
    args = parser.parse_args()
    result = calibrate(args.artifact, args.data_dir, args.output_dir, args.display_catalog)
    print(json.dumps({name: values["overall"] for name, values in result["test"].items()}, indent=2))
