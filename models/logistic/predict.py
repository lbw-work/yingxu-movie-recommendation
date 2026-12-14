"""Load a local model artifact and rank film candidates for one viewer."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import WATCH_COLUMNS, make_features, user_statistics, watch_events


def _patch_unpickled_estimators(obj):
    """Ensure sklearn 1.7.2 pickled SimpleImputer works on newer sklearn 1.8+/1.10+."""
    visited = set()

    def walk(node):
        oid = id(node)
        if oid in visited:
            return
        visited.add(oid)
        if hasattr(node, "_fit_dtype") and not hasattr(node, "_fill_dtype"):
            node._fill_dtype = node._fit_dtype
        if hasattr(node, "steps") and isinstance(node.steps, (list, tuple)):
            for _, step in node.steps:
                walk(step)
        if hasattr(node, "transformers_") and isinstance(node.transformers_, (list, tuple)):
            for _, trans, _ in node.transformers_:
                walk(trans)
        if hasattr(node, "transformers") and isinstance(node.transformers, (list, tuple)):
            for _, trans, _ in node.transformers:
                walk(trans)

    walk(obj)


def load_model(path, *, catalog_path=None):
    """The path must point to a trusted artifact produced by the training command."""
    bundle = joblib.load(path)
    if isinstance(bundle, dict):
        if "pipeline" in bundle:
            _patch_unpickled_estimators(bundle["pipeline"])
        if "calibrator" in bundle:
            _patch_unpickled_estimators(bundle["calibrator"])
    if catalog_path is not None:
        raw = Path(catalog_path).read_bytes()
        expected = bundle["metadata"]["catalog_sha256"]
        acceptable = {
            hashlib.sha256(raw).hexdigest(),
            hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
        }
        if expected not in acceptable:
            raise ValueError("Model artifact and current movie catalog do not match.")
    return bundle


def predict_probabilities(bundle, features):
    """Apply the optional validation-fitted probability calibration at serving time."""
    probabilities = bundle["pipeline"].predict_proba(features[bundle["metadata"]["features"]])[:, 1]
    if "calibrator" in bundle:
        clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        probabilities = bundle["calibrator"].predict_proba(logits)[:, 1]
    return probabilities


def live_probabilities(bundle, history):
    """Score the full catalog from events already observed before this request, including today."""
    catalog = bundle["catalog"]
    viewed = watch_events(pd.DataFrame.from_records(history, columns=WATCH_COLUMNS).assign(user_id=0), catalog)
    rows = pd.DataFrame({"item_id": catalog.index, "user_id": 0, "last_watch_dt": pd.Timestamp.now()})
    features = make_features(rows, catalog, bundle["item_stats"], user_statistics(viewed))
    return dict(zip(catalog.index, predict_probabilities(bundle, features).tolist()))


def rank_movies(bundle, candidate_item_ids, history=(), *, as_of=None):
    """History records contain item_id, last_watch_dt (ISO date), and watched_pct (0–100)."""
    cutoff = pd.Timestamp(
        pd.Timestamp(as_of).date() if as_of is not None else datetime.now(timezone.utc).date()
    )
    metadata = bundle["metadata"]
    if cutoff <= pd.Timestamp(metadata["trained_through"]):
        raise ValueError("Prediction date must be after the frozen training window.")
    item_ids = list(dict.fromkeys(candidate_item_ids))
    if not item_ids:
        return {"model_version": metadata["model_version"], "items": []}

    rows = pd.DataFrame({"item_id": item_ids, "user_id": 0, "last_watch_dt": cutoff})
    raw_history = pd.DataFrame.from_records(history, columns=WATCH_COLUMNS).assign(user_id=0)
    catalog = bundle["catalog"]
    viewed = watch_events(raw_history, catalog)
    past = viewed.loc[viewed["last_watch_dt"].lt(cutoff)]
    stats = bundle["item_stats"]
    features = make_features(rows, catalog, stats, user_statistics(past))
    probabilities = predict_probabilities(bundle, features)
    by_item = stats.set_index("item_id")
    items = []
    for item_id, probability in zip(item_ids, probabilities):
        count = int(by_item.at[item_id, "item_count"]) if item_id in by_item.index else 0
        rate = float(by_item.at[item_id, "item_hits"] / count) if count else 0.5
        items.append({
            "item_id": int(item_id),
            "completion_probability": float(probability),
            "historical_completion_rate": rate,
            "watch_count": count,
        })
    items.sort(key=lambda row: (-row["completion_probability"], -row["watch_count"], row["item_id"]))
    return {"model_version": metadata["model_version"], "items": items}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=Path("data/movies.json"))
    parser.add_argument("--history", type=Path, help="Optional JSON array of historical viewing records")
    parser.add_argument("--as-of", help="Prediction date (YYYY-MM-DD), defaults to today UTC")
    args = parser.parse_args()
    loaded = load_model(args.artifact, catalog_path=args.catalog)
    history_rows = json.loads(args.history.read_text()) if args.history else ()
    print(json.dumps(rank_movies(loaded, loaded["catalog"].index, history_rows, as_of=args.as_of),
                     ensure_ascii=False, indent=2))
