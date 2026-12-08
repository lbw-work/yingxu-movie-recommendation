"""Export real, fixed-profile predictions for the standalone course demo."""
import argparse
from datetime import date
import json
import math
from pathlib import Path
import re

from .predict import load_model, rank_movies


def read_dataset(html):
    match = re.search(r'<script\b[^>]*\bid="dataset"[^>]*>(.*?)</script>', html, re.S)
    if match is None:
        raise ValueError("Demo HTML has no dataset JSON script.")
    return json.loads(match.group(1))


def embed_results(html, result):
    # Escape '<' so a future metadata string cannot terminate the JSON script.
    payload = json.dumps(result, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    script = f'<script type="application/json" id="model-results">{payload}</script>'
    pattern = r'<script\b[^>]*\bid="model-results"[^>]*>.*?</script>'
    if re.search(pattern, html, re.S):
        return re.sub(pattern, lambda _: script, html, count=1, flags=re.S)
    position = html.find("<script")
    if position < 0:
        raise ValueError("Demo HTML has no script insertion point.")
    return html[:position] + script + "\n" + html[position:]


def export_predictions(bundle, dataset, as_of, metrics, baseline_metrics=None, *, profile_histories=None):
    cutoff = date.fromisoformat(as_of)
    candidates = [movie["id"] for movie in dataset["movies"]]
    if len(candidates) != len(set(candidates)):
        raise ValueError("Demo candidate IDs must be unique.")
    if profile_histories is None:
        profile_histories = {"history": dataset["profileHistory"]}
    histories = {
        name: [
            {"item_id": row["id"], "last_watch_dt": row["day"], "watched_pct": row["pct"]}
            for row in rows if date.fromisoformat(row["day"]) < cutoff
        ]
        for name, rows in profile_histories.items()
    }
    history = histories.get("history", [])
    profiles = {
        name: rank_movies(bundle, candidates, history=record, as_of=as_of)
        for name, record in {"new": [], **histories}.items()
    }
    for profile in profiles.values():
        if {row["item_id"] for row in profile["items"]} != set(candidates):
            raise ValueError("Export did not score every demo candidate.")
        if any(not math.isfinite(row["completion_probability"]) or
               not 0 <= row["completion_probability"] <= 1 for row in profile["items"]):
            raise ValueError("Export contains an invalid probability.")
    selected = metrics["selected_variant"]
    baseline_metrics = metrics if baseline_metrics is None else baseline_metrics
    original = baseline_metrics["selected_variant"]
    evaluation = {
        "original": metrics["test"].get("uncalibrated", baseline_metrics["test"][original])["overall"],
        "selected": metrics["test"][selected]["overall"],
        "historical_rate": baseline_metrics["test"]["historical_rate"]["overall"],
    }
    if "constant_validation_rate" in metrics["test"]:
        evaluation["constant_validation_rate"] = metrics["test"]["constant_validation_rate"]["overall"]
    return {
        "source": "precomputed_logistic",
        "as_of": as_of,
        "metadata": bundle["metadata"],
        "training_rows": bundle["metadata"]["input_rows"]["train"],
        "catalog_size": len(bundle["catalog"]),
        "candidate_count": len(candidates),
        "history_count": len(history),
        "history_item_ids": [row["item_id"] for row in history],
        "profiles": profiles,
        "evaluation": evaluation,
        "scope": "固定画像的离线预计算。新用户首页使用热门与显式题材规则；有历史画像使用模型排序。",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=Path("artifacts/kion_all_films/movies.json"))
    parser.add_argument("--demo", type=Path, default=Path("frontend/demo.html"))
    parser.add_argument("--as-of", default="2021-08-07")
    parser.add_argument("--metrics", type=Path, help="Defaults to metrics.json beside the model artifact")
    parser.add_argument("--baseline-metrics", type=Path, help="Optional separate baseline metrics; defaults to --metrics")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON file")
    parser.add_argument("--html", type=Path, help="Optionally embed results into this existing demo HTML")
    args = parser.parse_args()
    bundle = load_model(args.artifact, catalog_path=args.catalog)
    metrics_path = args.metrics or args.artifact.with_name("metrics.json")
    result = export_predictions(
        bundle, read_dataset(args.demo.read_text(encoding="utf-8")), args.as_of,
        json.loads(metrics_path.read_text(encoding="utf-8")),
        json.loads(args.baseline_metrics.read_text(encoding="utf-8")) if args.baseline_metrics else None,
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.html:
        args.html.write_text(embed_results(args.html.read_text(encoding="utf-8"), result), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "model_version": result["metadata"]["model_version"],
                      "profiles": list(result["profiles"]), "candidates": result["candidate_count"]}))
