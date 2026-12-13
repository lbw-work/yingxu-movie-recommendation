"""Export precomputed Q-learning traces for the static demo.

The FastAPI backend calls :func:`reinforcement.service.simulate_experiment`
for arbitrary seeds. The offline demo has no backend, so it uses a small,
precomputed set of seeds and profiles instead of reimplementing the simulator
in JavaScript.

Run from the repository root::

    python -m reinforcement.export_demo --seeds 42-61
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .catalog import load_catalog
from .config import DEFAULT_ARTIFACT_DIR, GENRE_LABELS
from .service import load_artifacts, simulate_experiment


def _parse_seeds(text: str) -> List[int]:
    if "-" in text and "," not in text:
        start, end = text.split("-", 1)
        return list(range(int(start), int(end) + 1))
    return [int(value) for value in text.split(",") if value.strip()]


def build_payload(artifact_dir: Path, seeds: Sequence[int]) -> Dict[str, object]:
    artifacts = load_artifacts(artifact_dir)
    catalog = load_catalog()
    movies = {
        str(item_id): {
            "title": catalog.by_id[item_id].title_zh,
            "genre_id": catalog.by_id[item_id].primary_genre_id,
            "genre_label": catalog.by_id[item_id].primary_genre_label,
        }
        for item_id in catalog.item_ids
    }
    profiles: Dict[str, Dict[str, object]] = {}
    profile_labels = {"new": "新用户"}
    profile_keys = [("new", None)] + [(genre_id, genre_id) for genre_id in GENRE_LABELS]
    for key, preferred in profile_keys:
        if preferred is not None:
            profile_labels[key] = f"{GENRE_LABELS[preferred]}偏好"
        profiles[key] = {}
        for seed in seeds:
            payload = simulate_experiment(
                seed=seed,
                steps=5,
                profile="new" if preferred is None else "history",
                preferred_genre_ids=None if preferred is None else [preferred],
                artifact_dir=artifact_dir,
            )
            profiles[key][str(seed)] = {
                "preferred_genre_ids": payload["preferred_genre_ids"],
                "traces": payload["traces"],
            }
    return {
        "model_version": artifacts.qtable.version if artifacts.qtable else None,
        "environment_version": str(artifacts.metadata["environment_version"]),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seeds": [int(seed) for seed in seeds],
        "default_seed": int(seeds[0]),
        "genres": dict(GENRE_LABELS),
        "profile_labels": profile_labels,
        "movies": movies,
        "profiles": profiles,
        "note": (
            "Static demo traces are precomputed for a fixed seed set. "
            "POST /api/v1/experiments/q-learning uses simulated_experiment for arbitrary seeds."
        ),
    }


def export(artifact_dir: Path, output_dir: Path, seeds: Sequence[int]) -> Dict[str, Path]:
    payload = build_payload(artifact_dir, seeds)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "demo_traces.json"
    js_path = output_dir / "demo_traces.js"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    js_path.write_text(
        "window.yingxuQDemo = "
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )
    if (output_dir / "metrics.json").exists():
        from .train import refresh_manifest
        refresh_manifest(output_dir)
    return {"json": json_path, "js": js_path}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--seeds", type=str, default="42-61")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    seeds = _parse_seeds(args.seeds)
    if not seeds:
        raise SystemExit("no seeds")
    paths = export(Path(args.artifact_dir), Path(args.output_dir), seeds)
    print(f"wrote {paths['json']}")
    print(f"wrote {paths['js']} ({paths['js'].stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
