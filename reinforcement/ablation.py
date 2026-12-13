"""Paired policy ablations in a fixed environment, plus simulator sensitivity."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, Optional, Sequence

from .catalog import load_catalog
from .config import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_EVAL_EPISODES,
    DEFAULT_EVAL_SEED,
    DEFAULT_TRAIN_SEED,
    REPO_ROOT,
)
from .data import (
    build_session_stats,
    history_profile_genres,
    load_history_split,
    load_train_split,
)
from .evaluation import Scenario, evaluate, metrics_table
from .q_learning import QLearningConfig, train_q_learning


def _without_feedback(stats):
    collapsed = stats.cum2[:, None, :, :]
    return replace(stats, cum3=collapsed.repeat(3, axis=1).copy())


def run(
    repo_root: Path = REPO_ROOT,
    episodes: int = 50000,
    eval_episodes: int = DEFAULT_EVAL_EPISODES,
    eval_seed: int = DEFAULT_EVAL_SEED,
    seed: int = DEFAULT_TRAIN_SEED,
) -> Dict[str, object]:
    catalog = load_catalog(repo_root)
    stats = build_session_stats(load_train_split(repo_root), catalog, repo_root=repo_root)
    stats_no_feedback = _without_feedback(stats)
    profiles = history_profile_genres(load_history_split("validation", repo_root), catalog)
    scenarios = [Scenario("cold_start", None), Scenario("history_validation", profiles)]

    config = QLearningConfig(episodes=episodes, seed=seed)
    def fit(settings, environment=stats):
        print(f"training {settings.seed=} {settings.gamma=} {settings.observe_feedback=}", flush=True)
        return train_q_learning(environment, settings).qtable

    full = fit(config)
    variants = {"masked_feedback": replace(config, observe_feedback=False)}
    for gamma in (0.0, 0.5, 1.0):
        variants[f"gamma_{gamma}"] = replace(config, gamma=gamma)
    tables = {name: fit(settings) for name, settings in variants.items()}
    fixed = evaluate(stats, full, scenarios, eval_episodes, eval_seed, alternatives=tables)
    # Vary the simulator separately. These returns are not a policy effect.
    collapsed = fit(config, stats_no_feedback)
    sensitivity = evaluate(stats_no_feedback, collapsed, scenarios, eval_episodes, eval_seed)
    payload = {
        "config": config.to_dict(),
        "variants": {name: settings.to_dict() for name, settings in variants.items()},
        "fixed_environment": fixed,
        "environment_without_feedback": sensitivity,
        "train_sha256": stats.train_sha256,
    }
    DEFAULT_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (DEFAULT_ARTIFACT_DIR / "ablation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if (DEFAULT_ARTIFACT_DIR / "metrics.json").exists():
        from .train import refresh_manifest
        refresh_manifest(DEFAULT_ARTIFACT_DIR)
    for row in metrics_table(fixed):
        print(row["scenario"], row["policy"], row["mean_total_reward"])
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--episodes", type=int, default=50000)
    parser.add_argument("--eval-episodes", type=int, default=DEFAULT_EVAL_EPISODES)
    parser.add_argument("--eval-seed", type=int, default=DEFAULT_EVAL_SEED)
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run(
        repo_root=Path(args.repo_root),
        episodes=int(args.episodes),
        eval_episodes=int(args.eval_episodes),
        eval_seed=int(args.eval_seed),
        seed=int(args.seed),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
