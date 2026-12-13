"""Ablation: does modelling the previous feedback help the session simulator?

Run after (or instead of) the main training::

    python -m reinforcement.ablation --episodes 50000 --eval-episodes 2000

The script trains two Q tables: one on the full session environment and one on
an environment in which ``previous_feedback`` does not affect feedback
sampling (``cum3`` is collapsed to ``cum2``). It then evaluates both on their
own environment with the same cold-start and validation-history scenarios.
"""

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
    HORIZON,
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
    print(f"training full environment ({episodes:,} episodes) ...", flush=True)
    full = train_q_learning(stats, config)
    print(f"training no-feedback environment ({episodes:,} episodes) ...", flush=True)
    no_feedback = train_q_learning(stats_no_feedback, config)

    full_metrics = evaluate(
        stats, full.qtable, scenarios, n_episodes=eval_episodes, seed=eval_seed, horizon=HORIZON
    )
    no_feedback_metrics = evaluate(
        stats_no_feedback,
        no_feedback.qtable,
        scenarios,
        n_episodes=eval_episodes,
        seed=eval_seed,
        horizon=HORIZON,
    )

    def summary(metrics):
        return {
            scenario: {
                policy: {
                    "mean_total_reward": values["mean"],
                    "completion_rate": values["completion_rate"],
                }
                for policy, values in data["policies"].items()
            }
            for scenario, data in metrics["scenarios"].items()
        }

    payload = {
        "episodes": int(episodes),
        "eval_episodes": int(eval_episodes),
        "seed": int(seed),
        "with_previous_feedback": summary(full_metrics),
        "without_previous_feedback": summary(no_feedback_metrics),
        "training": {
            "with_previous_feedback": full.qtable.training,
            "without_previous_feedback": no_feedback.qtable.training,
        },
    }
    DEFAULT_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (DEFAULT_ARTIFACT_DIR / "ablation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\nwith previous feedback")
    for row in metrics_table(full_metrics):
        print(
            f"  {row['scenario']:<19} {row['policy']:<13} "
            f"{row['mean_total_reward']:.4f}  watched={row['mean_watched_pct']:.2f}%  "
            f"completion={row['completion_rate']:.4f}"
        )
    print("\nwithout previous feedback")
    for row in metrics_table(no_feedback_metrics):
        print(
            f"  {row['scenario']:<19} {row['policy']:<13} "
            f"{row['mean_total_reward']:.4f}  watched={row['mean_watched_pct']:.2f}%  "
            f"completion={row['completion_rate']:.4f}"
        )
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--episodes", type=int, default=50000)
    parser.add_argument("--eval-episodes", type=int, default=2000)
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
