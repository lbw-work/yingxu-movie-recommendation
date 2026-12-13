"""Train and evaluate the tabular Q-learning recommender.

Run from the repository root::

    python -m reinforcement.train

The command writes the genre catalog, environment statistics, Q table,
metrics, reward curve and example API responses to ``reinforcement/artifacts``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .catalog import genre_catalog_payload, load_catalog
from .config import (
    DEFAULT_ALPHA,
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_COLD_START_PROB,
    DEFAULT_EPSILON_END,
    DEFAULT_EPSILON_START,
    DEFAULT_EVAL_EPISODES,
    DEFAULT_EVAL_SEED,
    DEFAULT_GAMMA,
    DEFAULT_TRAIN_SEED,
    ENVIRONMENT_VERSION,
    GENRE_IDS,
    HORIZON,
    MODEL_VERSION,
    REPO_ROOT,
)
from .data import (
    build_session_stats,
    history_profile_genres,
    load_history_split,
    load_train_split,
    save_environment,
)
from .evaluation import Scenario, evaluate, metrics_table
from .q_learning import QLearningConfig, QTable, train_q_learning


def _git_commit() -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except OSError:
        pass
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _downsample(values: Sequence[float], points: int = 500) -> List[Dict[str, float]]:
    if not values:
        return []
    stride = max(1, len(values) // points)
    rows = []
    for index in range(0, len(values), stride):
        window = values[max(0, index - 499) : index + 1]
        rows.append(
            {
                "episode": int(index + 1),
                "mean_return_500": round(float(np.mean(window)), 6),
            }
        )
    return rows


def _write_reward_curve(
    episode_returns: Sequence[float], epsilons: Sequence[float], path: Path
) -> None:
    rows = _downsample(episode_returns)
    stride = max(1, len(epsilons) // max(1, len(rows)))
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("episode,mean_return_500,epsilon\n")
        for row, epsilon_index in zip(rows, range(0, len(epsilons), stride)):
            handle.write(
                f"{row['episode']},{row['mean_return_500']:.6f},{epsilons[epsilon_index]:.6f}\n"
            )


def _plot_training(
    episode_returns: Sequence[float], epsilons: Sequence[float], path: Path
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    window = max(1, len(episode_returns) // 200)
    kernel = np.ones(window, dtype=np.float64) / window
    smooth = np.convolve(np.asarray(episode_returns, dtype=np.float64), kernel, mode="valid")
    figure, axis = plt.subplots(figsize=(9.0, 4.2))
    axis.plot(np.arange(len(smooth)), smooth, color="#d9863d", linewidth=1.4)
    axis.set_xlabel("Episode")
    axis.set_ylabel("Mean return (5-step)")
    axis.set_title("Q-learning training reward")
    axis.grid(alpha=0.25)
    epsilon_axis = axis.twinx()
    epsilon_axis.plot(
        np.linspace(0, len(smooth), len(epsilons)),
        epsilons,
        color="#4a6fa5",
        linewidth=1.0,
        alpha=0.7,
    )
    epsilon_axis.set_ylabel("Epsilon")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return True


def _plot_evaluation(metrics: Dict[str, object], path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    scenario_names = list(metrics["scenarios"].keys())
    policy_order = ["q_policy", "completion", "greedy", "popularity", "random"]
    labels = {"completion": "Completion", "random": "Random", "q_policy": "Q-learning", "greedy": "Greedy", "popularity": "Popularity"}
    colors = {"completion": "#527ead", "random": "#bca4bf", "q_policy": "#d9863d", "greedy": "#6b8e6b", "popularity": "#8a8f98"}
    figure, axis = plt.subplots(figsize=(9.0, 4.2))
    width = 0.8 / len(policy_order)
    x = np.arange(len(scenario_names))
    for index, policy in enumerate(policy_order):
        means, errors = [], []
        for scenario in scenario_names:
            values = metrics["scenarios"][scenario]["policies"].get(policy)
            if values is None:
                means.append(0.0)
                errors.append(0.0)
            else:
                means.append(float(values["mean"]))
                errors.append(
                    (float(values["ci95_high"]) - float(values["ci95_low"])) / 2.0
                )
        axis.bar(
            x + (index - (len(policy_order) - 1) / 2) * width,
            means,
            width,
            yerr=errors,
            capsize=3,
            label=labels[policy],
            color=colors[policy],
        )
        for position, mean in zip(
            x + (index - (len(policy_order) - 1) / 2) * width, means
        ):
            axis.text(position, mean + 0.03, f"{mean:.2f}", ha="center", fontsize=8)
    axis.set_xticks(x)
    axis.set_xticklabels(scenario_names)
    axis.set_ylabel("Mean cumulative reward (max 5)")
    axis.set_title("Policy comparison in the KION simulator")
    axis.set_ylim(0, 5)
    axis.legend(ncol=5, loc="upper center", fontsize=9)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return True


def _print_table(rows: Sequence[Dict[str, object]]) -> None:
    print("\nscenario            policy        mean    std    95% CI              watched%  completion")
    for row in rows:
        print(
            f"{row['scenario']:<19} {row['policy']:<13} "
            f"{row['mean_total_reward']:<7.4f} {row['std']:<6.4f} "
            f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]  "
            f"{row['mean_watched_pct']:<9.2f} {row['completion_rate']:.4f}"
        )


def run(
    repo_root: Path,
    artifact_dir: Path,
    config: QLearningConfig,
    train_seeds: Sequence[int],
    eval_episodes: int,
    eval_seed: int,
    progress_every: int = 0,
    make_plots: bool = True,
) -> Dict[str, object]:
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog(repo_root)
    train = load_train_split(repo_root)
    started = time.time()

    print(f"building session statistics from {len(train):,} training rows ...", flush=True)
    stats = build_session_stats(train, catalog, repo_root=repo_root)
    save_environment(stats, artifact_dir)
    catalog_payload = genre_catalog_payload(catalog, stats.item_stats)
    (artifact_dir / "genre_catalog.json").write_text(
        json.dumps(catalog_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    validation_profiles = history_profile_genres(load_history_split("validation", repo_root), catalog)
    test_profiles = history_profile_genres(load_history_split("test", repo_root), catalog)
    scenarios = [
        Scenario("cold_start", None),
        Scenario("history_validation", validation_profiles),
        Scenario("history_test", test_profiles),
    ]

    results_by_seed: List[Dict[str, object]] = []
    main_qtable: Optional[QTable] = None
    main_training = None
    for index, seed in enumerate(train_seeds):
        seed_config = QLearningConfig(
            episodes=config.episodes,
            alpha=config.alpha,
            gamma=config.gamma,
            epsilon_start=config.epsilon_start,
            epsilon_end=config.epsilon_end,
            cold_start_prob=config.cold_start_prob,
            seed=int(seed),
            horizon=config.horizon,
        )
        print(f"\ntraining Q-learning (seed={seed}, episodes={seed_config.episodes:,}) ...", flush=True)
        training = train_q_learning(stats, seed_config, progress_every=progress_every)
        qtable = training.qtable
        print(
            f"  mean return last 1000 = {qtable.training['mean_return_last_1000']:.4f}, "
            f"states = {qtable.training['state_count']}, "
            f"{training.elapsed_seconds:.1f}s",
            flush=True,
        )
        if index == 0:
            main_qtable = qtable
            main_training = training
            qtable.save(artifact_dir / "q_table.json")
        sweep_scenarios = scenarios
        sweep = evaluate(
            stats,
            qtable,
            sweep_scenarios,
            n_episodes=eval_episodes,
            seed=eval_seed,
            horizon=config.horizon,
        )
        results_by_seed.append({"seed": int(seed), "metrics": sweep})

    if main_qtable is None or main_training is None:
        raise RuntimeError("no Q table was trained")

    main_metrics = results_by_seed[0]["metrics"]
    rows = metrics_table(main_metrics)
    _print_table(rows)

    training_payload = {
        "model_version": MODEL_VERSION,
        "environment_version": ENVIRONMENT_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "catalog_sha256": stats.catalog.sha256,
        "train_sha256": stats.train_sha256,
        "train_rows": stats.rows,
        "train_users": stats.users,
        "train_date_range": list(stats.date_range),
        "genre_ids": list(GENRE_IDS),
        "horizon": int(config.horizon),
        "main_seed": int(main_qtable.config["seed"]),
        "train_seeds": [int(seed) for seed in train_seeds],
        "config": main_qtable.config,
        "training": main_qtable.training,
        "evaluation": {
            "n_episodes": int(eval_episodes),
            "seed": int(eval_seed),
            "profiles": {
                "cold_start": "no history",
                "history_validation": f"{len(validation_profiles)} validation-history profiles",
                "history_test": f"{len(test_profiles)} test-history profiles",
            },
        },
        "metrics": main_metrics,
        "seed_sweep": results_by_seed,
        "rows": rows,
        "elapsed_seconds": round(float(time.time() - started), 3),
    }
    (artifact_dir / "metrics.json").write_text(
        json.dumps(training_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_reward_curve(
        main_training.episode_returns,
        main_training.epsilons,
        artifact_dir / "reward_curve.csv",
    )

    if make_plots:
        plotted_training = _plot_training(
            main_training.episode_returns, main_training.epsilons, artifact_dir / "training_curve.png"
        )
        plotted_eval = _plot_evaluation(main_metrics, artifact_dir / "evaluation.png")
        print(f"plots written: training_curve={plotted_training}, evaluation={plotted_eval}")

    # Example API payloads are generated from the same service the backend calls.
    from .service import simulate_experiment

    for profile, filename in (("new", "example_trace_new.json"), ("history", "example_trace_history.json")):
        payload = simulate_experiment(
            seed=42, steps=config.horizon, profile=profile, artifact_dir=artifact_dir
        )
        (artifact_dir / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    refresh_manifest(artifact_dir)
    print(f"\nartifacts written to {artifact_dir}")
    return training_payload


def refresh_manifest(artifact_dir: Path) -> None:
    training_payload = json.loads((artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    manifest = {
        "model_version": MODEL_VERSION,
        "environment_version": ENVIRONMENT_VERSION,
        "generated_at": training_payload["generated_at"],
        "git_commit": training_payload["git_commit"],
        "files": {},
    }
    for path in sorted(artifact_dir.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            manifest["files"][path.name] = {
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
    (artifact_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--episodes", type=int, default=50000)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--epsilon-start", type=float, default=DEFAULT_EPSILON_START)
    parser.add_argument("--epsilon-end", type=float, default=DEFAULT_EPSILON_END)
    parser.add_argument("--cold-start-prob", type=float, default=DEFAULT_COLD_START_PROB)
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED)
    parser.add_argument(
        "--train-seeds",
        type=str,
        default=None,
        help="comma-separated training seeds; the first is the published Q table",
    )
    parser.add_argument("--eval-episodes", type=int, default=DEFAULT_EVAL_EPISODES)
    parser.add_argument("--eval-seed", type=int, default=DEFAULT_EVAL_SEED)
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="small smoke run")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    train_seeds = (
        [int(value) for value in args.train_seeds.split(",") if value.strip()]
        if args.train_seeds
        else [int(args.seed)]
    )
    config = QLearningConfig(
        episodes=int(args.episodes),
        alpha=float(args.alpha),
        gamma=float(args.gamma),
        epsilon_start=float(args.epsilon_start),
        epsilon_end=float(args.epsilon_end),
        cold_start_prob=float(args.cold_start_prob),
        seed=train_seeds[0],
        horizon=HORIZON,
    )
    eval_episodes = int(args.eval_episodes)
    artifact_dir = Path(args.artifact_dir)
    if args.quick:
        config.episodes = min(config.episodes, 3000)
        eval_episodes = min(eval_episodes, 300)
        artifact_dir = Path(args.artifact_dir).parent / "artifacts_quick"
    run(
        repo_root=Path(args.repo_root),
        artifact_dir=artifact_dir,
        config=config,
        train_seeds=train_seeds,
        eval_episodes=eval_episodes,
        eval_seed=int(args.eval_seed),
        progress_every=int(args.progress_every),
        make_plots=not args.no_plot,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
