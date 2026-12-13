"""Offline policy evaluation with common random numbers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import GENRE_IDS, HORIZON, PCT_BINS
from .data import SessionStats
from .environment import SessionEnv, StepResult
from .q_learning import QTable, State

Policy = Callable[[SessionEnv, State, Sequence[int]], int]


@dataclass(frozen=True)
class Scenario:
    name: str
    profiles: Optional[Sequence[str]]  # None means cold start


def _pct_values() -> np.ndarray:
    return np.arange(PCT_BINS, dtype=np.float64) / 100.0


def expected_rewards(stats: SessionStats) -> Tuple[np.ndarray, np.ndarray]:
    pct = _pct_values()
    probs2 = np.diff(stats.cum2, prepend=0.0, axis=-1)
    probs3 = np.diff(stats.cum3, prepend=0.0, axis=-1)
    return probs2.dot(pct), probs3.dot(pct)


def make_q_policy(qtable: QTable) -> Policy:
    def policy(env: SessionEnv, state: State, available: Sequence[int]) -> int:
        return qtable.best_action(state, available)

    return policy


def make_popularity_policy(stats: SessionStats) -> Policy:
    totals = {
        genre_id: sum(
            int(stats.item_stats[item_id]["watch_count"]) for item_id in stats.items_by_genre[genre_id]
        )
        for genre_id in GENRE_IDS
    }

    def policy(env: SessionEnv, state: State, available: Sequence[int]) -> int:
        return max(available, key=lambda action: totals[GENRE_IDS[action]])

    return policy


def make_completion_policy(stats: SessionStats) -> Policy:
    """Choose the remaining candidate with highest training completion rate."""
    def policy(env: SessionEnv, state: State, available: Sequence[int]) -> int:
        def rate(action: int) -> float:
            item = env.item_for(GENRE_IDS[action])
            return stats.item_stats[item]["completion_rate"]

        return max(available, key=rate)

    return policy


def make_greedy_policy(stats: SessionStats) -> Policy:
    rewards2, rewards3 = expected_rewards(stats)

    def policy(env: SessionEnv, state: State, available: Sequence[int]) -> int:
        _, preferred, _, feedback = state

        def value(action: int) -> float:
            item_id = env.item_for(GENRE_IDS[action])
            if item_id is None:
                return -1.0
            item_index = stats.item_index[item_id]
            if feedback == 0:
                return float(rewards2[preferred, item_index])
            return float(rewards3[preferred, feedback - 1, item_index])

        return max(available, key=value)

    return policy


def make_random_policy(seed: int) -> Policy:
    rng = np.random.default_rng(int(seed))

    def policy(env: SessionEnv, state: State, available: Sequence[int]) -> int:
        return int(rng.choice(tuple(available)))

    return policy


def rollout(
    env: SessionEnv,
    policy: Policy,
    preferred_genre_id: Optional[str],
    steps: int = HORIZON,
) -> List[StepResult]:
    state = env.reset(preferred_genre_id=preferred_genre_id)
    results: List[StepResult] = []
    for _ in range(int(steps)):
        available = env.available_actions()
        action = policy(env, state, available)
        result = env.step(GENRE_IDS[action])
        results.append(result)
        state = env.state_tuple()
    return results


def _mean_ci(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    n = int(array.size)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "se": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 0 else 0.0
    return {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "se": round(se, 6),
        "ci95_low": round(mean - 1.96 * se, 6),
        "ci95_high": round(mean + 1.96 * se, 6),
    }


def _policy_metrics(
    totals: Sequence[float],
    step_rewards: Sequence[Sequence[float]],
    completions: int,
    n_episodes: int,
    horizon: int,
) -> Dict[str, object]:
    summary = _mean_ci(totals)
    summary.update(
        {
            "n_episodes": int(n_episodes),
            "mean_watched_pct": round(float(np.mean(totals)) / horizon * 100.0, 4),
            "completion_rate": round(completions / float(n_episodes * horizon), 6),
            "per_step_mean_reward": [
                round(float(np.mean(step)), 6) for step in step_rewards
            ],
        }
    )
    return summary


def evaluate(
    stats: SessionStats,
    qtable: Optional[QTable],
    scenarios: Sequence[Scenario],
    n_episodes: int = 5000,
    seed: int = 1000,
    horizon: int = HORIZON,
    alternatives: Optional[Dict[str, QTable]] = None,
) -> Dict[str, object]:
    """Evaluate Q, popularity, greedy and random policies on the simulator.

    Every policy sees the same initial profile and the same environment seed
    for a given episode. The random baseline uses its own RNG so that it does
    not shift the environment's feedback draws.
    """

    policies: Dict[str, Policy] = {
        "completion": make_completion_policy(stats),
        "popularity": make_popularity_policy(stats),
        "greedy": make_greedy_policy(stats),
        "random": make_random_policy(seed + 991),
    }
    if alternatives is not None:
        policies = {name: make_q_policy(table) for name, table in alternatives.items()}
    if qtable is not None:
        policies = {"q_policy": make_q_policy(qtable), **policies}

    output: Dict[str, object] = {
        "n_episodes": int(n_episodes),
        "seed": int(seed),
        "horizon": int(horizon),
        "scenarios": {},
    }
    for scenario in scenarios:
        policy_totals: Dict[str, List[float]] = {name: [] for name in policies}
        policy_steps: Dict[str, List[List[float]]] = {
            name: [[] for _ in range(horizon)] for name in policies
        }
        policy_completions: Dict[str, int] = {name: 0 for name in policies}

        # Draw from the full history pool, independently of simulator draws.
        profiles = scenario.profiles
        if profiles is not None:
            order = np.random.default_rng(seed + 12345).permutation(len(profiles))
            profiles = [profiles[i] for i in order]
        for episode in range(int(n_episodes)):
            preferred = (
                None
                if profiles is None
                else profiles[episode % len(profiles)]
            )
            for name, policy in policies.items():
                env = SessionEnv(stats, seed=int(seed) + episode, profile_prob=None)
                results = rollout(env, policy, preferred, steps=horizon)
                total = float(sum(result.reward for result in results))
                policy_totals[name].append(total)
                for step_index, result in enumerate(results):
                    policy_steps[name][step_index].append(float(result.reward))
                policy_completions[name] += sum(1 for result in results if result.watched_pct >= 80)

        scenario_metrics: Dict[str, object] = {
            "profile": "cold" if scenario.profiles is None else "history",
            "policies": {},
        }
        for name in policies:
            scenario_metrics["policies"][name] = _policy_metrics(
                policy_totals[name],
                policy_steps[name],
                policy_completions[name],
                int(n_episodes),
                int(horizon),
            )

        if "q_policy" in policies:
            paired = {}
            for other in policies:
                if other == "q_policy":
                    continue
                differences = np.asarray(policy_totals["q_policy"]) - np.asarray(
                    policy_totals[other]
                )
                summary = _mean_ci(differences)
                summary["compared_with"] = other
                summary["mean_return_other"] = round(
                    float(np.mean(policy_totals[other])), 6
                )
                summary["relative_change"] = round(
                    float(np.mean(differences)) / float(np.mean(policy_totals[other])), 6
                )
                paired[f"q_minus_{other}"] = summary
            scenario_metrics["paired_delta"] = paired

        output["scenarios"][scenario.name] = scenario_metrics
    return output


def metrics_table(metrics: Dict[str, object]) -> List[Dict[str, object]]:
    """Flatten evaluation output into rows suitable for printing or CSV."""

    rows: List[Dict[str, object]] = []
    for scenario_name, scenario in metrics["scenarios"].items():
        for policy_name, values in scenario["policies"].items():
            rows.append(
                {
                    "scenario": scenario_name,
                    "policy": policy_name,
                    "mean_total_reward": values["mean"],
                    "std": values["std"],
                    "ci95_low": values["ci95_low"],
                    "ci95_high": values["ci95_high"],
                    "mean_watched_pct": values["mean_watched_pct"],
                    "completion_rate": values["completion_rate"],
                }
            )
    return rows
