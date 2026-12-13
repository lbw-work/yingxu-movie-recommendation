"""Service adapter used by the FastAPI backend.

The backend should call :func:`simulate_experiment` for
``POST /api/v1/experiments/q-learning``. The returned object already matches the
``SimulationResult`` schema in ``backend/openapi.yaml``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from .catalog import load_catalog
from .config import (
    DEFAULT_ARTIFACT_DIR,
    GENRE_IDS,
    HORIZON,
)
from .data import SessionStats, load_environment
from .environment import SessionEnv
from .evaluation import (
    make_greedy_policy,
    make_popularity_policy,
    make_q_policy,
    rollout,
)
from .q_learning import QTable


@dataclass(frozen=True)
class Artifacts:
    stats: SessionStats
    qtable: Optional[QTable]
    metadata: Dict[str, object]


@lru_cache(maxsize=4)
def _load_artifacts_cached(artifact_dir: str) -> Artifacts:
    path = Path(artifact_dir)
    catalog = load_catalog()
    stats = load_environment(path, catalog)
    metadata = json.loads((path / "environment.json").read_text(encoding="utf-8"))
    qtable_path = path / "q_table.json"
    qtable = QTable.load(qtable_path) if qtable_path.exists() else None
    return Artifacts(stats=stats, qtable=qtable, metadata=metadata)


def load_artifacts(artifact_dir: Optional[Union[Path, str]] = None) -> Artifacts:
    path = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT_DIR
    return _load_artifacts_cached(str(path.resolve()))


def clear_cache() -> None:
    _load_artifacts_cached.cache_clear()


def _normalise_preferred(
    preferred_genre_ids: Optional[Union[str, Sequence[str]]]
) -> List[str]:
    if preferred_genre_ids is None:
        return []
    if isinstance(preferred_genre_ids, str):
        values = [preferred_genre_ids]
    else:
        values = list(preferred_genre_ids)
    cleaned: List[str] = []
    for value in values:
        genre_id = str(value)
        if genre_id not in GENRE_IDS:
            raise ValueError(f"unknown genre_id: {genre_id!r}")
        if genre_id not in cleaned:
            cleaned.append(genre_id)
    return cleaned


def _resolve_preferred(
    profile: str,
    preferred_genre_ids: Optional[Union[str, Sequence[str]]],
    metadata: Dict[str, object],
) -> Tuple[Optional[str], List[str]]:
    if profile not in {"new", "history"}:
        raise ValueError("profile must be 'new' or 'history'")
    ids = _normalise_preferred(preferred_genre_ids)
    if not ids and profile == "history":
        fallback = metadata.get("default_history_preferred_genre_id")
        if isinstance(fallback, str) and fallback in GENRE_IDS:
            ids = [fallback]
    preferred = ids[0] if ids else None
    return preferred, ids


def _trace(strategy: str, results: Sequence[object]) -> Dict[str, object]:
    rounds = []
    total = 0.0
    for result in results:
        total += float(result.reward)
        rounds.append(
            {
                "step": int(result.step),
                "state": dict(result.state_before),
                "genre_id": result.genre_id,
                "item_id": int(result.item_id),
                "watched_pct": round(float(result.watched_pct), 2),
                "reward": round(float(result.reward), 4),
            }
        )
    return {
        "strategy": strategy,
        "total_reward": round(total, 4),
        "rounds": rounds,
    }


def simulate_experiment(
    seed: int,
    steps: int,
    profile: str = "new",
    preferred_genre_ids: Optional[Union[str, Sequence[str]]] = None,
    artifact_dir: Optional[Union[Path, str]] = None,
) -> Dict[str, object]:
    """Run the three policy traces used by the experiment page.

    Parameters
    ----------
    seed:
        Unsigned 32-bit integer. The same seed and profile produce the same
        trace; a one-step request is a prefix of a five-step request.
    steps:
        Number of recommendations, 1-5.
    profile:
        ``new`` for a cold-start session, ``history`` for the fixed demo
        history profile when the backend does not pass explicit preferences.
    preferred_genre_ids:
        Explicit preferences read from the current visitor profile. The first
        valid id becomes the Q-table's ``preferred_genre_id``.
    """

    seed = int(seed)
    steps = int(steps)
    if not 0 <= seed <= 4294967295:
        raise ValueError("seed must be in [0, 4294967295]")
    if not 1 <= steps <= HORIZON:
        raise ValueError(f"steps must be in [1, {HORIZON}]")

    artifacts = load_artifacts(artifact_dir)
    preferred, preferred_ids = _resolve_preferred(
        profile, preferred_genre_ids, artifacts.metadata
    )
    stats = artifacts.stats
    qtable = artifacts.qtable

    if qtable is not None:
        q_policy = make_q_policy(qtable)
        q_strategy = "q_policy"
        source = "q_table"
        model_version = qtable.version
    else:
        q_policy = make_greedy_policy(stats)
        q_strategy = "rule_preview"
        source = "rule_preview"
        model_version = None

    traces = []
    for strategy, policy in (
        (q_strategy, q_policy),
        ("popularity", make_popularity_policy(stats)),
        ("greedy", make_greedy_policy(stats)),
    ):
        env = SessionEnv(stats, seed=seed, profile_prob=None)
        results = rollout(env, policy, preferred, steps=steps)
        traces.append(_trace(strategy, results))

    return {
        "seed": seed,
        "steps": steps,
        "source": source,
        "model_version": model_version,
        "environment_version": str(artifacts.metadata["environment_version"]),
        "preferred_genre_ids": preferred_ids,
        "traces": traces,
    }
