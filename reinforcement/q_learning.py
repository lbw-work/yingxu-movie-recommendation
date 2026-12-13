"""Tabular Q-learning over the seven primary genres."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import (
    DEFAULT_ALPHA,
    DEFAULT_COLD_START_PROB,
    DEFAULT_EPSILON_END,
    DEFAULT_EPSILON_START,
    DEFAULT_GAMMA,
    DEFAULT_TRAIN_SEED,
    FEEDBACK_LEVELS,
    GENRE_IDS,
    HORIZON,
    MODEL_VERSION,
)
from .data import SessionStats
from .environment import SessionEnv

State = Tuple[int, int, int, int]


@dataclass
class QLearningConfig:
    episodes: int = 50000
    alpha: float = DEFAULT_ALPHA
    gamma: float = DEFAULT_GAMMA
    epsilon_start: float = DEFAULT_EPSILON_START
    epsilon_end: float = DEFAULT_EPSILON_END
    cold_start_prob: float = DEFAULT_COLD_START_PROB
    seed: int = DEFAULT_TRAIN_SEED
    horizon: int = HORIZON
    observe_feedback: bool = True

    def to_dict(self) -> Dict[str, object]:
        return {
            "episodes": int(self.episodes),
            "alpha": float(self.alpha),
            "gamma": float(self.gamma),
            "epsilon_start": float(self.epsilon_start),
            "epsilon_end": float(self.epsilon_end),
            "cold_start_prob": float(self.cold_start_prob),
            "seed": int(self.seed),
            "horizon": int(self.horizon),
            "observe_feedback": self.observe_feedback,
        }


@dataclass
class TrainingResult:
    qtable: "QTable"
    episode_returns: List[float]
    epsilons: List[float]
    elapsed_seconds: float


def epsilon_at(episode: int, episodes: int, start: float, end: float) -> float:
    if episodes <= 1:
        return float(end)
    if start <= 0 or end <= 0:
        return float(end)
    progress = episode / float(episodes - 1)
    return float(start * (end / start) ** progress)


def observation(state: State, observe_feedback: bool) -> State:
    """Mask only the policy input. The simulator keeps the actual feedback."""
    return state if observe_feedback else (*state[:3], 0)


def state_key(state: State) -> str:
    step, preferred, previous, feedback = state
    preferred_key = "-" if preferred == 0 else GENRE_IDS[preferred - 1]
    previous_key = "-" if previous == 0 else GENRE_IDS[previous - 1]
    return f"{step}|{preferred_key}|{previous_key}|{FEEDBACK_LEVELS[feedback]}"


def parse_state_key(key: str) -> State:
    step_text, preferred_text, previous_text, feedback_text = key.split("|")
    preferred = 0 if preferred_text == "-" else GENRE_IDS.index(preferred_text) + 1
    previous = 0 if previous_text == "-" else GENRE_IDS.index(previous_text) + 1
    return int(step_text), preferred, previous, FEEDBACK_LEVELS.index(feedback_text)


def q_shape(horizon: int = HORIZON) -> Tuple[int, int, int, int, int]:
    n_genres = len(GENRE_IDS)
    return horizon + 1, n_genres + 1, n_genres + 1, len(FEEDBACK_LEVELS), n_genres


@dataclass
class QTable:
    values: np.ndarray
    genre_ids: Tuple[str, ...]
    config: Dict[str, object]
    version: str = MODEL_VERSION
    trained_at: str = ""
    training: Dict[str, object] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.training is None:
            self.training = {}
        expected = q_shape(int(self.config.get("horizon", HORIZON)))
        if tuple(self.values.shape) != expected:
            raise ValueError(f"Q table shape {self.values.shape} does not match {expected}")
        if tuple(self.genre_ids) != tuple(GENRE_IDS):
            raise ValueError("Q table genre order does not match the catalog contract")

    def action_values(self, state: State) -> np.ndarray:
        return self.values[observation(state, self.config.get("observe_feedback", True))]

    def best_action(self, state: State, available_actions: Sequence[int]) -> int:
        available = tuple(int(action) for action in available_actions)
        if not available:
            raise ValueError("no available action")
        values = self.action_values(state)[list(available)]
        best_value = float(values.max())
        for action, value in zip(available, values):
            if float(value) == best_value:
                return action
        raise AssertionError("unreachable")

    def to_json_dict(self, decimals: int = 6) -> Dict[str, object]:
        q: Dict[str, List[float]] = {}
        for step in range(1, self.values.shape[0]):
            for preferred in range(self.values.shape[1]):
                for previous in range(self.values.shape[2]):
                    for feedback in range(self.values.shape[3]):
                        row = self.values[step, preferred, previous, feedback]
                        if not np.any(np.abs(row) > 1e-12):
                            continue
                        key = state_key((step, preferred, previous, feedback))
                        q[key] = [round(float(value), decimals) for value in row]
        return {
            "version": self.version,
            "algorithm": "tabular_q_learning",
            "trained_at": self.trained_at,
            "state_fields": [
                "step",
                "preferred_genre_id",
                "previous_genre_id",
                "previous_feedback",
            ],
            "genre_ids": list(self.genre_ids),
            "feedback_levels": list(FEEDBACK_LEVELS),
            "shape": list(self.values.shape),
            "config": self.config,
            "training": self.training,
            "state_count": len(q),
            "q": q,
        }

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_json_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "QTable":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Q table not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        shape = tuple(int(value) for value in payload["shape"])
        values = np.zeros(shape, dtype=np.float64)
        for key, row in payload["q"].items():
            state = parse_state_key(key)
            values[state] = np.asarray(row, dtype=np.float64)
        return cls(
            values=values,
            genre_ids=tuple(payload["genre_ids"]),
            config=dict(payload["config"]),
            version=str(payload.get("version", MODEL_VERSION)),
            trained_at=str(payload.get("trained_at", "")),
            training=dict(payload.get("training") or {}),
        )


def train_q_learning(
    stats: SessionStats,
    config: Optional[QLearningConfig] = None,
    progress_every: int = 0,
) -> TrainingResult:
    config = config or QLearningConfig()
    rng = np.random.default_rng(int(config.seed))
    env = SessionEnv(stats, seed=int(config.seed) + 1, profile_prob=None, horizon=config.horizon)
    q = np.zeros(q_shape(config.horizon), dtype=np.float64)
    n_genres = len(GENRE_IDS)
    returns: List[float] = []
    epsilons: List[float] = []
    started = time.time()

    for episode in range(int(config.episodes)):
        epsilon = epsilon_at(
            episode, int(config.episodes), float(config.epsilon_start), float(config.epsilon_end)
        )
        epsilons.append(epsilon)

        if rng.random() < float(config.cold_start_prob):
            state = env.reset()
        else:
            genre_index = int(rng.choice(n_genres, p=stats.profile_prob))
            state = env.reset(preferred_genre_id=GENRE_IDS[genre_index])

        state = observation(state, config.observe_feedback)
        episode_return = 0.0
        for _ in range(int(config.horizon)):
            available = env.available_actions()
            if rng.random() < epsilon:
                action = int(rng.choice(available))
            else:
                values = q[state][list(available)]
                best_value = float(values.max())
                candidates = [
                    action_index
                    for action_index, value in zip(available, values)
                    if float(value) == best_value
                ]
                action = int(rng.choice(candidates))

            result = env.step(GENRE_IDS[action])
            episode_return += result.reward
            next_state = observation(env.state_tuple(), config.observe_feedback)
            if result.done:
                target = result.reward
            else:
                next_available = env.available_actions()
                target = result.reward + float(config.gamma) * float(
                    q[next_state][list(next_available)].max()
                )
            q[state][action] += float(config.alpha) * (target - q[state][action])
            state = next_state
        returns.append(episode_return)

        if progress_every and (episode + 1) % progress_every == 0:
            window = returns[-progress_every:]
            print(
                f"episode {episode + 1}/{config.episodes} "
                f"eps={epsilon:.4f} mean_return={np.mean(window):.4f}",
                flush=True,
            )

    elapsed = time.time() - started
    last_window = returns[-1000:] if len(returns) >= 1000 else returns
    qtable = QTable(
        values=q,
        genre_ids=tuple(GENRE_IDS),
        config=config.to_dict(),
        version=MODEL_VERSION,
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        training={
            "episodes": int(config.episodes),
            "seed": int(config.seed),
            "mean_return_last_1000": round(float(np.mean(last_window)), 6),
            "mean_return_last_10pct": round(
                float(np.mean(returns[-max(1, len(returns) // 10) :])), 6
            ),
            "elapsed_seconds": round(float(elapsed), 3),
            "state_count": int(np.count_nonzero(np.any(np.abs(q) > 1e-12, axis=-1))),
        },
    )
    return TrainingResult(
        qtable=qtable,
        episode_returns=returns,
        epsilons=epsilons,
        elapsed_seconds=elapsed,
    )
