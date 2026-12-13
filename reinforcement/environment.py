"""A small, reproducible five-step movie recommendation environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .config import FEEDBACK_TO_INDEX, GENRE_IDS, HORIZON, PCT_BINS
from .data import SessionStats


@dataclass(frozen=True)
class StepResult:
    step: int
    state_before: Dict[str, Optional[str]]
    genre_id: str
    item_id: int
    watched_pct: float
    reward: float
    state_after: Dict[str, Optional[str]]
    done: bool


class SessionEnv:
    """Recommend one movie per step; feedback is sampled from KION statistics.

    The state is ``(step, preferred genre, previous genre, previous feedback)``.
    The reward is ``watched_pct / 100``. A cold-start policy that never reaches
    an 80% completion keeps ``preferred`` empty; the first completed movie sets
    the session preference to its primary genre.
    """

    def __init__(
        self,
        stats: SessionStats,
        seed: int = 0,
        profile_prob: Optional[np.ndarray] = None,
        cold_start_prob: float = 1.0,
        horizon: int = HORIZON,
    ) -> None:
        self.stats = stats
        self.rng = np.random.default_rng(int(seed))
        self.profile_prob = None if profile_prob is None else np.asarray(profile_prob, dtype=float)
        self.cold_start_prob = float(cold_start_prob)
        self.horizon = int(horizon)
        self.reset()

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def reset(self, preferred_genre_id: Optional[str] = None) -> Tuple[int, int, int, int]:
        self.used = np.zeros(self.stats.n_items, dtype=bool)
        self.step_no = 1
        if preferred_genre_id is not None:
            if preferred_genre_id not in self.stats.genre_index:
                raise ValueError(f"unknown preferred genre: {preferred_genre_id!r}")
            self.preferred_genre_id: Optional[str] = preferred_genre_id
        elif self.profile_prob is not None and self.rng.random() >= self.cold_start_prob:
            genre_idx = int(self.rng.choice(self.stats.n_genres, p=self.profile_prob))
            self.preferred_genre_id = GENRE_IDS[genre_idx]
        else:
            self.preferred_genre_id = None
        self.previous_genre_id: Optional[str] = None
        self.previous_feedback = "start"
        return self.state_tuple()

    def state_tuple(self) -> Tuple[int, int, int, int]:
        return (
            self.step_no,
            self.stats.genre_index_or_zero(self.preferred_genre_id),
            self.stats.genre_index_or_zero(self.previous_genre_id),
            FEEDBACK_TO_INDEX[self.previous_feedback],
        )

    def state_dict(self) -> Dict[str, Optional[str]]:
        return {
            "preferred_genre_id": self.preferred_genre_id,
            "previous_genre_id": self.previous_genre_id,
            "previous_feedback": self.previous_feedback,
        }

    @property
    def done(self) -> bool:
        return self.step_no > self.horizon

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def available_genres(self) -> Tuple[str, ...]:
        return tuple(
            genre_id
            for genre_id in GENRE_IDS
            if self.item_for(genre_id) is not None
        )

    def available_actions(self) -> Tuple[int, ...]:
        return tuple(
            index
            for index, genre_id in enumerate(GENRE_IDS)
            if self.item_for(genre_id) is not None
        )

    def item_for(self, genre_id: str) -> Optional[int]:
        if genre_id not in self.stats.items_by_genre:
            raise ValueError(f"unknown genre: {genre_id!r}")
        for item_id in self.stats.items_by_genre[genre_id]:
            if not self.used[self.stats.item_index[item_id]]:
                return item_id
        return None

    def _sample_pct(self, item_index: int) -> int:
        pref_idx = self.stats.genre_index_or_zero(self.preferred_genre_id)
        if self.previous_feedback == "start":
            cumulative = self.stats.cum2[pref_idx, item_index]
        else:
            feedback_idx = FEEDBACK_TO_INDEX[self.previous_feedback] - 1
            cumulative = self.stats.cum3[pref_idx, feedback_idx, item_index]
        draw = self.rng.random()
        pct = int(np.searchsorted(cumulative, draw, side="right"))
        if pct >= PCT_BINS:
            pct = PCT_BINS - 1
        return pct

    @staticmethod
    def _feedback_name(watched_pct: float) -> str:
        if watched_pct < 20:
            return "low"
        if watched_pct < 80:
            return "medium"
        return "completed"

    def step(self, genre_id: str) -> StepResult:
        if self.done:
            raise RuntimeError("episode finished; reset before stepping")
        if genre_id not in GENRE_IDS:
            raise ValueError(f"unknown genre: {genre_id!r}")
        item_id = self.item_for(genre_id)
        if item_id is None:
            raise ValueError(f"genre has no remaining movie: {genre_id!r}")
        state_before = self.state_dict()
        step_number = self.step_no
        item_index = self.stats.item_index[item_id]
        self.used[item_index] = True

        watched_pct = self._sample_pct(item_index)
        reward = watched_pct / 100.0
        if self.preferred_genre_id is None and watched_pct >= 80:
            self.preferred_genre_id = genre_id
        self.previous_genre_id = genre_id
        self.previous_feedback = self._feedback_name(watched_pct)
        self.step_no += 1

        return StepResult(
            step=step_number,
            state_before=state_before,
            genre_id=genre_id,
            item_id=item_id,
            watched_pct=float(watched_pct),
            reward=float(reward),
            state_after=self.state_dict(),
            done=self.done,
        )
