"""Tests for the reinforcement-learning module.

Run from the repository root::

    python -m unittest discover -s reinforcement/tests -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from reinforcement.catalog import genre_catalog_payload, load_catalog
from reinforcement.config import (
    DEFAULT_ARTIFACT_DIR,
    GENRE_IDS,
    HORIZON,
    PCT_BINS,
)
from reinforcement.data import (
    _daily_context,
    build_session_stats,
    history_profile_genres,
    load_environment,
    load_history_split,
    load_train_split,
)
from reinforcement.environment import SessionEnv
from reinforcement.q_learning import QLearningConfig, QTable, train_q_learning
from reinforcement.service import simulate_experiment


class ReinforcementTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()
        cls.train = load_train_split()
        cls.stats = build_session_stats(cls.train, cls.catalog)

    def test_daily_snapshot_is_order_independent(self):
        a, b = [self.stats.items_by_genre[g][0] for g in ("action", "comedy")]
        rows = [(1, 1, a, 90), (1, 2, b, 10), (1, 2, a, 90),
                (1, 3, b, 0), (2, 3, a, 20)]
        for order in (rows, [rows[0], rows[2], rows[1], *rows[3:]]):
            frame = pd.DataFrame(order, columns=["user_id", "last_watch_dt", "item_id", "watched_pct"])
            prefs, feedback, profiles = _daily_context(frame, self.catalog)
            self.assertEqual(prefs, [None, "action", "action", "action", None])
            self.assertEqual(feedback, [-1, 2, 2, 1, -1])
            self.assertEqual(profiles, ["comedy", "action"])

    def test_masked_policy_keeps_environment_feedback(self):
        cfg = QLearningConfig(episodes=100, observe_feedback=False)
        table = train_q_learning(self.stats, cfg).qtable
        self.assertFalse(table.values[:, :, :, 1:, :].any())
        env = SessionEnv(self.stats)
        env._sample_pct = lambda _: 30
        env.step("action")
        state = env.state_tuple()
        self.assertEqual(state[-1], 2)
        table.values[(*state[:3], 0)] = np.arange(7)
        self.assertEqual(table.best_action(state, range(7)), 6)

    def test_catalog_contract(self) -> None:
        self.assertEqual(len(self.catalog.item_ids), 40)
        self.assertEqual(len(set(self.catalog.item_ids)), 40)
        self.assertEqual(set(self.catalog.genre_items), set(GENRE_IDS))
        for genre_id, items in self.catalog.genre_items.items():
            self.assertTrue(items, genre_id)
        payload = genre_catalog_payload(self.catalog, self.stats.item_stats)
        self.assertEqual(len(payload["genres"]), 7)
        self.assertEqual(len(payload["items"]), 40)
        self.assertEqual(payload["source_field"], "audit_primary_genre_en")
        for item in payload["items"]:
            self.assertIn(item["genre_id"], GENRE_IDS)
            self.assertIn("completion_rate", item)

    def test_histograms_and_profiles(self) -> None:
        self.assertEqual(int(self.stats.movie_hist.sum()), self.stats.rows)
        self.assertEqual(
            int(self.stats.profile_counts.sum()), int(self.train["user_id"].nunique())
        )
        np.testing.assert_allclose(self.stats.cum2[..., -1], 1.0)
        np.testing.assert_allclose(self.stats.cum3[..., -1], 1.0)
        self.assertEqual(self.stats.movie_hist.shape[1], PCT_BINS)
        for genre_id, items in self.stats.items_by_genre.items():
            rates = [self.stats.item_stats[item]["completion_rate"] for item in items]
            self.assertEqual(rates, sorted(rates, reverse=True), genre_id)

    def test_history_profiles_are_valid(self) -> None:
        for split in ("validation", "test"):
            profiles = history_profile_genres(load_history_split(split), self.catalog)
            self.assertTrue(profiles)
            self.assertTrue(set(profiles).issubset(set(GENRE_IDS)))

    def test_environment_step_and_state(self) -> None:
        env = SessionEnv(self.stats, seed=11, profile_prob=None)
        state = env.reset()
        self.assertEqual(state, (1, 0, 0, 0))
        self.assertEqual(set(env.available_genres()), set(GENRE_IDS))
        env._sample_pct = lambda item_index: 100  # type: ignore[assignment]
        result = env.step("action")
        self.assertEqual(result.watched_pct, 100.0)
        self.assertEqual(result.reward, 1.0)
        self.assertEqual(result.genre_id, "action")
        self.assertEqual(env.preferred_genre_id, "action")
        self.assertEqual(env.previous_feedback, "completed")
        self.assertNotIn(result.item_id, [env.item_for(genre) for genre in GENRE_IDS])

        env._sample_pct = lambda item_index: 10  # type: ignore[assignment]
        result = env.step("animation")
        self.assertEqual(env.previous_feedback, "low")
        self.assertEqual(result.state_after["previous_genre_id"], "animation")

    def test_episode_length(self) -> None:
        env = SessionEnv(self.stats, seed=3, profile_prob=None)
        env._sample_pct = lambda item_index: 100  # type: ignore[assignment]
        env.reset()
        for _ in range(HORIZON):
            env.step("action")
        self.assertTrue(env.done)
        with self.assertRaises(RuntimeError):
            env.step("action")
        self.assertEqual(env.step_no, HORIZON + 1)
        self.assertEqual(len(env.used), 40)
        self.assertEqual(int(env.used.sum()), HORIZON)

    def test_q_table_roundtrip(self) -> None:
        config = QLearningConfig(episodes=400, epsilon_start=0.5, epsilon_end=0.1, seed=5)
        result = train_q_learning(self.stats, config)
        table = result.qtable
        self.assertEqual(table.values.shape, (HORIZON + 1, 8, 8, 4, 7))
        state = (1, 0, 0, 0)
        action = table.best_action(state, tuple(range(7)))
        self.assertTrue(0 <= action < 7)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q_table.json"
            table.save(path)
            loaded = QTable.load(path)
            np.testing.assert_allclose(loaded.values, table.values, atol=1e-6)
            self.assertEqual(loaded.config["episodes"], 400)

    def test_loaded_environment_matches(self) -> None:
        if not (DEFAULT_ARTIFACT_DIR / "environment.npz").exists():
            self.skipTest("main artifacts are not trained yet")
        loaded = load_environment(DEFAULT_ARTIFACT_DIR, self.catalog)
        np.testing.assert_array_equal(loaded.movie_hist, self.stats.movie_hist)
        np.testing.assert_allclose(loaded.cum2, self.stats.cum2)
        np.testing.assert_allclose(loaded.cum3, self.stats.cum3)


class ServiceTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (DEFAULT_ARTIFACT_DIR / "q_table.json").exists():
            raise unittest.SkipTest("main artifacts are not trained yet")
        cls.payload = simulate_experiment(42, 5, profile="new")

    def test_response_contract(self) -> None:
        payload = self.payload
        for key in (
            "seed",
            "steps",
            "source",
            "model_version",
            "environment_version",
            "preferred_genre_ids",
            "traces",
        ):
            self.assertIn(key, payload)
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["steps"], 5)
        self.assertEqual(payload["source"], "q_table")
        self.assertEqual(len(payload["traces"]), 3)
        self.assertEqual(
            [trace["strategy"] for trace in payload["traces"]],
            ["q_policy", "popularity", "greedy"],
        )
        for trace in payload["traces"]:
            self.assertEqual(len(trace["rounds"]), 5)
            self.assertAlmostEqual(
                trace["total_reward"],
                sum(round_["reward"] for round_ in trace["rounds"]),
                places=3,
            )
            for step, round_ in enumerate(trace["rounds"], start=1):
                self.assertEqual(round_["step"], step)
                self.assertIn(round_["genre_id"], GENRE_IDS)
                self.assertIn(round_["item_id"], load_catalog().item_ids)
                self.assertGreaterEqual(round_["watched_pct"], 0)
                self.assertLessEqual(round_["watched_pct"], 100)
                self.assertGreaterEqual(round_["reward"], 0)
                self.assertLessEqual(round_["reward"], 1)
                self.assertEqual(
                    set(round_["state"]),
                    {"preferred_genre_id", "previous_genre_id", "previous_feedback"},
                )

    def test_prefix_property(self) -> None:
        short = simulate_experiment(42, 2, profile="new")
        for short_trace, long_trace in zip(short["traces"], self.payload["traces"]):
            self.assertEqual(short_trace["rounds"], long_trace["rounds"][:2])

    def test_history_profile(self) -> None:
        payload = simulate_experiment(42, 5, profile="history")
        self.assertEqual(payload["preferred_genre_ids"], ["action"])
        self.assertEqual(payload["traces"][0]["rounds"][0]["state"]["preferred_genre_id"], "action")

    def test_explicit_preference(self) -> None:
        payload = simulate_experiment(42, 1, profile="new", preferred_genre_ids=["animation"])
        self.assertEqual(payload["preferred_genre_ids"], ["animation"])
        self.assertEqual(
            payload["traces"][0]["rounds"][0]["state"]["preferred_genre_id"], "animation"
        )

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            simulate_experiment(-1, 5)
        with self.assertRaises(ValueError):
            simulate_experiment(42, 6)
        with self.assertRaises(ValueError):
            simulate_experiment(42, 5, preferred_genre_ids=["unknown"])
        with self.assertRaises(ValueError):
            simulate_experiment(42, 5, profile="other")

    def test_json_serialisable(self) -> None:
        json.dumps(self.payload, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
