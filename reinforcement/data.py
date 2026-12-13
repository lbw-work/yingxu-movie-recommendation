"""Build the empirical session simulator from the KION training split.

The public log is aggregated per user and movie and has no click, exposure or
session order. The simulator therefore estimates distributions from the
training split and generates a synthetic five-step session:

* a movie histogram for the whole training split,
* a ``preference x movie`` histogram,
* a ``preference x previous feedback x movie`` histogram.

The last table is the data-driven part that makes ``previous_feedback`` a real
state variable. It is estimated from a user's most recent watch on a strictly
earlier date; same-day order is unknown in KION and is deliberately ignored.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .catalog import Catalog, load_catalog, sha256_file
from .config import (
    DEFAULT_HISTORY_PREFERRED_GENRE_ID,
    ENVIRONMENT_VERSION,
    FEEDBACK_LEVELS,
    FEEDBACK_SHRINKAGE,
    FEEDBACK_THRESHOLDS,
    GENRE_IDS,
    GENRE_LABELS,
    PACKAGE_DIR,
    PCT_BINS,
    PREFERENCE_SHRINKAGE,
    REPO_ROOT,
)


@dataclass
class SessionStats:
    """All lookup tables needed by :class:`SessionEnv`."""

    catalog: Catalog
    item_ids: Tuple[int, ...]
    item_index: Dict[int, int]
    genre_index: Dict[str, int]
    movie_hist: np.ndarray
    hist2: np.ndarray
    hist3: np.ndarray
    cum2: np.ndarray
    cum3: np.ndarray
    profile_counts: np.ndarray
    item_stats: Dict[int, Dict[str, float]]
    items_by_genre: Dict[str, Tuple[int, ...]]
    train_sha256: str
    rows: int
    users: int
    date_range: Tuple[str, str]
    smoothing: Dict[str, float] = field(
        default_factory=lambda: {
            "preference_shrinkage": PREFERENCE_SHRINKAGE,
            "feedback_shrinkage": FEEDBACK_SHRINKAGE,
            "movie_laplace": 1.0,
        }
    )

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    @property
    def n_genres(self) -> int:
        return len(GENRE_IDS)

    @property
    def profile_prob(self) -> np.ndarray:
        total = float(self.profile_counts.sum())
        if total <= 0:
            return np.full(self.n_genres, 1.0 / self.n_genres)
        return self.profile_counts.astype(np.float64) / total

    def genre_id(self, index: int) -> str:
        return GENRE_IDS[index - 1]

    def genre_index_or_zero(self, genre_id: Optional[str]) -> int:
        if genre_id is None:
            return 0
        return self.genre_index[genre_id]

    def item_id(self, index: int) -> int:
        return self.item_ids[index]

    def item_index_for(self, item_id: int) -> int:
        return self.item_index[int(item_id)]


def _feedback_bucket(watched_pct: float) -> int:
    low, completed = FEEDBACK_THRESHOLDS
    if watched_pct < low:
        return 0
    if watched_pct < completed:
        return 1
    return 2


def _dominant_genre(counts: Mapping[str, int], last_genre: Optional[str]) -> Optional[str]:
    if not counts:
        return None
    best = max(counts.values())
    tied = sorted(genre for genre, count in counts.items() if count == best)
    if last_genre is not None and last_genre in tied:
        return last_genre
    return tied[0]


def _prior_preference_and_feedback(
    train: pd.DataFrame, catalog: Catalog
) -> Tuple[List[Optional[str]], List[int]]:
    """Return per-row prior preference and previous feedback index.

    ``preferred`` uses only rows with a strictly earlier ``last_watch_dt``.
    ``feedback`` uses the most recent strictly earlier row, or ``-1`` for
    ``start``. Rows on the same date are not ordered and are excluded from the
    prior context.
    """

    genre_of_item = {item_id: movie.primary_genre_id for item_id, movie in catalog.by_id.items()}
    counts: Dict[int, Counter] = defaultdict(Counter)
    last_genre: Dict[int, str] = {}
    last_date: Dict[int, object] = {}
    last_pct: Dict[int, float] = {}
    preferred: List[Optional[str]] = []
    feedback: List[int] = []

    for row in train.itertuples(index=False):
        user_id = int(row.user_id)
        current_genre = genre_of_item[int(row.item_id)]

        prior_counts = counts[user_id]
        preference = _dominant_genre(prior_counts, last_genre.get(user_id))
        preferred.append(preference)

        current_date = row.last_watch_dt
        if user_id in last_pct and last_date[user_id] < current_date:
            feedback.append(_feedback_bucket(float(last_pct[user_id])))
        else:
            feedback.append(-1)

        prior_counts[current_genre] += 1
        last_genre[user_id] = current_genre
        last_date[user_id] = current_date
        last_pct[user_id] = float(row.watched_pct)

    return preferred, feedback


def _user_profile_genres(train: pd.DataFrame, catalog: Catalog) -> np.ndarray:
    """Dominant primary genre of each training user over all their rows."""

    genre_of_item = {item_id: movie.primary_genre_id for item_id, movie in catalog.by_id.items()}
    counts: Dict[int, Counter] = defaultdict(Counter)
    last_genre: Dict[int, str] = {}
    for row in train.itertuples(index=False):
        user_id = int(row.user_id)
        genre = genre_of_item[int(row.item_id)]
        counts[user_id][genre] += 1
        last_genre[user_id] = genre
    profile_counts = np.zeros(len(GENRE_IDS), dtype=np.int64)
    for user_id, user_counts in counts.items():
        genre = _dominant_genre(user_counts, last_genre.get(user_id))
        profile_counts[GENRE_IDS.index(genre)] += 1
    return profile_counts


def _item_statistics(train: pd.DataFrame, catalog: Catalog) -> Dict[int, Dict[str, float]]:
    grouped = train.groupby("item_id")
    stats: Dict[int, Dict[str, float]] = {}
    for item_id in catalog.item_ids:
        if item_id in grouped.groups:
            group = grouped.get_group(item_id)
            stats[item_id] = {
                "watch_count": int(len(group)),
                "completion_rate": float(group["watch_ge_80"].mean()),
                "mean_watched_pct": float(group["watched_pct"].mean()),
                "mean_total_dur": float(group["total_dur"].mean()),
            }
        else:
            stats[item_id] = {
                "watch_count": 0,
                "completion_rate": 0.0,
                "mean_watched_pct": 0.0,
                "mean_total_dur": 0.0,
            }
    return stats


def _items_by_genre(
    catalog: Catalog, item_stats: Mapping[int, Mapping[str, float]]
) -> Dict[str, Tuple[int, ...]]:
    ordered: Dict[str, Tuple[int, ...]] = {}
    for genre_id in GENRE_IDS:
        items = [item_id for item_id in catalog.genre_items[genre_id]]
        items.sort(
            key=lambda item_id: (
                -float(item_stats[item_id]["completion_rate"]),
                -int(item_stats[item_id]["watch_count"]),
                int(item_id),
            )
        )
        ordered[genre_id] = tuple(items)
    return ordered


def build_session_stats(
    train: pd.DataFrame,
    catalog: Optional[Catalog] = None,
    preference_shrinkage: float = PREFERENCE_SHRINKAGE,
    feedback_shrinkage: float = FEEDBACK_SHRINKAGE,
    repo_root: Optional[Path] = None,
) -> SessionStats:
    catalog = catalog or load_catalog()
    required = {"user_id", "item_id", "last_watch_dt", "total_dur", "watched_pct", "watch_ge_80"}
    missing = required.difference(train.columns)
    if missing:
        raise ValueError(f"training split is missing columns: {sorted(missing)}")
    if train.empty:
        raise ValueError("training split is empty")
    unknown = set(train["item_id"].astype(int)).difference(catalog.by_id)
    if unknown:
        raise ValueError(f"training split contains unknown item ids: {sorted(unknown)}")

    train = train.sort_values(["user_id", "last_watch_dt", "item_id"]).reset_index(drop=True)
    preferred, feedback = _prior_preference_and_feedback(train, catalog)
    train = train.copy()
    train["preferred_genre_id"] = preferred
    train["previous_feedback"] = feedback

    item_ids = catalog.item_ids
    item_index = {item_id: index for index, item_id in enumerate(item_ids)}
    genre_index = {genre_id: index + 1 for index, genre_id in enumerate(GENRE_IDS)}
    pct = np.rint(train["watched_pct"].to_numpy(dtype=np.float64)).astype(np.int64)
    pct = np.clip(pct, 0, PCT_BINS - 1)

    movie_hist = np.zeros((len(item_ids), PCT_BINS), dtype=np.int64)
    hist2 = np.zeros((len(GENRE_IDS) + 1, len(item_ids), PCT_BINS), dtype=np.int64)
    hist3 = np.zeros((len(GENRE_IDS) + 1, 3, len(item_ids), PCT_BINS), dtype=np.int64)

    for row_index, row in enumerate(train.itertuples(index=False)):
        item_idx = item_index[int(row.item_id)]
        pref_idx = 0 if row.preferred_genre_id is None else genre_index[row.preferred_genre_id]
        pct_idx = int(pct[row_index])
        movie_hist[item_idx, pct_idx] += 1
        hist2[pref_idx, item_idx, pct_idx] += 1
        if row.previous_feedback >= 0:
            hist3[pref_idx, row.previous_feedback, item_idx, pct_idx] += 1

    movie_p = (movie_hist + 1.0) / (movie_hist.sum(axis=1, keepdims=True) + float(PCT_BINS))
    p2 = np.empty(hist2.shape, dtype=np.float64)
    p2[0] = movie_p
    for pref_idx in range(1, len(GENRE_IDS) + 1):
        n = hist2[pref_idx].sum(axis=1, keepdims=True)
        p2[pref_idx] = (hist2[pref_idx] + preference_shrinkage * movie_p) / (
            n + preference_shrinkage
        )
    p3 = np.empty(hist3.shape, dtype=np.float64)
    for pref_idx in range(len(GENRE_IDS) + 1):
        for feedback_idx in range(3):
            n = hist3[pref_idx, feedback_idx].sum(axis=1, keepdims=True)
            p3[pref_idx, feedback_idx] = (
                hist3[pref_idx, feedback_idx] + feedback_shrinkage * p2[pref_idx]
            ) / (n + feedback_shrinkage)

    cum2 = np.cumsum(p2, axis=-1)
    cum3 = np.cumsum(p3, axis=-1)
    cum2[..., -1] = 1.0
    cum3[..., -1] = 1.0

    item_stats = _item_statistics(train, catalog)
    items_by_genre = _items_by_genre(catalog, item_stats)
    profile_counts = _user_profile_genres(train, catalog)
    root = Path(repo_root) if repo_root is not None else REPO_ROOT

    dates = train["last_watch_dt"]
    return SessionStats(
        catalog=catalog,
        item_ids=item_ids,
        item_index=item_index,
        genre_index=genre_index,
        movie_hist=movie_hist,
        hist2=hist2,
        hist3=hist3,
        cum2=cum2,
        cum3=cum3,
        profile_counts=profile_counts,
        item_stats=item_stats,
        items_by_genre=items_by_genre,
        train_sha256=sha256_file(root / "data" / "splits" / "train.parquet"),
        rows=int(len(train)),
        users=int(train["user_id"].nunique()),
        date_range=(str(dates.min()), str(dates.max())),
        smoothing={
            "preference_shrinkage": float(preference_shrinkage),
            "feedback_shrinkage": float(feedback_shrinkage),
            "movie_laplace": 1.0,
        },
    )


def load_train_split(repo_root: Optional[Path] = None) -> pd.DataFrame:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    path = root / "data" / "splits" / "train.parquet"
    return pd.read_parquet(path)


def load_history_split(split: str, repo_root: Optional[Path] = None) -> pd.DataFrame:
    if split not in {"validation", "test"}:
        raise ValueError("history split must be 'validation' or 'test'")
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    path = root / "data" / "splits" / f"{split}_history.parquet"
    return pd.read_parquet(path)


def history_profile_genres(history: pd.DataFrame, catalog: Catalog) -> List[str]:
    """One dominant primary genre per user in a history split."""

    genre_of_item = {item_id: movie.primary_genre_id for item_id, movie in catalog.by_id.items()}
    ordered = history.sort_values(["user_id", "last_watch_dt", "item_id"])
    counts: Dict[int, Counter] = defaultdict(Counter)
    last_genre: Dict[int, str] = {}
    for row in ordered.itertuples(index=False):
        user_id = int(row.user_id)
        genre = genre_of_item[int(row.item_id)]
        counts[user_id][genre] += 1
        last_genre[user_id] = genre
    profiles = []
    for user_id in sorted(counts):
        genre = _dominant_genre(counts[user_id], last_genre.get(user_id))
        if genre is not None:
            profiles.append(genre)
    return profiles


def infer_profile_genre(
    item_ids: Sequence[int],
    catalog: Optional[Catalog] = None,
    completed_item_ids: Optional[Iterable[int]] = None,
) -> Optional[str]:
    """Infer a dominant genre from a demo profile's item list.

    If ``completed_item_ids`` is provided (items with ``watched_pct >= 80``),
    only those are used; otherwise every item is counted.
    """

    catalog = catalog or load_catalog()
    chosen = list(completed_item_ids) if completed_item_ids is not None else list(item_ids)
    counts: Counter = Counter()
    last_genre = None
    for item_id in chosen:
        movie = catalog.by_id.get(int(item_id))
        if movie is None:
            continue
        counts[movie.primary_genre_id] += 1
        last_genre = movie.primary_genre_id
    return _dominant_genre(counts, last_genre)


def save_environment(stats: SessionStats, artifact_dir: Optional[Path] = None) -> Dict[str, Path]:
    artifact_dir = Path(artifact_dir) if artifact_dir is not None else PACKAGE_DIR / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    npz_path = artifact_dir / "environment.npz"
    meta_path = artifact_dir / "environment.json"
    np.savez_compressed(
        npz_path,
        movie_hist=stats.movie_hist.astype(np.int32),
        hist2=stats.hist2.astype(np.int32),
        hist3=stats.hist3.astype(np.int32),
        profile_counts=stats.profile_counts.astype(np.int64),
    )
    metadata = {
        "environment_version": ENVIRONMENT_VERSION,
        "catalog_sha256": stats.catalog.sha256,
        "train_sha256": stats.train_sha256,
        "rows": stats.rows,
        "users": stats.users,
        "date_range": list(stats.date_range),
        "smoothing": stats.smoothing,
        "feedback_levels": list(FEEDBACK_LEVELS),
        "feedback_thresholds": list(FEEDBACK_THRESHOLDS),
        "genre_ids": list(GENRE_IDS),
        "genre_labels": dict(GENRE_LABELS),
        "item_ids": list(stats.item_ids),
        "item_stats": {str(item_id): stats.item_stats[item_id] for item_id in stats.item_ids},
        "items_by_genre": {genre_id: list(items) for genre_id, items in stats.items_by_genre.items()},
        "profile_counts": {
            genre_id: int(stats.profile_counts[index])
            for index, genre_id in enumerate(GENRE_IDS)
        },
        "default_history_preferred_genre_id": DEFAULT_HISTORY_PREFERRED_GENRE_ID,
        "notes": (
            "Simulation distributions are estimated from data/splits/train.parquet only. "
            "Validation and test history splits are used only to initialise demo profiles."
        ),
    }
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"npz": npz_path, "metadata": meta_path}


def load_environment(
    artifact_dir: Optional[Path] = None,
    catalog: Optional[Catalog] = None,
    strict_catalog: bool = True,
) -> SessionStats:
    artifact_dir = Path(artifact_dir) if artifact_dir is not None else PACKAGE_DIR / "artifacts"
    meta_path = artifact_dir / "environment.json"
    npz_path = artifact_dir / "environment.npz"
    if not meta_path.exists() or not npz_path.exists():
        raise FileNotFoundError(
            f"environment artifacts not found in {artifact_dir}; run `python -m reinforcement.train` first"
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    catalog = catalog or load_catalog()
    if strict_catalog and metadata["catalog_sha256"] != catalog.sha256:
        raise ValueError(
            "catalog fingerprint changed; retrain the RL artifacts: "
            f"{metadata['catalog_sha256'][:12]} != {catalog.sha256[:12]}"
        )
    arrays = np.load(npz_path)
    movie_hist = arrays["movie_hist"].astype(np.int64)
    hist2 = arrays["hist2"].astype(np.int64)
    hist3 = arrays["hist3"].astype(np.int64)
    profile_counts = arrays["profile_counts"].astype(np.int64)

    # Recompute the cumulative tables from the saved histograms so the service
    # does not depend on a second, potentially stale copy.
    movie_p = (movie_hist + 1.0) / (movie_hist.sum(axis=1, keepdims=True) + float(PCT_BINS))
    p2 = np.empty(hist2.shape, dtype=np.float64)
    p2[0] = movie_p
    for pref_idx in range(1, len(GENRE_IDS) + 1):
        n = hist2[pref_idx].sum(axis=1, keepdims=True)
        p2[pref_idx] = (
            hist2[pref_idx] + float(metadata["smoothing"]["preference_shrinkage"]) * movie_p
        ) / (n + float(metadata["smoothing"]["preference_shrinkage"]))
    p3 = np.empty(hist3.shape, dtype=np.float64)
    for pref_idx in range(len(GENRE_IDS) + 1):
        for feedback_idx in range(3):
            n = hist3[pref_idx, feedback_idx].sum(axis=1, keepdims=True)
            p3[pref_idx, feedback_idx] = (
                hist3[pref_idx, feedback_idx]
                + float(metadata["smoothing"]["feedback_shrinkage"]) * p2[pref_idx]
            ) / (n + float(metadata["smoothing"]["feedback_shrinkage"]))
    cum2 = np.cumsum(p2, axis=-1)
    cum3 = np.cumsum(p3, axis=-1)
    cum2[..., -1] = 1.0
    cum3[..., -1] = 1.0

    item_ids = tuple(int(item_id) for item_id in metadata["item_ids"])
    item_index = {item_id: index for index, item_id in enumerate(item_ids)}
    genre_index = {genre_id: index + 1 for index, genre_id in enumerate(GENRE_IDS)}
    item_stats = {int(item_id): stats for item_id, stats in metadata["item_stats"].items()}
    items_by_genre = {
        genre_id: tuple(int(item_id) for item_id in ids)
        for genre_id, ids in metadata["items_by_genre"].items()
    }
    return SessionStats(
        catalog=catalog,
        item_ids=item_ids,
        item_index=item_index,
        genre_index=genre_index,
        movie_hist=movie_hist,
        hist2=hist2,
        hist3=hist3,
        cum2=cum2,
        cum3=cum3,
        profile_counts=profile_counts,
        item_stats=item_stats,
        items_by_genre=items_by_genre,
        train_sha256=metadata["train_sha256"],
        rows=int(metadata["rows"]),
        users=int(metadata["users"]),
        date_range=tuple(metadata["date_range"]),
        smoothing=dict(metadata["smoothing"]),
    )
