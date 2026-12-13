"""Load and validate the frozen 40-movie catalog."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

from .config import (
    AUDIT_GENRE_TO_ID,
    GENRE_CATALOG_VERSION,
    GENRE_IDS,
    GENRE_LABELS,
    REPO_ROOT,
)


@dataclass(frozen=True)
class Movie:
    item_id: int
    title_zh: str
    title_en: str
    release_year: int
    primary_genre_id: str
    primary_genre_label: str
    kion_genres: Tuple[str, ...]
    poster_path: str
    synopsis_zh: str


@dataclass(frozen=True)
class Catalog:
    movies: Tuple[Movie, ...]
    by_id: Dict[int, Movie]
    item_ids: Tuple[int, ...]
    genre_items: Dict[str, Tuple[int, ...]]
    sha256: str

    def movie(self, item_id: int) -> Movie:
        try:
            return self.by_id[int(item_id)]
        except KeyError as exc:
            raise KeyError(f"unknown item_id: {item_id}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_catalog(repo_root: Optional[Path] = None) -> Catalog:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    catalog_path = root / "data" / "movies.json"
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("data/movies.json must contain a JSON array")

    movies = []
    seen = set()
    for row in raw:
        item_id = int(row["item_id"])
        if item_id in seen:
            raise ValueError(f"duplicate item_id in catalog: {item_id}")
        seen.add(item_id)
        audit_genre = row.get("audit_primary_genre_en")
        if audit_genre not in AUDIT_GENRE_TO_ID:
            raise ValueError(
                f"item {item_id} has unsupported audit_primary_genre_en: {audit_genre!r}"
            )
        genre_id = AUDIT_GENRE_TO_ID[audit_genre]
        movies.append(
            Movie(
                item_id=item_id,
                title_zh=row["title_zh"],
                title_en=row.get("original_title") or row.get("tmdb_title") or "",
                release_year=int(row["release_year"]),
                primary_genre_id=genre_id,
                primary_genre_label=GENRE_LABELS[genre_id],
                kion_genres=tuple(row.get("kion_genres_en") or ()),
                poster_path=row.get("poster_path", ""),
                synopsis_zh=row.get("synopsis_zh", ""),
            )
        )

    movies.sort(key=lambda movie: movie.item_id)
    by_id = {movie.item_id: movie for movie in movies}
    item_ids = tuple(movie.item_id for movie in movies)
    genre_items = {
        genre_id: tuple(item_id for item_id in item_ids if by_id[item_id].primary_genre_id == genre_id)
        for genre_id in GENRE_IDS
    }
    if not movies:
        raise ValueError("the movie catalog is empty")
    if any(not items for items in genre_items.values()):
        raise ValueError(f"every genre needs at least one movie: {genre_items}")

    return Catalog(
        movies=tuple(movies),
        by_id=by_id,
        item_ids=item_ids,
        genre_items=genre_items,
        sha256=sha256_file(catalog_path),
    )


def genre_catalog_payload(
    catalog: Catalog,
    item_stats: Optional[Mapping[int, Mapping[str, float]]] = None,
) -> Dict[str, object]:
    """Serializable genre catalog for the backend's genres/movie_genres tables.

    ``position=0`` is the audited primary genre used by the RL action space.
    """

    stats = item_stats or {}
    genres = []
    for genre_id in GENRE_IDS:
        item_ids = list(catalog.genre_items[genre_id])
        if stats:
            item_ids.sort(
                key=lambda item_id: (
                    -float(stats[item_id]["completion_rate"]),
                    -int(stats[item_id]["watch_count"]),
                    int(item_id),
                )
            )
        genres.append(
            {
                "genre_id": genre_id,
                "label_zh": GENRE_LABELS[genre_id],
                "item_ids": item_ids,
            }
        )
    items = []
    for item_id in catalog.item_ids:
        movie = catalog.by_id[item_id]
        row = {
            "item_id": item_id,
            "title_zh": movie.title_zh,
            "title_en": movie.title_en,
            "release_year": movie.release_year,
            "genre_id": movie.primary_genre_id,
            "genre_label_zh": movie.primary_genre_label,
            "kion_genres_en": list(movie.kion_genres),
        }
        if stats and item_id in stats:
            row.update(
                {
                    "watch_count": int(stats[item_id]["watch_count"]),
                    "completion_rate": round(float(stats[item_id]["completion_rate"]), 6),
                    "mean_watched_pct": round(float(stats[item_id]["mean_watched_pct"]), 4),
                }
            )
        items.append(row)
    return {
        "version": GENRE_CATALOG_VERSION,
        "source_field": "audit_primary_genre_en",
        "genres": genres,
        "items": items,
    }
