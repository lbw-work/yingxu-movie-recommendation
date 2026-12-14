"""SQLite database initialization, idempotent catalog import, and state queries."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator, Optional

from .catalog_loader import GENRE_DEFINITIONS, LoadedCatalogBundle
from .schemas import GenreOut, MovieCard, MovieDetail, WatchInput, WatchRecord
from .security import utc_now_iso


class Database:
    def __init__(self, db_path: Path, schema_path: Path) -> None:
        self.db_path = db_path
        self.schema_path = schema_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        try:
            yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        schema_sql = self.schema_path.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(schema_sql)

    def sync_catalog(self, bundle: LoadedCatalogBundle) -> None:
        """Idempotently upsert all genres, movies, and movie_genres while keeping visitor state."""
        with self.connect() as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            with conn:
                conn.executemany(
                    """
                    INSERT INTO genres (genre_id, label_zh, is_preference_option, display_order)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(genre_id) DO UPDATE SET
                        label_zh = excluded.label_zh,
                        is_preference_option = excluded.is_preference_option,
                        display_order = excluded.display_order
                    """,
                    [
                        (gid, label_zh, 1 if is_pref else 0, idx)
                        for idx, (gid, label_zh, is_pref, _aliases) in enumerate(GENRE_DEFINITIONS)
                    ],
                )

                conn.executemany(
                    """
                    INSERT INTO movies (
                        item_id, tmdb_id, imdb_id, title_zh, title_en, title_original,
                        release_year, synopsis_zh, synopsis_en, poster_path, has_poster,
                        hero_path, watch_count, historical_completion_rate, is_pilot40
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(item_id) DO UPDATE SET
                        tmdb_id = excluded.tmdb_id,
                        imdb_id = excluded.imdb_id,
                        title_zh = excluded.title_zh,
                        title_en = excluded.title_en,
                        title_original = excluded.title_original,
                        release_year = excluded.release_year,
                        synopsis_zh = excluded.synopsis_zh,
                        synopsis_en = excluded.synopsis_en,
                        poster_path = excluded.poster_path,
                        has_poster = excluded.has_poster,
                        hero_path = excluded.hero_path,
                        watch_count = excluded.watch_count,
                        historical_completion_rate = excluded.historical_completion_rate,
                        is_pilot40 = excluded.is_pilot40
                    """,
                    [
                        (
                            m.item_id,
                            m.tmdb_id,
                            m.imdb_id,
                            m.title_zh,
                            m.title_en,
                            m.title_original,
                            m.release_year,
                            m.synopsis_zh,
                            m.synopsis_en,
                            m.poster_path,
                            1 if m.has_poster else 0,
                            m.hero_path,
                            m.watch_count,
                            m.historical_completion_rate,
                            1 if m.is_pilot40 else 0,
                        )
                        for m in bundle.movies
                    ],
                )

                conn.execute("DELETE FROM movie_genres")
                mg_rows = [
                    (m.item_id, gid, pos)
                    for m in bundle.movies
                    for pos, gid in enumerate(m.genre_ids)
                ]
                conn.executemany(
                    "INSERT INTO movie_genres (item_id, genre_id, position) VALUES (?, ?, ?)",
                    mg_rows,
                )

    # --- Visitor & Session operations ---

    def find_visitor_by_token_hash(self, token_hash: str) -> Optional[str]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT visitor_id FROM visitors WHERE session_token_hash = ?",
                (token_hash,),
            ).fetchone()
            return str(row["visitor_id"]) if row else None

    def create_visitor(self, visitor_id: str, token_hash: str) -> str:
        created_at = utc_now_iso()
        with self.connect() as conn:
            with conn:
                conn.execute(
                    "INSERT INTO visitors (visitor_id, session_token_hash, created_at) VALUES (?, ?, ?)",
                    (visitor_id, token_hash, created_at),
                )
        return created_at

    # --- Genres & Movies queries ---

    def list_genres(self) -> list[GenreOut]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT g.genre_id, g.label_zh, g.is_preference_option
                FROM genres g
                WHERE EXISTS (SELECT 1 FROM movie_genres mg WHERE mg.genre_id = g.genre_id)
                ORDER BY g.display_order ASC, g.genre_id ASC
                """
            ).fetchall()
            return [
                GenreOut(
                    genre_id=r["genre_id"],
                    label_zh=r["label_zh"],
                    is_preference_option=bool(r["is_preference_option"]),
                )
                for r in rows
            ]

    def get_all_genre_ids(self) -> set[str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT genre_id FROM genres").fetchall()
            return {str(r["genre_id"]) for r in rows}

    def movie_exists(self, item_id: int) -> bool:
        with self.connect() as conn:
            row = conn.execute("SELECT 1 FROM movies WHERE item_id = ?", (item_id,)).fetchone()
            return row is not None

    def _fetch_genres_for_items(
        self, conn: sqlite3.Connection, item_ids: list[int]
    ) -> dict[int, list[GenreOut]]:
        if not item_ids:
            return {}
        placeholders = ",".join("?" for _ in item_ids)
        rows = conn.execute(
            f"""
            SELECT mg.item_id, g.genre_id, g.label_zh, g.is_preference_option
            FROM movie_genres mg
            JOIN genres g ON g.genre_id = mg.genre_id
            WHERE mg.item_id IN ({placeholders})
            ORDER BY mg.item_id ASC, mg.position ASC
            """,
            item_ids,
        ).fetchall()
        grouped: dict[int, list[GenreOut]] = {iid: [] for iid in item_ids}
        for r in rows:
            grouped[int(r["item_id"])].append(
                GenreOut(
                    genre_id=r["genre_id"],
                    label_zh=r["label_zh"],
                    is_preference_option=bool(r["is_preference_option"]),
                )
            )
        return grouped

    @staticmethod
    def _row_to_card(row: sqlite3.Row, genres: list[GenreOut]) -> MovieCard:
        return MovieCard(
            item_id=int(row["item_id"]),
            title_zh=row["title_zh"],
            title_en=row["title_en"],
            release_year=row["release_year"],
            poster_url=f"/posters/{row['poster_path']}",
            has_poster=bool(row["has_poster"]),
            hero_url=row["hero_path"],
            synopsis_zh=row["synopsis_zh"],
            watch_count=int(row["watch_count"]),
            historical_completion_rate=row["historical_completion_rate"],
            genres=genres,
        )

    @staticmethod
    def _row_to_detail(row: sqlite3.Row, genres: list[GenreOut]) -> MovieDetail:
        tmdb_id = row["tmdb_id"]
        tmdb_url = f"https://www.themoviedb.org/movie/{int(tmdb_id)}" if tmdb_id else None
        return MovieDetail(
            item_id=int(row["item_id"]),
            title_zh=row["title_zh"],
            title_en=row["title_en"],
            release_year=row["release_year"],
            poster_url=f"/posters/{row['poster_path']}",
            has_poster=bool(row["has_poster"]),
            hero_url=row["hero_path"],
            synopsis_zh=row["synopsis_zh"],
            synopsis_en=row["synopsis_en"],
            tmdb_url=tmdb_url,
            watch_count=int(row["watch_count"]),
            historical_completion_rate=row["historical_completion_rate"],
            genres=genres,
        )

    def get_movie_detail(self, item_id: int) -> Optional[MovieDetail]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM movies WHERE item_id = ?", (item_id,)).fetchone()
            if not row:
                return None
            genres = self._fetch_genres_for_items(conn, [item_id]).get(item_id, [])
            return self._row_to_detail(row, genres)

    def get_movie_details_by_ids(self, item_ids: list[int]) -> list[MovieDetail]:
        if not item_ids:
            return []
        with self.connect() as conn:
            placeholders = ",".join("?" for _ in item_ids)
            rows = conn.execute(
                f"SELECT * FROM movies WHERE item_id IN ({placeholders})",
                item_ids,
            ).fetchall()
            row_map = {int(r["item_id"]): r for r in rows}
            genres_map = self._fetch_genres_for_items(conn, list(row_map.keys()))
            return [
                self._row_to_detail(row_map[iid], genres_map.get(iid, []))
                for iid in item_ids
                if iid in row_map
            ]

    def get_movie_cards_by_ids(self, item_ids: list[int]) -> dict[int, MovieCard]:
        if not item_ids:
            return {}
        unique_ids = list(dict.fromkeys(item_ids))
        with self.connect() as conn:
            placeholders = ",".join("?" for _ in unique_ids)
            rows = conn.execute(
                f"SELECT * FROM movies WHERE item_id IN ({placeholders})",
                unique_ids,
            ).fetchall()
            row_map = {int(r["item_id"]): r for r in rows}
            genres_map = self._fetch_genres_for_items(conn, list(row_map.keys()))
            return {
                iid: self._row_to_card(row, genres_map.get(iid, []))
                for iid, row in row_map.items()
            }

    def list_movies(
        self,
        q: Optional[str] = None,
        genre_id: Optional[str] = None,
        sort: str = "hot",
        limit: int = 24,
        offset: int = 0,
    ) -> tuple[int, list[MovieCard]]:
        where_clauses: list[str] = []
        params: list[object] = []

        if genre_id:
            where_clauses.append(
                "EXISTS (SELECT 1 FROM movie_genres mg WHERE mg.item_id = m.item_id AND mg.genre_id = ?)"
            )
            params.append(genre_id)

        if q and q.strip():
            term = q.strip()
            like = f"%{term}%"
            if term.isdigit():
                where_clauses.append(
                    "(m.item_id = ? OR m.title_zh LIKE ? OR m.title_en LIKE ? OR m.title_original LIKE ? OR m.synopsis_zh LIKE ?)"
                )
                params.extend([int(term), like, like, like, like])
            else:
                where_clauses.append(
                    "(m.title_zh LIKE ? OR m.title_en LIKE ? OR m.title_original LIKE ? OR m.synopsis_zh LIKE ?)"
                )
                params.extend([like, like, like, like])

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        if sort == "year":
            order_sql = "ORDER BY COALESCE(m.release_year, 0) DESC, m.watch_count DESC, m.item_id ASC"
        else:
            order_sql = "ORDER BY m.watch_count DESC, m.item_id ASC"

        with self.connect() as conn:
            total = int(
                conn.execute(f"SELECT COUNT(*) AS c FROM movies m {where_sql}", params).fetchone()["c"]
            )
            rows = conn.execute(
                f"SELECT m.* FROM movies m {where_sql} {order_sql} LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            item_ids = [int(r["item_id"]) for r in rows]
            genres_map = self._fetch_genres_for_items(conn, item_ids)
            cards = [self._row_to_card(r, genres_map.get(int(r["item_id"]), [])) for r in rows]
            return total, cards

    # --- Preferences ---

    def get_preferences(self, visitor_id: str, profile: str) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT vp.genre_id
                FROM visitor_preferences vp
                JOIN genres g ON g.genre_id = vp.genre_id
                WHERE vp.visitor_id = ? AND vp.profile = ?
                ORDER BY g.display_order ASC, vp.genre_id ASC
                """,
                (visitor_id, profile),
            ).fetchall()
            return [str(r["genre_id"]) for r in rows]

    def replace_preferences(self, visitor_id: str, profile: str, genre_ids: list[str]) -> None:
        deduped = list(dict.fromkeys(genre_ids))
        with self.connect() as conn:
            with conn:
                conn.execute(
                    "DELETE FROM visitor_preferences WHERE visitor_id = ? AND profile = ?",
                    (visitor_id, profile),
                )
                if deduped:
                    conn.executemany(
                        "INSERT INTO visitor_preferences (visitor_id, profile, genre_id) VALUES (?, ?, ?)",
                        [(visitor_id, profile, gid) for gid in deduped],
                    )

    # --- Favorites & Favorite Events ---

    def list_favorites(self, visitor_id: str, profile: str) -> tuple[int, list[tuple[MovieCard, str]]]:
        with self.connect() as conn:
            event_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM favorite_events WHERE visitor_id = ? AND profile = ?",
                    (visitor_id, profile),
                ).fetchone()["c"]
            )
            rows = conn.execute(
                """
                SELECT m.*, f.created_at AS fav_created_at
                FROM favorites f
                JOIN movies m ON m.item_id = f.item_id
                WHERE f.visitor_id = ? AND f.profile = ?
                ORDER BY f.created_at DESC, f.item_id ASC
                """,
                (visitor_id, profile),
            ).fetchall()
            item_ids = [int(r["item_id"]) for r in rows]
            genres_map = self._fetch_genres_for_items(conn, item_ids)
            items = [
                (self._row_to_card(r, genres_map.get(int(r["item_id"]), [])), str(r["fav_created_at"]))
                for r in rows
            ]
            return event_count, items

    def set_favorite(self, visitor_id: str, profile: str, item_id: int, favorited: bool) -> bool:
        """Transactional idempotent favorite toggle. Returns True only if state changed."""
        now = utc_now_iso()
        with self.connect() as conn:
            with conn:
                if favorited:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO favorites (visitor_id, profile, item_id, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (visitor_id, profile, item_id, now),
                    )
                    if cur.rowcount > 0:
                        conn.execute(
                            """
                            INSERT INTO favorite_events (visitor_id, profile, item_id, event_type, occurred_at)
                            VALUES (?, ?, ?, 'favorite_add', ?)
                            """,
                            (visitor_id, profile, item_id, now),
                        )
                        return True
                    return False
                else:
                    cur = conn.execute(
                        "DELETE FROM favorites WHERE visitor_id = ? AND profile = ? AND item_id = ?",
                        (visitor_id, profile, item_id),
                    )
                    if cur.rowcount > 0:
                        conn.execute(
                            """
                            INSERT INTO favorite_events (visitor_id, profile, item_id, event_type, occurred_at)
                            VALUES (?, ?, ?, 'favorite_remove', ?)
                            """,
                            (visitor_id, profile, item_id, now),
                        )
                        return True
                    return False

    def list_favorite_events(self, visitor_id: str, profile: str) -> list[dict[str, object]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT visitor_id, profile, item_id, event_type, occurred_at
                FROM favorite_events
                WHERE visitor_id = ? AND profile = ?
                ORDER BY occurred_at ASC, event_id ASC
                """,
                (visitor_id, profile),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Manual viewing progress ---

    def save_watch(self, visitor_id: str, profile: str, item_id: int, progress: WatchInput) -> None:
        with self.connect() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            last = conn.execute(
                """SELECT watched_minutes, runtime_minutes FROM watch_records
                   WHERE visitor_id=? AND profile=? AND item_id=? ORDER BY record_id DESC LIMIT 1""",
                (visitor_id, profile, item_id),
            ).fetchone()
            minutes = (progress.watched_minutes, progress.runtime_minutes)
            if last and tuple(last) == minutes:
                return
            conn.execute(
                """INSERT INTO watch_records
                   (visitor_id, profile, item_id, watched_minutes, runtime_minutes, recorded_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (visitor_id, profile, item_id, *minutes, utc_now_iso()),
            )

    def watch_records(self, visitor_id: str, profile: str, item_id: Optional[int] = None) -> list[WatchRecord]:
        query = """SELECT w.item_id, m.title_zh, w.watched_minutes, w.runtime_minutes, w.recorded_at
                   FROM watch_records w JOIN movies m ON m.item_id = w.item_id
                   WHERE w.visitor_id=? AND w.profile=?"""
        params: list[str | int] = [visitor_id, profile]
        if item_id is not None:
            query += " AND w.item_id=?"
            params.append(item_id)
        query += " ORDER BY w.record_id DESC"
        if item_id is not None:
            query += " LIMIT 1"
        with self.connect() as conn:
            return [WatchRecord(**row) for row in conn.execute(query, params)]

    # --- Recent Views ---

    def record_view(self, visitor_id: str, profile: str, item_id: int) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO recent_views (visitor_id, profile, item_id, last_viewed_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(visitor_id, profile, item_id) DO UPDATE SET
                        last_viewed_at = excluded.last_viewed_at
                    """,
                    (visitor_id, profile, item_id, now),
                )

    def list_recent_views(self, visitor_id: str, profile: str, limit: int = 60) -> list[tuple[MovieCard, str]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT m.*, rv.last_viewed_at
                FROM recent_views rv
                JOIN movies m ON m.item_id = rv.item_id
                WHERE rv.visitor_id = ? AND rv.profile = ?
                ORDER BY rv.last_viewed_at DESC, rv.item_id ASC
                LIMIT ?
                """,
                (visitor_id, profile, limit),
            ).fetchall()
            item_ids = [int(r["item_id"]) for r in rows]
            genres_map = self._fetch_genres_for_items(conn, item_ids)
            return [
                (self._row_to_card(r, genres_map.get(int(r["item_id"]), [])), str(r["last_viewed_at"]))
                for r in rows
            ]

    def get_behavior_item_ids(self, visitor_id: str, profile: str) -> tuple[list[int], list[int]]:
        """Return (favorite_item_ids_desc, recent_view_item_ids_desc) for real-time linkage."""
        with self.connect() as conn:
            fav_rows = conn.execute(
                """
                SELECT item_id FROM favorites
                WHERE visitor_id = ? AND profile = ?
                ORDER BY created_at DESC, item_id ASC
                LIMIT 50
                """,
                (visitor_id, profile),
            ).fetchall()
            view_rows = conn.execute(
                """
                SELECT item_id FROM recent_views
                WHERE visitor_id = ? AND profile = ?
                ORDER BY last_viewed_at DESC, item_id ASC
                LIMIT 50
                """,
                (visitor_id, profile),
            ).fetchall()
            return [int(r["item_id"]) for r in fav_rows], [int(r["item_id"]) for r in view_rows]

    def reset_profile_state(self, visitor_id: str, profile: str) -> None:
        """Clear preferences, favorites, events, views, and manual watch records for one (visitor, profile)."""
        with self.connect() as conn:
            with conn:
                for table in (
                    "visitor_preferences",
                    "favorites",
                    "favorite_events",
                    "recent_views",
                    "watch_records",
                ):
                    conn.execute(
                        f"DELETE FROM {table} WHERE visitor_id = ? AND profile = ?",
                        (visitor_id, profile),
                    )
