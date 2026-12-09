"""Point-in-time features shared by training, evaluation, and serving."""
import json

import numpy as np
import pandas as pd

WATCH_COLUMNS = ["user_id", "item_id", "last_watch_dt", "watched_pct"]
GENRE = "primary_genre"
FILM_FEATURES = ["release_year", GENRE, "item_log_count", "item_completion_rate"]
USER_FEATURES = [
    "has_history", "user_log_count", "user_mean_ratio",
    "genre_log_count", "genre_mean_ratio", "genre_completion_rate",
]


def load_catalog(path):
    records = json.loads(path.read_text())
    catalog = pd.DataFrame.from_records(records)[["item_id", "release_year", "audit_primary_genre_en"]]
    return catalog.rename(columns={"audit_primary_genre_en": GENRE}).set_index("item_id", verify_integrity=True)


def watch_events(rows, catalog):
    """Normalize raw viewing history; product clicks never enter this function."""
    events = rows[WATCH_COLUMNS].copy()
    events["last_watch_dt"] = pd.to_datetime(events["last_watch_dt"]).dt.normalize()
    events["watch_ratio"] = pd.to_numeric(events["watched_pct"]) / 100
    if not events["watch_ratio"].between(0, 1).all() or events["last_watch_dt"].isna().any():
        raise ValueError("Viewing rows must have a date and watched_pct from 0 to 100.")
    events["completed"] = events["watch_ratio"].ge(0.8).astype(int)
    events[GENRE] = events["item_id"].map(catalog[GENRE])
    if events[GENRE].isna().any():
        raise ValueError("Viewing rows contain an item_id absent from the movie catalog.")
    return events


def summarize(events, keys, prefix, *, before_day=False):
    """With before_day=True every row for a date sees the same prior totals."""
    date = "last_watch_dt"
    group_keys = [*keys, date] if before_day else keys
    stats = events.groupby(group_keys, sort=True).agg(
        count=("item_id", "size"),
        hits=("completed", "sum"),
        ratio_sum=("watch_ratio", "sum"),
    )
    if before_day:
        stats = stats.groupby(level=keys, sort=False).cumsum() - stats
    return stats.add_prefix(f"{prefix}_").reset_index()


def item_statistics(events, *, before_day=False):
    return summarize(events, ["item_id"], "item", before_day=before_day).drop(columns="item_ratio_sum")


def user_statistics(events, *, before_day=False):
    users = summarize(events, ["user_id"], "user", before_day=before_day).drop(columns="user_hits")
    genres = summarize(events, ["user_id", GENRE], "genre", before_day=before_day)
    return users, genres


def make_features(rows, catalog, item_stats, profiles):
    frame = rows[["user_id", "item_id", "last_watch_dt"]].reset_index(drop=True)
    frame = frame.join(catalog, on="item_id", validate="many_to_one")
    if frame[GENRE].isna().any():
        raise ValueError("Candidate item_id absent from the movie catalog.")
    users, genres = profiles
    for stats, keys in [
        (item_stats, ["item_id"]),
        (users, ["user_id"]),
        (genres, ["user_id", GENRE]),
    ]:
        if "last_watch_dt" in stats.columns:
            keys = [*keys, "last_watch_dt"]
        frame = frame.merge(stats, on=keys, how="left", sort=False, validate="many_to_one")

    item_count = frame["item_count"].fillna(0)
    item_hits = frame["item_hits"].fillna(0)
    user_count = frame["user_count"].fillna(0)
    genre_count = frame["genre_count"].fillna(0)
    frame["item_log_count"] = np.log1p(item_count)
    # Use a fixed neutral prior (20 pseudo-observations) even on the first day.
    frame["item_completion_rate"] = (item_hits + 10) / (item_count + 20)
    frame["has_history"] = user_count.gt(0).astype(int)
    frame["user_log_count"] = np.log1p(user_count)
    frame["genre_log_count"] = np.log1p(genre_count)
    frame["user_mean_ratio"] = frame["user_ratio_sum"] / user_count.replace(0, np.nan)
    frame["genre_mean_ratio"] = frame["genre_ratio_sum"] / genre_count.replace(0, np.nan)
    frame["genre_completion_rate"] = frame["genre_hits"] / genre_count.replace(0, np.nan)
    return frame[FILM_FEATURES + USER_FEATURES]
