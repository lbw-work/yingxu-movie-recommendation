"""Load full KION movie catalog, Chinese synopses, model scores, and optional artifacts."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from models.logistic.predict import load_model

from .config import Settings


# (genre_id, label_zh, is_preference_option, raw_kion_or_zh_aliases)
GENRE_DEFINITIONS: tuple[tuple[str, str, bool, tuple[str, ...]], ...] = (
    ("action", "动作", True, ("action", "militants", "动作")),
    ("sci-fi", "科幻", True, ("science fiction", "fiction", "sci-fi", "科幻")),
    (
        "animation",
        "动画",
        True,
        ("animation", "cartoons", "cartoon", "anime", "western cartoons", "russian cartoons", "动画"),
    ),
    ("fantasy", "奇幻", True, ("fantasy", "fairy tales", "奇幻")),
    ("comedy", "喜剧", True, ("comedy", "comedies", "喜剧")),
    ("drama", "剧情", True, ("drama", "dramas", "剧情")),
    ("mystery", "悬疑", True, ("detective", "detectives", "mystery", "悬疑")),
    ("thriller", "惊悚", True, ("thriller", "thrillers", "惊悚")),
    ("adventure", "冒险", False, ("adventure", "adventures", "冒险")),
    ("family", "家庭", False, ("family", "for children", "children", "children's", "家庭", "儿童")),
    ("crime", "犯罪", False, ("crime", "犯罪")),
    ("romance", "爱情", False, ("romance", "melodrama", "melodramas", "爱情")),
    ("documentary", "纪录片", False, ("documentary", "documentaries", "纪录片")),
    ("horror", "恐怖", False, ("horror", "恐怖")),
    ("history", "历史", False, ("historical", "history", "历史")),
    ("biography", "传记", False, ("biography", "传记")),
    ("war", "战争", False, ("military", "war", "战争")),
    ("music", "音乐", False, ("musical", "musicals", "music", "concert", "音乐", "歌舞")),
    ("western", "西部", False, ("western", "西部")),
    ("sport", "运动", False, ("sport", "sports", "fitness", "football", "运动")),
    ("short", "短片", False, ("short", "short films", "短片")),
    ("other", "其他", False, ("other", "其他")),
)

GENRE_BY_ID: dict[str, tuple[str, str, bool, int]] = {
    gid: (gid, label_zh, is_pref, idx)
    for idx, (gid, label_zh, is_pref, _aliases) in enumerate(GENRE_DEFINITIONS)
}

ALIAS_TO_GENRE_ID: dict[str, str] = {
    alias.lower(): gid
    for gid, _label_zh, _is_pref, aliases in GENRE_DEFINITIONS
    for alias in aliases
}

LABEL_ZH_TO_GENRE_ID: dict[str, str] = {
    label_zh: gid for gid, label_zh, _is_pref, _aliases in GENRE_DEFINITIONS
}

COLD_START_TAG_ORDER: tuple[str, ...] = (
    "action",
    "sci-fi",
    "animation",
    "fantasy",
    "comedy",
    "drama",
    "mystery",
    "thriller",
)

HERO_FILES: dict[int, str] = {
    12841: "/assets/hero-12841.jpg",
    4718: "/assets/hero-4718.jpg",
    16166: "/assets/hero-16166.jpg",
}

FEATURED_ITEM_IDS: tuple[int, ...] = (12841, 4718, 16166)


@dataclass
class CatalogMovieRecord:
    item_id: int
    tmdb_id: Optional[int]
    imdb_id: Optional[str]
    title_zh: str
    title_en: str
    title_original: str
    release_year: Optional[int]
    synopsis_zh: str
    synopsis_en: str
    poster_path: str
    has_poster: bool
    hero_path: Optional[str]
    watch_count: int
    historical_completion_rate: Optional[float]
    is_pilot40: bool
    genre_ids: list[str]
    runtime_minutes: Optional[int] = None


@dataclass
class DemoProfileRecord:
    id: str
    label: str
    genre_id: Optional[str]
    genre_label_zh: Optional[str]
    completed_count: int
    genre_completed_count: int
    history: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ColdStartRankerArtifact:
    config: tuple[float, float, float]
    # item_id -> (lift[8], exposure[8], rate[8])
    rows: dict[int, tuple[list[float], list[float], list[float]]]
    model_version: str = "recsys-night-20261208-eight-tags"


@dataclass
class ClusteringArtifact:
    model_version: str
    k: Optional[int]
    silhouette: Optional[float]
    clusters: dict[int, dict[str, Any]]
    recommendations: dict[int, dict[str, Any]]


@dataclass
class LoadedCatalogBundle:
    movies: list[CatalogMovieRecord]
    movies_by_id: dict[int, CatalogMovieRecord]
    pilot40_ids: list[int]
    poster_dir: Path
    model_version: Optional[str]
    as_of: str
    # profile_id -> {item_id: completion_probability}
    logistic_scores: dict[str, dict[int, float]]
    logistic_model: Optional[dict[str, Any]]
    evaluation: dict[str, Any]
    splits: dict[str, Any]
    all_watch_rows: int
    demo_profiles: dict[str, DemoProfileRecord]
    profile_order: list[str]
    cold_start_ranker: Optional[ColdStartRankerArtifact]
    clustering: Optional[ClusteringArtifact]
    rl_artifact_dir: Optional[Path]
    rl_model_version: Optional[str]
    rl_environment_version: Optional[str]
    rl_evaluation: dict[str, Any]
    # item_id -> 101-bin watched_pct histogram for fallback Q-learning simulation
    watch_histograms: dict[int, list[int]]


def _sha256_variants(path: Path) -> set[str]:
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return {
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(lf).hexdigest(),
    }


def _parse_web_catalog_js(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    raw = path.read_text(encoding="utf-8").strip()
    prefix = "window.yingxuFullCatalog = "
    if not raw.startswith(prefix):
        return None
    payload = raw[len(prefix) :].rstrip(";\r\n ")
    return json.loads(payload)


def _normalize_genres(raw_tags: list[str], primary_raw: Optional[str]) -> list[str]:
    ordered: list[str] = []
    if primary_raw:
        gid = ALIAS_TO_GENRE_ID.get(primary_raw.strip().lower())
        if gid:
            ordered.append(gid)
    for tag in raw_tags:
        if not tag:
            continue
        gid = ALIAS_TO_GENRE_ID.get(tag.strip().lower())
        if gid and gid not in ordered:
            ordered.append(gid)
    if not ordered:
        ordered.append("other")
    return ordered


def _load_cold_start_ranker(path: Path) -> Optional[ColdStartRankerArtifact]:
    if not path.is_file():
        return None
    z = np.load(path)
    config = tuple(float(x) for x in z["config"].tolist())
    ids = z["ids"].tolist()
    lift = z["lift"]
    exposure = z["exposure"]
    rate = z["rate"]
    rows: dict[int, tuple[list[float], list[float], list[float]]] = {}
    for j, item_id in enumerate(ids):
        rows[int(item_id)] = (
            lift[:, j].astype(float).tolist(),
            exposure[:, j].astype(float).tolist(),
            rate[:, j].astype(float).tolist(),
        )
    return ColdStartRankerArtifact(config=(config[0], config[1], config[2]), rows=rows)


def _load_clustering(path: Path, pilot_movies_json: Path, full_movies_json: Path) -> Optional[ClusteringArtifact]:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    expected_sha = payload.get("catalog_sha256")
    valid_hashes: set[str] = set()
    for p in (pilot_movies_json, full_movies_json):
        if p.is_file():
            valid_hashes.update(_sha256_variants(p))
    if expected_sha and valid_hashes and expected_sha not in valid_hashes:
        return None
    clusters = {int(c["cluster_id"]): c for c in payload.get("clusters", [])}
    recs = {int(k): v for k, v in payload.get("recommendations", {}).items()}
    return ClusteringArtifact(
        model_version=str(payload.get("model_version") or "tfidf-kmeans"),
        k=int(payload["k"]) if payload.get("k") is not None else None,
        silhouette=float(payload["silhouette"]) if payload.get("silhouette") is not None else None,
        clusters=clusters,
        recommendations=recs,
    )


def _load_watch_histograms(train_parquet: Path, pilot_ids: list[int]) -> dict[int, list[int]]:
    histograms: dict[int, list[int]] = {}
    if train_parquet.is_file():
        df = pd.read_parquet(train_parquet, columns=["item_id", "watched_pct"])
        if pilot_ids:
            df = df[df["item_id"].isin(pilot_ids)]
        for item_id, group in df.groupby("item_id"):
            pcts = np.clip(np.rint(group["watched_pct"].to_numpy(dtype=float)), 0, 100).astype(int)
            counts = np.bincount(pcts, minlength=101).tolist()
            histograms[int(item_id)] = counts
    return histograms


def load_catalog_bundle(settings: Settings) -> LoadedCatalogBundle:
    pilot_movies_path = settings.pilot_data_dir / "movies.json"
    pilot_rows = json.loads(pilot_movies_path.read_text(encoding="utf-8")) if pilot_movies_path.is_file() else []
    pilot_by_id = {int(r["item_id"]): r for r in pilot_rows}
    pilot40_ids = [int(r["item_id"]) for r in pilot_rows]

    full_movies_path = settings.full_catalog_dir / "movies_with_posters.json"
    use_full = settings.use_full_catalog and full_movies_path.is_file()

    web_catalog = None
    if use_full:
        web_catalog = _parse_web_catalog_js(settings.full_catalog_dir / "web_catalog.js")

    web_movies_by_id: dict[int, dict[str, Any]] = {}
    if web_catalog:
        web_movies_by_id = {int(m["id"]): m for m in web_catalog.get("movies", [])}

    synopses_zh_path = settings.full_catalog_dir / "synopses_zh.json"
    synopses_zh = (
        json.loads(synopses_zh_path.read_text(encoding="utf-8")).get("items", {})
        if use_full and synopses_zh_path.is_file()
        else {}
    )

    movies: list[CatalogMovieRecord] = []
    if use_full:
        runtime_path = settings.pilot_data_dir / "tmdb_runtime_minutes.json"
        runtimes = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.is_file() else {}
        poster_dir = settings.full_catalog_dir / "posters"
        raw_catalog = json.loads(full_movies_path.read_text(encoding="utf-8"))
        for row in raw_catalog:
            item_id = int(row["item_id"])
            pilot = pilot_by_id.get(item_id)
            web_row = web_movies_by_id.get(item_id)

            title_en = str(row.get("kion_title_en") or row.get("original_title") or f"Film {item_id}")
            title_original = str(row.get("original_title") or title_en)
            title_zh = str(
                (pilot.get("title_zh") if pilot else None)
                or (web_row.get("title") if web_row else None)
                or row.get("title_zh")
                or title_en
            )

            translated = synopses_zh.get(str(item_id))
            synopsis_en = str(row.get("synopsis_kion_en") or "")
            synopsis_zh = str(
                (pilot.get("synopsis_zh") if pilot else None)
                or (web_row.get("synopsis") if web_row else None)
                or (translated.get("text") if translated else None)
                or row.get("synopsis_zh")
                or synopsis_en
            )

            raw_tags: list[str] = []
            if web_row and web_row.get("tags"):
                raw_tags.extend(web_row["tags"])
            raw_tags.extend(row.get("kion_genres_en") or [])
            primary_raw = (web_row.get("genre") if web_row else None) or row.get("audit_primary_genre_en")
            genre_ids = _normalize_genres(raw_tags, primary_raw)

            poster_rel = str(row.get("poster_path") or "posters/unavailable.svg")
            poster_filename = Path(poster_rel).name
            has_poster = row.get("poster_status") == "local_poster"

            watch_count = int(web_row.get("count", 0)) if web_row else 0
            hist_rate = web_row.get("historicalRate") if web_row else None
            if hist_rate is not None:
                hist_rate = float(hist_rate)

            tmdb_id = int(row["tmdb_id"]) if row.get("tmdb_id") is not None else None
            imdb_id = str(row["imdb_id"]) if row.get("imdb_id") else None
            release_year = int(row["release_year"]) if row.get("release_year") is not None else None

            movies.append(
                CatalogMovieRecord(
                    item_id=item_id,
                    tmdb_id=tmdb_id,
                    runtime_minutes=runtimes.get(str(tmdb_id)),
                    imdb_id=imdb_id,
                    title_zh=title_zh,
                    title_en=title_en,
                    title_original=title_original,
                    release_year=release_year,
                    synopsis_zh=synopsis_zh,
                    synopsis_en=synopsis_en,
                    poster_path=poster_filename,
                    has_poster=has_poster,
                    hero_path=HERO_FILES.get(item_id),
                    watch_count=watch_count,
                    historical_completion_rate=hist_rate,
                    is_pilot40=item_id in pilot_by_id,
                    genre_ids=genre_ids,
                )
            )
    else:
        poster_dir = settings.pilot_data_dir / "posters"
        for row in pilot_rows:
            item_id = int(row["item_id"])
            genre_ids = _normalize_genres(
                list(row.get("kion_genres_en") or []),
                row.get("audit_primary_genre_en"),
            )
            poster_filename = Path(str(row.get("poster_path") or f"{item_id}.jpg")).name
            movies.append(
                CatalogMovieRecord(
                    item_id=item_id,
                    tmdb_id=int(row["tmdb_id"]) if row.get("tmdb_id") is not None else None,
                    imdb_id=str(row["imdb_id"]) if row.get("imdb_id") else None,
                    title_zh=str(row.get("title_zh") or row.get("tmdb_title") or f"影片 {item_id}"),
                    title_en=str(row.get("tmdb_title") or row.get("original_title") or ""),
                    title_original=str(row.get("original_title") or ""),
                    release_year=int(row["release_year"]) if row.get("release_year") is not None else None,
                    synopsis_zh=str(row.get("synopsis_zh") or ""),
                    synopsis_en=str(row.get("synopsis_kion_en") or ""),
                    poster_path=poster_filename,
                    has_poster=True,
                    hero_path=HERO_FILES.get(item_id),
                    watch_count=0,
                    historical_completion_rate=None,
                    is_pilot40=True,
                    genre_ids=genre_ids,
                )
            )

    # Compute pilot watch counts/rates from train.parquet if missing (fallback mode)
    pilot_train_parquet = settings.pilot_data_dir / "splits" / "train.parquet"
    watch_histograms = _load_watch_histograms(pilot_train_parquet, pilot40_ids)
    if not use_full and watch_histograms:
        for m in movies:
            hist = watch_histograms.get(m.item_id)
            if hist:
                total = sum(hist)
                completed = sum(hist[80:])
                m.watch_count = total
                m.historical_completion_rate = (completed / total) if total > 0 else None

    movies_by_id = {m.item_id: m for m in movies}

    # Profiles
    demo_profiles: dict[str, DemoProfileRecord] = {
        "new": DemoProfileRecord(
            id="new",
            label="新用户",
            genre_id=None,
            genre_label_zh=None,
            completed_count=0,
            genre_completed_count=0,
            history=[],
        )
    }
    profile_order: list[str] = ["new"]

    if web_catalog and web_catalog.get("demoProfiles"):
        for dp in web_catalog["demoProfiles"]:
            pid = str(dp["id"])
            g_zh = dp.get("genre")
            g_id = LABEL_ZH_TO_GENRE_ID.get(g_zh) if g_zh else None
            demo_profiles[pid] = DemoProfileRecord(
                id=pid,
                label=str(dp["label"]),
                genre_id=g_id,
                genre_label_zh=g_zh,
                completed_count=int(dp.get("completedCount", 0)),
                genre_completed_count=int(dp.get("genreCompletedCount", 0)),
                history=[
                    {
                        "item_id": int(h["id"]),
                        "last_watch_dt": str(h["day"]),
                        "watched_pct": float(h["pct"]),
                        "total_dur": int(h["seconds"]),
                    }
                    for h in dp.get("history", [])
                    if int(h["id"]) in movies_by_id
                ],
            )
            profile_order.append(pid)
    else:
        demo_profiles["history"] = DemoProfileRecord(
            id="history",
            label="历史画像账号",
            genre_id="sci-fi",
            genre_label_zh="科幻",
            completed_count=0,
            genre_completed_count=0,
            history=[],
        )
        profile_order.append("history")

    # Splits metadata
    split_counts_path = (
        settings.full_catalog_dir / "split_counts.json"
        if use_full and (settings.full_catalog_dir / "split_counts.json").is_file()
        else settings.pilot_data_dir / "split_counts.json"
    )
    split_counts = (
        json.loads(split_counts_path.read_text(encoding="utf-8"))
        if split_counts_path.is_file()
        else {}
    )
    splits = split_counts.get("splits", {})
    all_watch_rows = int(split_counts.get("all", {}).get("rows", 0))

    # Model artifacts (respecting enable_models flag for clean fallback testing)
    logistic_scores: dict[str, dict[int, float]] = {}
    logistic_model = None
    model_version: Optional[str] = None
    as_of = "2021-08-07"
    evaluation: dict[str, Any] = {}
    cold_start_ranker: Optional[ColdStartRankerArtifact] = None
    clustering: Optional[ClusteringArtifact] = None
    rl_artifact_dir: Optional[Path] = None
    rl_model_version: Optional[str] = None
    rl_environment_version: Optional[str] = None
    rl_evaluation: dict[str, Any] = {}

    if settings.enable_models:
        if web_catalog and web_catalog.get("model"):
            model_obj = web_catalog["model"]
            as_of = str(model_obj.get("as_of") or as_of)
            model_version = model_obj.get("metadata", {}).get("model_version")
            evaluation = model_obj.get("evaluation") or {}
            for pid, prof_data in model_obj.get("profiles", {}).items():
                logistic_scores[pid] = {
                    int(row["item_id"]): float(row["completion_probability"])
                    for row in prof_data.get("items", [])
                }
            # Allow legacy "history" alias to map to "history-scifi" if requested
            if "history" not in logistic_scores and "history-scifi" in logistic_scores:
                logistic_scores["history"] = logistic_scores["history-scifi"]

            if settings.logistic_model_path.is_file():
                logistic_model = load_model(
                    settings.logistic_model_path, catalog_path=settings.full_catalog_dir / "movies.json"
                )
                if logistic_model["metadata"]["model_version"] != model_version:
                    raise ValueError("Live and precomputed logistic model versions differ.")

        cold_start_ranker = _load_cold_start_ranker(settings.cold_start_ranker_path)
        clustering = _load_clustering(
            settings.clustering_results_path,
            pilot_movies_path,
            full_movies_path,
        )
        rl_dir = settings.rl_artifact_dir
        if (
            rl_dir.is_dir()
            and (rl_dir / "environment.json").is_file()
            and (rl_dir / "environment.npz").is_file()
            and (rl_dir / "q_table.json").is_file()
        ):
            try:
                from reinforcement.service import load_artifacts

                rl_art = load_artifacts(rl_dir)
                if rl_art.qtable is not None:
                    rl_artifact_dir = rl_dir
                    rl_model_version = str(rl_art.qtable.version)
                    rl_environment_version = str(
                        rl_art.metadata.get("environment_version", "kion-session-v2")
                    )
                    metrics_path = rl_dir / "metrics.json"
                    if metrics_path.is_file():
                        raw_rl_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                        scenarios = raw_rl_metrics.get("metrics", {}).get("scenarios", {})
                        compact_scenarios = {}
                        for sc_name, sc_val in scenarios.items():
                            policies = sc_val.get("policies", {})
                            compact_scenarios[sc_name] = {
                                pol: {
                                    "mean": round(float(p["mean"]), 4),
                                    "mean_watched_pct": round(float(p["mean_watched_pct"]), 2),
                                    "completion_rate": round(float(p["completion_rate"]), 4),
                                }
                                for pol, p in policies.items()
                                if pol in {"q_policy", "popularity", "greedy", "completion"}
                            }
                        rl_evaluation = {
                            "n_episodes": raw_rl_metrics.get("metrics", {}).get("n_episodes", 5000),
                            "main_seed": raw_rl_metrics.get("main_seed", 7),
                            "training": raw_rl_metrics.get("training", {}),
                            "scenarios": compact_scenarios,
                        }
            except Exception:
                rl_artifact_dir = None

    return LoadedCatalogBundle(
        movies=movies,
        movies_by_id=movies_by_id,
        pilot40_ids=pilot40_ids,
        poster_dir=poster_dir,
        model_version=model_version,
        as_of=as_of,
        logistic_scores=logistic_scores,
        logistic_model=logistic_model,
        evaluation=evaluation,
        splits=splits,
        all_watch_rows=all_watch_rows,
        demo_profiles=demo_profiles,
        profile_order=profile_order,
        cold_start_ranker=cold_start_ranker,
        clustering=clustering,
        rl_artifact_dir=rl_artifact_dir,
        rl_model_version=rl_model_version,
        rl_environment_version=rl_environment_version,
        rl_evaluation=rl_evaluation,
        watch_histograms=watch_histograms,
    )
