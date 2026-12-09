"""Build the offline site's full catalog and fixed-profile model scores."""
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from models.logistic.export_demo import export_predictions, read_dataset
from models.logistic.predict import load_model


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/kion_all_films"
MODEL = ROOT / "artifacts/logistic-all-films-calibrated"
AS_OF = "2021-08-07"

# Fixed KION history fixtures chosen for visibly different viewing habits in the demo.
DEMO_VIEWERS = (
    ("history-scifi", "科幻", 514154),
    ("history-animation", "动画", 337782),
    ("history-action", "动作", 451332),
    ("history-comedy", "喜剧", 24985),
    ("history-drama", "剧情", 684400),
)

GENRES = {
    "动作": "action|militants", "科幻": "science fiction|fiction|sci-fi",
    "动画": "animation|cartoons|cartoon|anime|western cartoons|russian cartoons",
    "奇幻": "fantasy|fairy tales", "喜剧": "comedy|comedies", "剧情": "drama|dramas",
    "悬疑": "detective|detectives|mystery", "惊悚": "thriller|thrillers",
    "冒险": "adventure|adventures", "家庭": "family|for children|children|children's",
    "犯罪": "crime", "爱情": "romance|melodrama|melodramas", "纪录片": "documentary|documentaries",
    "恐怖": "horror", "历史": "historical|history", "传记": "biography",
    "战争": "military|war", "音乐": "musical|musicals|music|concert", "西部": "western",
    "运动": "sport|sports|fitness|football", "短片": "short|short films",
}
GENRE_LABEL = {name: label for label, names in GENRES.items() for name in names.split("|")}
POSTER_PATH = re.compile(r"posters/(?:[0-9]+-[A-Za-z0-9]+\.(?:jpg|png|webp)|unavailable\.svg)\Z", re.I)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_demo_viewers(bundle):
    users = [user_id for _, _, user_id in DEMO_VIEWERS]
    viewing = pd.read_parquet(
        DATA / "splits/test_history.parquet",
        columns=["user_id", "item_id", "last_watch_dt", "watched_pct", "total_dur"],
        filters=[("user_id", "in", users)],
    ).sort_values(["last_watch_dt", "item_id"], ascending=[False, True])
    primary_genres = bundle["catalog"]["primary_genre"].map(GENRE_LABEL)
    viewers = []
    for key, genre, user_id in DEMO_VIEWERS:
        history = viewing.loc[viewing["user_id"].eq(user_id)]
        completed = history.loc[history["watched_pct"].ge(80)]
        genre_count = int(completed["item_id"].map(primary_genres).eq(genre).sum())
        if (history.empty or history["last_watch_dt"].max().isoformat() >= AS_OF
                or genre_count < 3 or genre_count * 2 <= len(completed)):
            raise ValueError(f"History for {key} no longer matches the demo profile.")
        viewers.append({
            "id": key, "label": f"{genre}爱好者", "genre": genre,
            "genreCompletedCount": genre_count, "completedCount": len(completed),
            "history": [
                {"id": row.item_id, "day": row.last_watch_dt.isoformat(),
                 "pct": row.watched_pct, "seconds": row.total_dur}
                for row in history.itertuples(index=False)
            ],
        })
    return viewers


def main():
    demo = read_dataset((ROOT / "frontend/demo.html").read_text(encoding="utf-8"))
    base_catalog = read_json(DATA / "movies.json")
    enriched = read_json(DATA / "movies_with_posters.json")
    translated_path = DATA / "synopses_zh.json"
    translated = read_json(translated_path)["items"] if translated_path.exists() else {}
    if len(base_catalog) != len(enriched) or any(
        row != {key: asset.get(key) for key in row} for row, asset in zip(base_catalog, enriched)
    ):
        raise ValueError("The display catalog must have the same movies and original fields as the model catalog.")
    bundle = load_model(MODEL / "model.joblib", catalog_path=DATA / "movies.json")
    viewers = read_demo_viewers(bundle)
    results = export_predictions(
        bundle, {"movies": [{"id": row["item_id"]} for row in enriched]}, AS_OF,
        read_json(MODEL / "metrics.json"),
        profile_histories={viewer["id"]: viewer["history"] for viewer in viewers},
    )
    stats = {row["item_id"]: row for row in results["profiles"]["new"]["items"]}
    pilot = {row["id"]: row for row in demo["movies"]}
    movies = []
    for row in enriched:
        item_id = row["item_id"]
        translation = translated.get(str(item_id))
        if translated and (not translation or translation["source_sha256"] !=
                           hashlib.sha256(row["synopsis_kion_en"].encode()).hexdigest()):
            raise ValueError(f"Chinese introduction missing or outdated for item {item_id}; run translate_synopses.py first.")
        synopsis_zh = row.get("synopsis_zh") or (translation["text"] if translation else None)
        original = row["original_title"] or ""
        english = row["kion_title_en"] or original
        display = pilot.get(item_id, {})
        tags = list(dict.fromkeys([*display.get("tags", []), *(
            GENRE_LABEL[tag] for tag in row["kion_genres_en"] if tag in GENRE_LABEL
        )]))
        movie_stats = stats[item_id]
        poster = row["poster_path"]
        if not POSTER_PATH.fullmatch(poster) or not (DATA / poster).is_file():
            raise ValueError(f"No local poster or placeholder for item {item_id}")
        movies.append({
            "id": item_id,
            "title": row.get("title_zh") or english or f"影片 {item_id}",
            "titleEn": english,
            "titleOriginal": original,
            "year": row["release_year"],
            "genre": display.get("genre") or GENRE_LABEL.get(row["audit_primary_genre_en"]) or (tags[0] if tags else "其他"),
            "tags": tags or ["其他"],
            "synopsis": synopsis_zh or row["synopsis_kion_en"],
            "poster": poster,
            "hasPoster": row["poster_status"] == "local_poster",
            "link": f"https://www.themoviedb.org/movie/{int(row['tmdb_id'])}" if row["tmdb_id"] else "",
            "count": movie_stats["watch_count"],
            "historicalRate": movie_stats["historical_completion_rate"] if movie_stats["watch_count"] else None,
        })
    for prediction in results["profiles"].values():
        prediction["items"] = [
            {"item_id": row["item_id"], "completion_probability": row["completion_probability"]}
            for row in prediction["items"]
        ]
    payload = json.dumps({
        "movies": movies,
        "model": results,
        "demoProfiles": viewers,
        "genres": list(GENRES) + ["其他"],
        "splits": read_json(DATA / "split_counts.json")["splits"],
    }, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    output = DATA / "web_catalog.js"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(f"window.yingxuFullCatalog = {payload};\n", encoding="utf-8")
    temporary.replace(output)
    print(f"{output.relative_to(ROOT)}: {len(movies):,} movies, "
          f"{len(viewers)} historical profiles and one new user")


if __name__ == "__main__":
    main()
