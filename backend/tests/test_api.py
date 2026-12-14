"""End-to-end tests for the Yingxu 11,713-film FastAPI + SQLite backend."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import pytest

from backend.app.config import REPO_ROOT, Settings
from backend.app.main import create_app


@pytest.fixture(scope="module")
def full_client(tmp_path_factory):
    db_path = tmp_path_factory.mktemp("db_full") / "test_full.sqlite3"
    settings = Settings(db_path=db_path)
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, db_path


@pytest.fixture()
def fallback_client(tmp_path):
    db_path = tmp_path / "test_fallback.sqlite3"
    settings = Settings(
        db_path=db_path,
        enable_models=False,
        use_full_catalog=False,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


def test_static_frontend_and_assets_served(full_client):
    client, _ = full_client
    r = client.get("/")
    assert r.status_code == 200
    assert "映序" in r.text
    assert client.get("/app/main.js").status_code == 200
    assert client.get("/app/styles.css").status_code == 200
    assert client.get("/assets/hero-12841.jpg").status_code == 200


def test_full_catalog_loaded_and_searchable(full_client):
    client, _ = full_client
    genres_res = client.get("/api/v1/genres")
    assert genres_res.status_code == 200
    genres = genres_res.json()["items"]
    assert len(genres) >= 20
    assert sum(1 for g in genres if g["is_preference_option"]) == 8

    movies_res = client.get("/api/v1/movies", params={"limit": 24, "offset": 0, "sort": "hot"})
    assert movies_res.status_code == 200
    payload = movies_res.json()
    assert payload["total"] == 11713
    assert len(payload["items"]) == 24
    # First poster should be reachable
    poster_url = payload["items"][0]["poster_url"]
    assert poster_url.startswith("/posters/")
    assert client.get(poster_url).status_code == 200

    # Search by KION item_id
    by_id = client.get("/api/v1/movies", params={"q": "2320"}).json()
    assert any(m["item_id"] == 2320 for m in by_id["items"])

    # Search by Chinese title
    by_zh = client.get("/api/v1/movies", params={"q": "降临"}).json()
    assert any(m["item_id"] == 2320 for m in by_zh["items"])

    # Invalid genre filter -> 422 unified error
    bad = client.get("/api/v1/movies", params={"genre_id": "nonexistent_genre"})
    assert bad.status_code == 422
    assert bad.json()["code"] == "invalid_genre_id"


def test_session_cookie_hashing_and_auth_guards(full_client):
    client, db_path = full_client

    # Without session cookie -> 401
    unauth = client.get("/api/v1/favorites")
    assert unauth.status_code == 401
    assert unauth.json()["code"] == "session_required"

    # Cross-origin write -> 403
    cross = client.post("/api/v1/session", headers={"Origin": "https://evil.example"})
    assert cross.status_code == 403
    assert cross.json()["code"] == "cross_origin_forbidden"

    # Establish session
    s1 = client.post("/api/v1/session")
    assert s1.status_code == 200
    body1 = s1.json()
    assert body1["default_profile"] == "new"
    assert len(body1["profiles"]) == 6
    assert len(body1["featured_movies"]) == 3
    cookie_header = s1.headers.get("set-cookie", "")
    assert "httponly" in cookie_header.lower()
    assert "samesite=lax" in cookie_header.lower()

    # Reuse session on second call
    s2 = client.post("/api/v1/session")
    assert s2.status_code == 200
    assert s2.json()["visitor_id"] == body1["visitor_id"]

    # Verify raw token is NOT stored in SQLite (only 64-char SHA-256 hash)
    raw_token = client.cookies.get("yingxu_session")
    assert raw_token
    expected_hash = hashlib.sha256(raw_token.encode()).hexdigest()
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT session_token_hash FROM visitors WHERE visitor_id = ?",
        (body1["visitor_id"],),
    ).fetchone()
    conn.close()
    assert row is not None
    assert row[0] == expected_hash
    assert row[0] != raw_token


def test_favorites_idempotency_events_csv_and_profile_isolation(full_client):
    client, _ = full_client
    s = client.post("/api/v1/session")
    visitor_id = s.json()["visitor_id"]

    # Missing movie -> 404
    assert client.put("/api/v1/favorites/99999999").status_code == 404

    # Add same movie twice under 'new' -> only 1 event recorded
    assert client.put("/api/v1/favorites/2320", params={"profile": "new"}).status_code == 204
    assert client.put("/api/v1/favorites/2320", params={"profile": "new"}).status_code == 204
    fav_new = client.get("/api/v1/favorites", params={"profile": "new"}).json()
    assert [r["movie"]["item_id"] for r in fav_new["items"]] == [2320]
    assert fav_new["event_count"] == 1

    # Profile isolation: 'history-scifi' has 0 favorites and 0 events
    fav_scifi = client.get("/api/v1/favorites", params={"profile": "history-scifi"}).json()
    assert fav_scifi["items"] == []
    assert fav_scifi["event_count"] == 0

    # Add different movie to 'history-scifi'
    assert client.put("/api/v1/favorites/12841", params={"profile": "history-scifi"}).status_code == 204
    assert [r["movie"]["item_id"] for r in client.get("/api/v1/favorites", params={"profile": "history-scifi"}).json()["items"]] == [12841]

    # Remove twice under 'new' -> adds only 1 favorite_remove event
    assert client.delete("/api/v1/favorites/2320", params={"profile": "new"}).status_code == 204
    assert client.delete("/api/v1/favorites/2320", params={"profile": "new"}).status_code == 204
    fav_new_after = client.get("/api/v1/favorites", params={"profile": "new"}).json()
    assert fav_new_after["items"] == []
    assert fav_new_after["event_count"] == 2

    # Export CSV for 'new'
    csv_res = client.get("/api/v1/favorites/events.csv", params={"profile": "new"})
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.headers["content-type"]
    rows = list(csv.reader(io.StringIO(csv_res.text)))
    assert rows[0] == ["visitor_id", "profile", "item_id", "event_type", "occurred_at"]
    assert len(rows) == 3
    assert rows[1][0] == visitor_id and rows[1][1] == "new" and rows[1][2] == "2320" and rows[1][3] == "favorite_add"
    assert rows[2][0] == visitor_id and rows[2][1] == "new" and rows[2][2] == "2320" and rows[2][3] == "favorite_remove"


def test_preferences_and_history_isolation(full_client):
    client, _ = full_client
    client.post("/api/v1/session")

    # Invalid genre in preferences -> 422
    bad = client.put("/api/v1/preferences", params={"profile": "new"}, json={"genre_ids": ["sci-fi", "bogus"]})
    assert bad.status_code == 422

    # Replace preferences on 'new', verify 'history-animation' remains empty
    assert client.put("/api/v1/preferences", params={"profile": "new"}, json={"genre_ids": ["sci-fi", "mystery"]}).status_code == 204
    assert client.get("/api/v1/preferences", params={"profile": "new"}).json()["genre_ids"] == ["sci-fi", "mystery"]
    assert client.get("/api/v1/preferences", params={"profile": "history-animation"}).json()["genre_ids"] == []

    # Record recent views isolated by profile
    assert client.post("/api/v1/history", params={"profile": "new"}, json={"item_id": 2320}).status_code == 204
    assert client.post("/api/v1/history", params={"profile": "history-animation"}, json={"item_id": 4718}).status_code == 204
    hist_new = client.get("/api/v1/history", params={"profile": "new"}).json()["items"]
    hist_anim = client.get("/api/v1/history", params={"profile": "history-animation"}).json()["items"]
    assert [h["movie"]["item_id"] for h in hist_new] == [2320]
    assert [h["movie"]["item_id"] for h in hist_anim] == [4718]

    # Clear preferences
    assert client.put("/api/v1/preferences", params={"profile": "new"}, json={"genre_ids": []}).status_code == 204
    assert client.get("/api/v1/preferences", params={"profile": "new"}).json()["genre_ids"] == []


def test_recommendations_logistic_and_cold_start_ranker(full_client):
    client, _ = full_client
    client.post("/api/v1/session")

    # Historical profile recommendations
    rec_scifi = client.get("/api/v1/recommendations", params={"profile": "history-scifi", "limit": 24}).json()
    assert rec_scifi["source"] == "logistic"
    assert rec_scifi["model_version"]
    assert len(rec_scifi["items"]) == 24
    assert rec_scifi["items"][0]["completion_probability"] is not None

    rec_anim = client.get("/api/v1/recommendations", params={"profile": "history-animation", "limit": 24}).json()
    assert [r["movie"]["item_id"] for r in rec_scifi["items"]] != [r["movie"]["item_id"] for r in rec_anim["items"]]

    # New user with explicit preference: optimized 8-tag ranker vs baseline
    client.put("/api/v1/preferences", params={"profile": "new"}, json={"genre_ids": ["action"]})
    opt = client.get("/api/v1/recommendations", params={"profile": "new", "ranker": "optimized", "limit": 24}).json()
    base = client.get("/api/v1/recommendations", params={"profile": "new", "ranker": "baseline", "limit": 24}).json()
    assert opt["ranker_mode"] == "optimized"
    assert base["ranker_mode"] == "baseline"
    assert opt["page_interest_matches"] > 0
    assert [r["movie"]["item_id"] for r in opt["items"]] != [r["movie"]["item_id"] for r in base["items"]]

    # Profile watch history endpoint
    wh = client.get("/api/v1/profiles/history-scifi/watch-history").json()
    assert wh["profile"]["id"] == "history-scifi"
    assert len(wh["items"]) >= 3


def test_live_watch_comparison_and_isolation(tmp_path):
    settings = Settings(db_path=tmp_path / "live.sqlite3")
    with TestClient(create_app(settings)) as client:
        watch = "/api/v1/watches/7571"
        detail = "/api/v1/movies/7571"
        rec = "/api/v1/recommendations"
        progress = {"watched_minutes": 96, "runtime_minutes": 96}
        assert client.put(watch, json=progress).status_code == 401
        client.post("/api/v1/session")
        assert client.get(detail).json()["runtime_minutes"] == 96
        assert client.put(watch, json=progress, headers={"Origin": "https://elsewhere.test"}).status_code == 403
        assert client.put("/api/v1/watches/99999999", json=progress).status_code == 404
        for invalid in [0, 97, 1.5]:
            assert client.put(watch, json={**progress, "watched_minutes": invalid}).status_code == 422
        initial = client.get(rec).json()
        assert initial["personal_watch_count"] == 0
        assert client.put(watch, json=progress).status_code == 204
        after = client.get(rec, params={"compare": True}).json()
        assert after["was_cold_start"] and after["before_items"] == initial["items"]
        assert after["total"] == initial["total"] - 1
        assert after["personal_watch_count"] == 1
        assert after["previous_watch"] is None
        assert all(item["movie"]["item_id"] != 7571 for item in after["items"])
        assert any(item["completion_probability"] != item["previous_probability"] for item in after["items"])
        assert client.get(detail).json()["watched_minutes"] == 96
        found = client.get(rec, params={"q": "7571"}).json()
        assert any(item["movie"]["item_id"] == 7571 for item in found["items"])

        # An edit replaces the previous value, without losing the previous ranking.
        before_edit = client.get(rec, params={"mode": "model"}).json()
        short = {**progress, "watched_minutes": 15}
        assert client.put(watch, json=short).status_code == 204
        assert client.put(watch, json=short).status_code == 204
        edited = client.get(rec, params={"mode": "model", "compare": True}).json()
        assert edited["before_items"] == before_edit["items"]
        assert edited["previous_watch"] == after["last_watch"]
        assert not edited["was_cold_start"] and edited["personal_watch_count"] == 1
        assert edited["last_watch"]["watched_minutes"] == 15
        assert any(item["completion_probability"] < item["previous_probability"] for item in edited["items"])
        assert client.get("/api/v1/profiles/new/watch-history").json()["personal"] == [edited["last_watch"]]

        profile = {"profile": "history-animation"}
        history = "/api/v1/profiles/history-animation/watch-history"
        original = client.get(history).json()
        assert original["items"] and not original["personal"]
        assert client.get(detail, params=profile).json()["watched_minutes"] is None
        previous = client.get(rec, params=profile).json()
        assert client.put(watch, params=profile, json=progress).status_code == 204
        updated = client.get(rec, params={**profile, "compare": True}).json()
        assert updated["before_items"] == previous["items"]
        assert not updated["was_cold_start"]
        assert client.get(history).json()["items"] == original["items"]
        assert client.get(detail).json()["watched_minutes"] == 15
        client.cookies.clear()
        client.post("/api/v1/session")
        assert client.get(rec).json() == initial
        assert client.get(history).json() == original


def test_dataset_summary_similar_and_q_learning_reproducibility(full_client):
    client, _ = full_client
    ds = client.get("/api/v1/experiments/dataset").json()
    assert ds["movie_count"] == 11713
    assert ds["train"]["rows"] > 1_900_000
    assert len(ds["pilot_movies"]) == 40
    assert ds["cold_start_ranker_available"] is True

    # Similar movies: pilot40 film uses real kmeans_cosine; non-pilot40 film falls back to genre_rule
    assert ds["clustering_available"] is True
    assert ds["clustering_k"] == 5
    sim = client.get("/api/v1/movies/2320/similar", params={"limit": 6}).json()
    assert sim["source"] == "kmeans_cosine"
    assert sim["model_version"] == "tfidf-kmeans-v2"
    assert sim["cluster_id"] == 1
    assert sim["cluster_size"] == 8
    assert len(sim["representative_titles"]) == 3
    assert len(sim["items"]) == 6
    assert all(item["movie"]["item_id"] != 2320 for item in sim["items"])
    assert all(item["similarity"] is not None for item in sim["items"])

    # Full-catalog film outside the 40-film clustering subset gracefully falls back to genre_rule
    sim_longtail = client.get("/api/v1/movies/1/similar", params={"limit": 6}).json()
    assert sim_longtail["source"] == "genre_rule"
    assert len(sim_longtail["items"]) == 6

    # Q-learning trained table (qtable-v2): reproducibility, prefix guarantee, and profile/genre adaptation
    assert ds["q_table_available"] is True
    assert ds["q_model_version"] == "qtable-v2"
    assert ds["q_environment_version"] == "kion-session-v2"
    assert "cold_start" in ds["rl_evaluation"]["scenarios"]

    r5_a = client.post("/api/v1/experiments/q-learning", params={"profile": "new"}, json={"seed": 42, "steps": 5}).json()
    r5_b = client.post("/api/v1/experiments/q-learning", params={"profile": "new"}, json={"seed": 42, "steps": 5}).json()
    r2 = client.post("/api/v1/experiments/q-learning", params={"profile": "new"}, json={"seed": 42, "steps": 2}).json()
    assert r5_a == r5_b
    assert r5_a["source"] == "q_table"
    assert r5_a["model_version"] == "qtable-v2"
    assert r5_a["environment_version"] == "kion-session-v2"
    assert [t["strategy"] for t in r5_a["traces"]] == ["q_policy", "popularity", "greedy"]
    for t2, t5 in zip(r2["traces"], r5_a["traces"]):
        assert t2["strategy"] == t5["strategy"]
        assert t2["rounds"] == t5["rounds"][:2]

    # Historical profile maps cleanly to RL action genre (e.g. history-scifi -> sci-fi)
    r_scifi = client.post(
        "/api/v1/experiments/q-learning",
        params={"profile": "history-scifi"},
        json={"seed": 7, "steps": 5},
    ).json()
    assert r_scifi["source"] == "q_table"
    assert r_scifi["preferred_genre_ids"] == ["sci-fi"]

    # Non-RL preferences (e.g. fantasy/mystery) do not crash Q-learning simulation
    client.put("/api/v1/preferences", params={"profile": "new"}, json={"genre_ids": ["fantasy", "mystery"]})
    r_non_rl = client.post(
        "/api/v1/experiments/q-learning",
        params={"profile": "new"},
        json={"seed": 7, "steps": 3},
    )
    assert r_non_rl.status_code == 200
    assert r_non_rl.json()["source"] == "q_table"
    client.put("/api/v1/preferences", params={"profile": "new"}, json={"genre_ids": []})


def test_missing_models_fallback_mode(fallback_client):
    client = fallback_client
    client.post("/api/v1/session")
    progress = {"watched_minutes": 90, "runtime_minutes": 100}
    assert client.put("/api/v1/watches/2320", json=progress).status_code == 503
    assert client.get("/api/v1/profiles/new/watch-history").json()["personal"] == []
    rec = client.get("/api/v1/recommendations", params={"profile": "new", "limit": 10}).json()
    assert rec["source"] == "popularity"
    assert rec["model_version"] is None
    assert all(item["completion_probability"] is None for item in rec["items"])

    sim = client.get("/api/v1/movies/2320/similar", params={"limit": 6}).json()
    assert sim["source"] == "genre_rule"
    assert sim["cluster_id"] is None
    assert all(item["similarity"] is None for item in sim["items"])

    q_fallback = client.post("/api/v1/experiments/q-learning", params={"profile": "new"}, json={"seed": 42, "steps": 3}).json()
    assert q_fallback["source"] == "rule_preview"
    assert q_fallback["model_version"] is None
    assert q_fallback["traces"][0]["strategy"] == "rule_preview"


def test_clustering_artifact_integration(tmp_path):
    """Verify kmeans_cosine activates automatically when a valid results.json is present."""
    pilot_json = REPO_ROOT / "data" / "movies.json"
    pilot_sha = hashlib.sha256(pilot_json.read_bytes()).hexdigest()
    mock_results = {
        "source": "kmeans_cosine",
        "model_version": "tfidf-kmeans-test",
        "catalog_sha256": pilot_sha,
        "clusters": [{"cluster_id": 1, "size": 2, "representative_item_ids": [2320, 2301]}],
        "recommendations": {
            "2320": {
                "cluster_id": 1,
                "items": [
                    {"item_id": 2301, "similarity": 0.456, "shared_genre_ids": ["science fiction"]}
                ],
            }
        },
    }
    res_path = tmp_path / "results.json"
    res_path.write_text(json.dumps(mock_results), encoding="utf-8")

    settings = Settings(
        db_path=tmp_path / "cluster.sqlite3",
        clustering_results_path=res_path,
        use_full_catalog=False,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        sim = client.get("/api/v1/movies/2320/similar", params={"limit": 6}).json()
        assert sim["source"] == "kmeans_cosine"
        assert sim["model_version"] == "tfidf-kmeans-test"
        assert sim["cluster_id"] == 1
        assert sim["items"][0]["movie"]["item_id"] == 2301
        assert sim["items"][0]["similarity"] == pytest.approx(0.456)
        assert sim["items"][0]["shared_genre_ids"] == ["sci-fi"]


def test_realtime_linkage_behavior_similar_and_interactive_q(tmp_path):
    """Verify all three models react in real time to live user clicks, favorites, and feedback."""
    db_path = tmp_path / "realtime.sqlite3"
    app = create_app(Settings(db_path=db_path))
    with TestClient(app) as client:
        client.post("/api/v1/session")

        # 1. Fresh new user: no behavior yet
        rec0 = client.get("/api/v1/recommendations", params={"profile": "new", "limit": 12}).json()
        assert rec0["preference_source"] == "none"
        rt0 = client.get("/api/v1/recommendations/realtime-similar", params={"profile": "new"}).json()
        assert rt0["seed_movie"] is None

        # 2. User favorites Arrival (2320, sci-fi) and views Guardians (12841, sci-fi)
        assert client.put("/api/v1/favorites/2320", params={"profile": "new"}).status_code == 204
        assert client.post("/api/v1/history", params={"profile": "new"}, json={"item_id": 12841}).status_code == 204

        # Supervised 8-tag cold-start ranker now auto-infers behavior preferences
        rec1 = client.get("/api/v1/recommendations", params={"profile": "new", "limit": 12}).json()
        assert rec1["preference_source"] == "realtime_behavior"
        assert "sci-fi" in rec1["active_preferred_genre_ids"]
        assert rec1["behavior_favorite_count"] == 1
        assert rec1["behavior_view_count"] == 1
        assert [r["movie"]["item_id"] for r in rec1["items"]] != [r["movie"]["item_id"] for r in rec0["items"]]

        # Unsupervised KMeans real-time similar strip immediately triggers on latest favorite (2320)
        rt1 = client.get("/api/v1/recommendations/realtime-similar", params={"profile": "new", "limit": 6}).json()
        assert rt1["trigger"] == "favorite"
        assert rt1["seed_movie"]["item_id"] == 2320
        assert rt1["similar"]["source"] == "kmeans_cosine"
        assert rt1["similar"]["cluster_id"] == 1
        assert len(rt1["similar"]["items"]) == 6
        assert all(item["movie"]["item_id"] != 2320 for item in rt1["similar"]["items"])

        # 3. Interactive 5-step Q-learning directly queries trained qtable-v2
        history = []
        seen_ids = set()
        for step_num, fb in enumerate(["low", "completed", "medium", "completed", "completed"], start=1):
            q_step = client.post(
                "/api/v1/experiments/q-learning/interactive",
                params={"profile": "new"},
                json={"history": history},
            ).json()
            assert q_step["source"] == "q_table"
            assert q_step["model_version"] == "qtable-v2"
            assert q_step["current_step"] == step_num
            assert q_step["finished"] is False
            assert len(q_step["q_values"]) == 7
            assert sum(1 for qv in q_step["q_values"] if qv["is_chosen"]) == 1
            rec_movie = q_step["recommended_movie"]
            assert rec_movie is not None
            assert rec_movie["item_id"] not in seen_ids
            seen_ids.add(rec_movie["item_id"])
            history.append(
                {
                    "item_id": rec_movie["item_id"],
                    "genre_id": q_step["recommended_genre_id"],
                    "feedback": fb,
                }
            )

        q_done = client.post(
            "/api/v1/experiments/q-learning/interactive",
            params={"profile": "new"},
            json={"history": history},
        ).json()
        assert q_done["finished"] is True
        assert len(q_done["history"]) == 5
        assert q_done["total_reward"] == pytest.approx(3.6)


def test_reset_profile_state_isolated(tmp_path):
    """Verify one-click profile reset clears only the target profile and rejects unauth/cross-origin."""
    app = create_app(Settings(db_path=tmp_path / "reset.sqlite3"))
    with TestClient(app) as client:
        assert client.post("/api/v1/session/reset").status_code == 401
        client.post("/api/v1/session")
        assert client.post(
            "/api/v1/session/reset",
            headers={"Origin": "https://evil.example"},
        ).status_code == 403

        # Populate state for both 'new' and 'history-scifi'
        assert client.put("/api/v1/preferences", params={"profile": "new"}, json={"genre_ids": ["sci-fi"]}).status_code == 204
        assert client.put("/api/v1/favorites/2320", params={"profile": "new"}).status_code == 204
        assert client.post("/api/v1/history", params={"profile": "new"}, json={"item_id": 12841}).status_code == 204
        assert client.put("/api/v1/watches/7571", params={"profile": "new"}, json={"watched_minutes": 90, "runtime_minutes": 96}).status_code == 204
        assert client.put("/api/v1/favorites/4718", params={"profile": "history-scifi"}).status_code == 204

        # Reset ONLY 'new'
        assert client.post("/api/v1/session/reset", params={"profile": "new"}).status_code == 204
        assert client.get("/api/v1/preferences", params={"profile": "new"}).json()["genre_ids"] == []
        fav_new = client.get("/api/v1/favorites", params={"profile": "new"}).json()
        assert fav_new["items"] == []
        assert fav_new["event_count"] == 0
        assert client.get("/api/v1/history", params={"profile": "new"}).json()["items"] == []
        assert client.get("/api/v1/recommendations", params={"profile": "new"}).json()["personal_watch_count"] == 0

        # 'history-scifi' remains completely intact
        fav_scifi = client.get("/api/v1/favorites", params={"profile": "history-scifi"}).json()
        assert [r["movie"]["item_id"] for r in fav_scifi["items"]] == [4718]

