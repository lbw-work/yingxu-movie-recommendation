"""Fit the fixed-catalog model and publish offline recommendation results."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

MODEL_DIR = Path(__file__).resolve().parent
ROOT = MODEL_DIR.parents[1]
SEED = 42
TOP_K = 3
# KION 的题材标签同时存在单复数写法，归一到同一 ID。
GENRE_ALIASES = {
    "thrillers": "thriller",
    "dramas": "drama",
    "musicals": "musical",
}


def genre_id(genre):
    genre = GENRE_ALIASES.get(genre.strip().lower(), genre.strip().lower())
    return re.sub(r"[^a-z0-9]+", "_", genre).strip("_")


def train(catalog_bytes):
    movies = sorted(json.loads(catalog_bytes), key=lambda movie: movie["item_id"])
    item_ids = [movie["item_id"] for movie in movies]
    genres = [{genre_id(genre) for genre in movie["kion_genres_en"]} for movie in movies]
    documents = [
        " ".join([movie["synopsis_kion_en"], *[f"genre_{tag}" for tag in sorted(tags)]])
        for movie, tags in zip(movies, genres)
    ]
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    vectors = vectorizer.fit_transform(documents)
    similarity = (vectors @ vectors.T).toarray().clip(0, 1)
    np.fill_diagonal(similarity, 1)
    distance = 1 - similarity

    trials = []
    with threadpool_limits(limits=1):
        for k in range(3, 7):
            model = KMeans(n_clusters=k, random_state=SEED, n_init=30).fit(vectors)
            score = silhouette_score(distance, model.labels_, metric="precomputed")
            trials.append((score, model))
    score, model = max(trials, key=lambda trial: (trial[0], -trial[1].n_clusters))
    labels = model.labels_.tolist()

    clusters = []
    centroid_distances = model.transform(vectors)
    for cluster_id in range(model.n_clusters):
        members = [i for i, label in enumerate(labels) if label == cluster_id]
        representatives = sorted(members, key=lambda i: (centroid_distances[i, cluster_id], item_ids[i]))
        clusters.append({
            "cluster_id": cluster_id,
            "size": len(members),
            "representative_item_ids": [item_ids[i] for i in representatives[:3]],
        })

    recommendations = {}
    comparisons = {}
    baseline_hits = model_hits = 0
    for i, item_id in enumerate(item_ids):
        baseline = sorted(
            (j for j in range(len(movies)) if j != i),
            key=lambda j: (-similarity[i, j], item_ids[j]),
        )
        ranked = sorted(baseline, key=lambda j: labels[j] != labels[i])
        recommendations[item_id] = {
            "cluster_id": labels[i],
            "items": [
                {
                    "item_id": item_ids[j],
                    "similarity": round(float(similarity[i, j]), 8),
                    "shared_genre_ids": sorted(genres[i] & genres[j]),
                }
                for j in ranked
            ],
        }
        comparisons[item_id] = {
            "cosine_item_ids": [item_ids[j] for j in baseline[:TOP_K]],
            "kmeans_item_ids": [item_ids[j] for j in ranked[:TOP_K]],
        }
        baseline_hits += sum(bool(genres[i] & genres[j]) for j in baseline[:TOP_K])
        model_hits += sum(bool(genres[i] & genres[j]) for j in ranked[:TOP_K])

    return {
        "source": "kmeans_cosine",
        "model_version": "tfidf-kmeans-v2",
        "catalog_sha256": hashlib.sha256(catalog_bytes).hexdigest(),
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
        "k": model.n_clusters,
        "silhouette": round(float(score), 8),
        "clusters": clusters,
        "trials": [
            {
                "k": trial.n_clusters,
                "silhouette": round(float(trial_score), 8),
                "cluster_sizes": dict(sorted(Counter(trial.labels_.tolist()).items())),
            }
            for trial_score, trial in trials
        ],
        "evaluation": {
            "top_k": TOP_K,
            "candidate_count": TOP_K * len(movies),
            "cosine_shared_genre_count": baseline_hits,
            "kmeans_shared_genre_count": model_hits,
            "comparisons": comparisons,
        },
        "recommendations": recommendations,
    }, vectorizer, vectors, model, item_ids


def main():
    result, vectorizer, vectors, model, item_ids = train((ROOT / "data/movies.json").read_bytes())
    artifact_dir = ROOT / "artifacts/clustering"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        artifact_dir / "model.npz",
        terms=vectorizer.get_feature_names_out().astype(str),
        idf=vectorizer.idf_,
        vectors=vectors.toarray(),
        centers=model.cluster_centers_,
        item_ids=item_ids,
        cluster_ids=model.labels_,
    )
    (MODEL_DIR / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    demo = {key: result[key] for key in ("k", "silhouette", "clusters", "model_version")}
    demo["recommendations"] = {
        item_id: {"cluster_id": row["cluster_id"], "items": row["items"][:6]}
        for item_id, row in result["recommendations"].items()
    }
    # A classic script also loads when demo.html is opened directly from disk.
    (ROOT / "frontend/assets/clustering.js").write_text(
        "/* Generated by models/clustering/train.py. */\n"
        f"const clusteringModel = {json.dumps(demo, separators=(',', ':'))};\n",
        encoding="utf-8",
    )
    print(f"Selected k={result['k']}, cosine silhouette={result['silhouette']:.4f}")


if __name__ == "__main__":
    main()
