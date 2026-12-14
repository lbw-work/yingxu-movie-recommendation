"""Recommendation, similarity recall, and Q-learning simulation services."""
from __future__ import annotations

from collections import Counter
import math
from typing import Any, Optional

from models.logistic.predict import live_probabilities

from .catalog_loader import (
    ALIAS_TO_GENRE_ID,
    COLD_START_TAG_ORDER,
    GENRE_BY_ID,
    CatalogMovieRecord,
    LoadedCatalogBundle,
)
from .schemas import (
    GenreDistributionItem,
    GenreOut,
    InteractiveQActionValue,
    InteractiveQHistoryItem,
    InteractiveQResponse,
    InteractiveQStepIn,
    MovieCard,
    ProfileOption,
    RealtimeSimilarResponse,
    RecommendationItemOut,
    RecommendationResult,
    SimilarItemOut,
    SimilarResult,
    SimulationResult,
    SimulationRound,
    SimulationState,
    SimulationTrace,
    WatchRecord,
)


def _genre_out(gid: str) -> GenreOut:
    _gid, label_zh, is_pref, _order = GENRE_BY_ID.get(gid, (gid, gid, False, 999))
    return GenreOut(genre_id=gid, label_zh=label_zh, is_preference_option=is_pref)


def _record_to_card(m: CatalogMovieRecord) -> MovieCard:
    return MovieCard(
        item_id=m.item_id,
        title_zh=m.title_zh,
        title_en=m.title_en,
        release_year=m.release_year,
        poster_url=f"/posters/{m.poster_path}",
        has_poster=m.has_poster,
        hero_url=m.hero_path,
        synopsis_zh=m.synopsis_zh,
        watch_count=m.watch_count,
        historical_completion_rate=m.historical_completion_rate,
        genres=[_genre_out(gid) for gid in m.genre_ids],
    )


class RecommendationService:
    def __init__(self, bundle: LoadedCatalogBundle) -> None:
        self.bundle = bundle
        self._cards: dict[int, MovieCard] = {m.item_id: _record_to_card(m) for m in bundle.movies}
        self._pilot_movies: list[CatalogMovieRecord] = [
            bundle.movies_by_id[iid] for iid in bundle.pilot40_ids if iid in bundle.movies_by_id
        ]
        # Pre-compute lowercase search text per movie for fast full-catalog filtering
        self._search_index: dict[int, str] = {
            m.item_id: " ".join(
                [
                    str(m.item_id),
                    m.title_zh,
                    m.title_en,
                    m.title_original,
                    m.synopsis_zh,
                    *(GENRE_BY_ID[g][1] for g in m.genre_ids if g in GENRE_BY_ID),
                ]
            ).lower()
            for m in bundle.movies
        }

    def get_card(self, item_id: int) -> Optional[MovieCard]:
        return self._cards.get(item_id)

    def get_pilot_cards(self) -> list[MovieCard]:
        return [self._cards[m.item_id] for m in self._pilot_movies]

    def resolve_profile_key(self, profile: str) -> str:
        if profile in self.bundle.demo_profiles:
            return profile
        if profile == "history" and "history-scifi" in self.bundle.demo_profiles:
            return "history-scifi"
        return "new"

    def list_profile_options(self) -> list[ProfileOption]:
        options: list[ProfileOption] = []
        for pid in self.bundle.profile_order:
            dp = self.bundle.demo_profiles[pid]
            options.append(
                ProfileOption(
                    id=dp.id,  # type: ignore[arg-type]
                    label=dp.label,
                    genre_id=dp.genre_id,
                    genre_label_zh=dp.genre_label_zh,
                    history_count=len(dp.history),
                    completed_count=dp.completed_count,
                    genre_completed_count=dp.genre_completed_count,
                    default_preferred_genre_ids=[dp.genre_id] if dp.genre_id else [],
                )
            )
        return options

    def get_profile_option(self, profile: str) -> ProfileOption:
        resolved = self.resolve_profile_key(profile)
        dp = self.bundle.demo_profiles[resolved]
        return ProfileOption(
            id=dp.id,  # type: ignore[arg-type]
            label=dp.label,
            genre_id=dp.genre_id,
            genre_label_zh=dp.genre_label_zh,
            history_count=len(dp.history),
            completed_count=dp.completed_count,
            genre_completed_count=dp.genre_completed_count,
            default_preferred_genre_ids=[dp.genre_id] if dp.genre_id else [],
        )

    def infer_behavior_genres(
        self,
        favorite_item_ids: list[int],
        recent_view_item_ids: list[int],
        top_k: int = 2,
    ) -> list[str]:
        """Infer up to top_k preference tags from real-time SQLite favorites (+2/+1) and views (+1/+0.5)."""
        scores: dict[str, float] = {}
        allowed = set(COLD_START_TAG_ORDER)
        fav_set = set(favorite_item_ids)

        def accumulate(item_id: int, primary_w: float, secondary_w: float) -> None:
            m = self.bundle.movies_by_id.get(item_id)
            if not m:
                return
            for pos, gid in enumerate(m.genre_ids):
                if gid in allowed:
                    scores[gid] = scores.get(gid, 0.0) + (primary_w if pos == 0 else secondary_w)

        for iid in favorite_item_ids:
            accumulate(iid, 2.0, 1.0)
        for iid in recent_view_item_ids:
            if iid not in fav_set:
                accumulate(iid, 1.0, 0.5)
            else:
                accumulate(iid, 0.4, 0.2)

        if not scores:
            return []
        order_index = {g: idx for idx, g in enumerate(COLD_START_TAG_ORDER)}
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], order_index[kv[0]]))
        return [gid for gid, _sc in ranked[:top_k]]

    def _active_preferences(
        self,
        profile: str,
        explicit_prefs: list[str],
        behavior_inferred: Optional[list[str]] = None,
    ) -> tuple[list[str], str]:
        if explicit_prefs:
            return list(explicit_prefs), "explicit"
        if profile == "new":
            if behavior_inferred:
                return list(behavior_inferred), "realtime_behavior"
            return [], "none"
        resolved = self.resolve_profile_key(profile)
        dp = self.bundle.demo_profiles.get(resolved)
        if dp and dp.genre_id:
            return [dp.genre_id], "profile_default"
        return [], "none"

    def _cold_start_score(
        self,
        movie: CatalogMovieRecord,
        preferred: list[str],
        use_optimized: bool,
    ) -> float:
        base = math.log1p(movie.watch_count)
        ranker = self.bundle.cold_start_ranker if use_optimized else None
        if not ranker or not preferred:
            return base
        selected = [i for i, tag in enumerate(COLD_START_TAG_ORDER) if tag in preferred]
        if not selected or not any(g in preferred for g in movie.genre_ids):
            return base
        feat = ranker.rows.get(movie.item_id)
        if not feat:
            return base
        a, b, c = ranker.config
        lift, exposure, rate = feat
        mean_lift = sum(lift[i] for i in selected) / len(selected)
        mean_rate = sum(rate[i] for i in selected) / len(selected)
        mean_exp = sum(exposure[i] for i in selected) / len(selected)
        tag_hits = sum(1 for i in selected if COLD_START_TAG_ORDER[i] in movie.genre_ids)
        return base + a * mean_lift + b * mean_rate + c * max(0, tag_hits - 1) + 0.10 * a * mean_exp

    @staticmethod
    def latest_watches(records: list[WatchRecord]) -> dict[int, WatchRecord]:
        # Revisions arrive newest first. Each film contributes one cumulative observation.
        latest = {}
        for record in records:
            latest.setdefault(record.item_id, record)
        return latest

    def _viewer_scores(self, profile: str, watched: dict[int, WatchRecord]) -> dict[int, float]:
        if not watched or self.bundle.logistic_model is None:
            return self.bundle.logistic_scores.get(profile, {})
        history = {row["item_id"]: row for row in self.bundle.demo_profiles[profile].history}
        for item_id, record in watched.items():
            history[item_id] = {
                "item_id": item_id,
                "last_watch_dt": record.recorded_at[:10],
                "watched_pct": 100 * record.watched_minutes / record.runtime_minutes,
            }
        return live_probabilities(self.bundle.logistic_model, list(history.values()))

    def recommend(
        self,
        profile: str,
        explicit_prefs: list[str],
        records: list[WatchRecord],
        compare: bool = False,
        **options: Any,
    ) -> RecommendationResult:
        resolved = self.resolve_profile_key(profile)
        watched = self.latest_watches(records)
        scores = self._viewer_scores(resolved, watched)
        result = self._rank(resolved, explicit_prefs, scores, set(watched), **options)
        if not records:
            return result
        result.personal_watch_count = len(watched)
        result.last_watch = records[0]
        if compare:
            previous = self.latest_watches(records[1:])
            result.previous_watch = previous.get(records[0].item_id)
            result.was_cold_start = resolved == "new" and not previous
            old_scores = self._viewer_scores(resolved, previous)
            before = self._rank(resolved, explicit_prefs, old_scores, set(previous), **options)
            result.before_items = before.items
            for item in result.items:
                item.previous_probability = old_scores.get(item.movie.item_id)
        return result

    def _rank(
        self,
        profile: str,
        explicit_prefs: list[str],
        scores_map: dict[int, float],
        marked_ids: set[int],
        q: Optional[str] = None,
        genre_id: Optional[str] = None,
        mode: str = "recommended",
        ranker: str = "optimized",
        exclude_watched: bool = True,
        limit: int = 24,
        offset: int = 0,
        behavior_fav_ids: Optional[list[int]] = None,
        behavior_view_ids: Optional[list[int]] = None,
    ) -> RecommendationResult:
        dp = self.bundle.demo_profiles[profile]
        fav_ids = list(behavior_fav_ids or [])
        view_ids = list(behavior_view_ids or [])
        behavior_inferred = self.infer_behavior_genres(fav_ids, view_ids)
        preferred, pref_source = self._active_preferences(profile, explicit_prefs, behavior_inferred)
        preferred_set = set(preferred)

        has_logistic = bool(scores_map)
        source = "logistic" if has_logistic else "popularity"
        model_version = self.bundle.model_version if has_logistic else None

        use_optimized_cold = ranker == "optimized" and self.bundle.cold_start_ranker is not None
        effective_ranker_mode = "optimized" if use_optimized_cold else "baseline"

        # Filter candidates
        query_norm = q.strip().lower() if q and q.strip() else ""
        finished_ids: set[int] = set()
        if exclude_watched and not query_norm:
            finished_ids = {int(h["item_id"]) for h in dp.history if float(h["watched_pct"]) >= 80.0}
            finished_ids.update(marked_ids)

        candidates: list[CatalogMovieRecord] = []
        for m in self.bundle.movies:
            if finished_ids and m.item_id in finished_ids:
                continue
            if genre_id and genre_id not in m.genre_ids:
                continue
            if query_norm and query_norm not in self._search_index[m.item_id]:
                continue
            candidates.append(m)

        total = len(candidates)
        if total == 0 or offset >= total:
            return RecommendationResult(
                total=total,
                offset=offset,
                limit=limit,
                source=source,
                model_version=model_version,
                ranker_mode=effective_ranker_mode,
                preference_source=pref_source,  # type: ignore[arg-type]
                active_preferred_genre_ids=preferred,
                behavior_inferred_genre_ids=behavior_inferred,
                behavior_favorite_count=len(fav_ids),
                behavior_view_count=len(view_ids),
                page_interest_matches=0,
                page_genre_distribution=[],
                items=[],
            )

        # Rank candidates according to mode
        if mode == "popular":
            ordered = sorted(candidates, key=lambda m: (-m.watch_count, m.item_id))
            page_movies = ordered[offset : offset + limit]
        elif mode == "model":
            if has_logistic:
                ordered = sorted(
                    candidates,
                    key=lambda m: (-scores_map.get(m.item_id, 0.0), -m.watch_count, m.item_id),
                )
            else:
                ordered = sorted(candidates, key=lambda m: (-m.watch_count, m.item_id))
            page_movies = ordered[offset : offset + limit]
        else:
            # Home / recommended mode: diversity reranking with 4 interest + 2 discovery per 6 slots
            use_prob_score = (profile != "new" or bool(marked_ids)) and has_logistic
            ranking_scores: dict[int, float] = {}
            for m in candidates:
                if use_prob_score:
                    ranking_scores[m.item_id] = scores_map.get(m.item_id, 0.0)
                else:
                    ranking_scores[m.item_id] = self._cold_start_score(m, preferred, use_optimized_cold)

            ranked = sorted(
                candidates,
                key=lambda m: (-ranking_scores[m.item_id], -m.watch_count, m.item_id),
            )

            # Group into (match, primary_genre) buckets preserving initial rank index
            buckets: list[dict[str, Any]] = []
            bucket_map: dict[tuple[bool, str], dict[str, Any]] = {}
            for idx, m in enumerate(ranked):
                is_match = any(g in preferred_set for g in m.genre_ids)
                primary = m.genre_ids[0]
                key = (is_match, primary)
                bucket = bucket_map.get(key)
                if bucket is None:
                    bucket = {"genre": primary, "match": is_match, "items": [], "next": 0}
                    bucket_map[key] = bucket
                    buckets.append(bucket)
                bucket["items"].append((idx, m))

            target_len = min(len(ranked), offset + limit)
            tolerance = 0.03 if use_prob_score else 0.7
            result: list[CatalogMovieRecord] = []
            uncovered = set(preferred)
            row_counts: Counter[str] = Counter()

            while len(result) < target_len:
                pos = len(result)
                if pos % 6 == 0:
                    row_counts = Counter()
                available = [b for b in buckets if b["next"] < len(b["items"])]
                want_match = bool(preferred) and (pos % 3 != 2)
                matching = [b for b in available if b["match"] == want_match]
                choices = matching if matching else available

                best_score = max(ranking_scores[b["items"][b["next"]][1].item_id] for b in choices)
                choices = [
                    b
                    for b in choices
                    if best_score - ranking_scores[b["items"][b["next"]][1].item_id] <= tolerance
                ]

                row_cap = (3 if want_match else 1) if preferred else 2
                diverse = [b for b in choices if row_counts[b["genre"]] < row_cap]
                if diverse:
                    choices = diverse

                if want_match and pos < 24 and uncovered:
                    fresh = [
                        b
                        for b in choices
                        if any(g in uncovered for g in b["items"][b["next"]][1].genre_ids)
                    ]
                    if fresh:
                        choices = fresh

                if result:
                    prev_genre = result[-1].genre_ids[0]
                    non_adj = [b for b in choices if b["genre"] != prev_genre]
                    if non_adj:
                        choices = non_adj

                chosen = min(choices, key=lambda b: b["items"][b["next"]][0])
                _rank_idx, movie = chosen["items"][chosen["next"]]
                chosen["next"] += 1
                result.append(movie)
                row_counts[movie.genre_ids[0]] += 1
                for g in movie.genre_ids:
                    uncovered.discard(g)

            page_movies = result[offset : offset + limit]

        # Build page summary stats
        genre_counter = Counter(m.genre_ids[0] for m in page_movies)
        page_genre_distribution = [
            GenreDistributionItem(
                genre_id=gid,
                label_zh=GENRE_BY_ID.get(gid, (gid, gid, False, 999))[1],
                count=cnt,
            )
            for gid, cnt in genre_counter.most_common()
        ]
        page_interest_matches = (
            sum(1 for m in page_movies if any(g in preferred_set for g in m.genre_ids))
            if preferred_set
            else 0
        )

        items_out = [
            RecommendationItemOut(
                movie=self._cards[m.item_id],
                completion_probability=scores_map.get(m.item_id) if has_logistic else None,
                historical_completion_rate=m.historical_completion_rate,
                watch_count=m.watch_count,
            )
            for m in page_movies
        ]

        return RecommendationResult(
            total=total,
            offset=offset,
            limit=limit,
            source=source,
            model_version=model_version,
            ranker_mode=effective_ranker_mode,
            preference_source=pref_source,  # type: ignore[arg-type]
            active_preferred_genre_ids=preferred,
            behavior_inferred_genre_ids=behavior_inferred,
            behavior_favorite_count=len(fav_ids),
            behavior_view_count=len(view_ids),
            page_interest_matches=page_interest_matches,
            page_genre_distribution=page_genre_distribution,
            items=items_out,
        )

    def realtime_similar(
        self,
        favorite_item_ids: list[int],
        recent_view_item_ids: list[int],
        limit: int = 6,
    ) -> RealtimeSimilarResponse:
        """Pick latest favorite (or recent view) and return live KMeans / genre_rule similar movies."""
        seed_id: Optional[int] = None
        trigger: Optional[str] = None
        if favorite_item_ids:
            seed_id = favorite_item_ids[0]
            trigger = "favorite"
        elif recent_view_item_ids:
            seed_id = recent_view_item_ids[0]
            trigger = "recent_view"

        if seed_id is None or seed_id not in self._cards:
            return RealtimeSimilarResponse(trigger=None, seed_movie=None, similar=None)

        sim = self.similar_movies(seed_id, limit=min(39, limit + len(favorite_item_ids) + 4))
        if not sim:
            return RealtimeSimilarResponse(trigger=None, seed_movie=None, similar=None)

        fav_set = set(favorite_item_ids)
        filtered = [item for item in sim.items if item.movie.item_id not in fav_set]
        chosen_items = (filtered if len(filtered) >= limit else sim.items)[:limit]
        trimmed = sim.model_copy(update={"items": chosen_items})
        return RealtimeSimilarResponse(
            trigger=trigger,  # type: ignore[arg-type]
            seed_movie=self._cards[seed_id],
            similar=trimmed,
        )

    def similar_movies(self, item_id: int, limit: int = 6) -> Optional[SimilarResult]:
        target = self.bundle.movies_by_id.get(item_id)
        if not target:
            return None

        clustering = self.bundle.clustering
        if clustering and item_id in clustering.recommendations:
            rec_entry = clustering.recommendations[item_id]
            cluster_id = int(rec_entry["cluster_id"])
            cluster_meta = clustering.clusters.get(cluster_id, {})
            reps = [int(x) for x in cluster_meta.get("representative_item_ids", [])]
            rep_titles = [
                self.bundle.movies_by_id[rid].title_zh
                for rid in reps
                if rid in self.bundle.movies_by_id
            ]
            cluster_size = int(cluster_meta["size"]) if cluster_meta.get("size") is not None else None
            items: list[SimilarItemOut] = []
            for cand in rec_entry.get("items", [])[:limit]:
                cid = int(cand["item_id"])
                card = self._cards.get(cid)
                if not card:
                    continue
                raw_shared = cand.get("shared_genre_ids") or []
                normalized_shared = list(
                    dict.fromkeys(
                        ALIAS_TO_GENRE_ID.get(str(g).lower(), str(g))
                        for g in raw_shared
                    )
                )
                items.append(
                    SimilarItemOut(
                        movie=card,
                        similarity=float(cand["similarity"]) if cand.get("similarity") is not None else None,
                        shared_genre_ids=normalized_shared,
                    )
                )
            return SimilarResult(
                source="kmeans_cosine",
                model_version=clustering.model_version,
                cluster_id=cluster_id,
                cluster_size=cluster_size,
                k=clustering.k,
                silhouette=clustering.silhouette,
                representative_item_ids=reps,
                representative_titles=rep_titles,
                items=items,
            )

        # Fallback: full-catalog genre + tag overlap rule
        target_primary = target.genre_ids[0]
        target_set = set(target.genre_ids)
        scored: list[tuple[float, int, int, CatalogMovieRecord, list[str]]] = []
        for other in self.bundle.movies:
            if other.item_id == item_id:
                continue
            shared = [g for g in other.genre_ids if g in target_set]
            if not shared and other.genre_ids[0] != target_primary:
                continue
            overlap_score = (2.0 if other.genre_ids[0] == target_primary else 0.0) + (
                len(shared) / max(1, len(other.genre_ids))
            )
            scored.append((overlap_score, other.watch_count, -other.item_id, other, shared))

        scored.sort(key=lambda row: (-row[0], -row[1], row[3].item_id))
        top = scored[:limit]
        return SimilarResult(
            source="genre_rule",
            model_version=None,
            cluster_id=None,
            representative_item_ids=[],
            items=[
                SimilarItemOut(
                    movie=self._cards[row[3].item_id],
                    similarity=None,
                    shared_genre_ids=row[4],
                )
                for row in top
            ],
        )

    # --- Q-learning 3-strategy deterministic seeded simulator ---

    @staticmethod
    def _lcg_quantiles(seed: int, steps: int) -> list[float]:
        value = seed & 0xFFFFFFFF
        out: list[float] = []
        for _ in range(steps):
            value = (value * 1664525 + 1013904223) & 0xFFFFFFFF
            out.append(value / 4294967296.0)
        return out

    def _sample_watched_pct(self, movie: CatalogMovieRecord, quantile: float) -> float:
        hist = self.bundle.watch_histograms.get(movie.item_id)
        if hist:
            total = sum(hist)
            if total > 0:
                remaining = quantile * total
                for pct, freq in enumerate(hist):
                    remaining -= freq
                    if remaining < 0:
                        return float(pct)
                return 100.0
        # Fallback if parquet histogram unavailable
        rate = movie.historical_completion_rate if movie.historical_completion_rate is not None else 0.5
        return 90.0 if quantile < rate else float(int(quantile * 75))

    @staticmethod
    def _feedback_bucket(pct: float) -> str:
        if pct < 20.0:
            return "low"
        if pct < 80.0:
            return "medium"
        return "completed"

    def simulate_q_learning(
        self,
        profile: str,
        explicit_prefs: list[str],
        seed: int,
        steps: int,
    ) -> SimulationResult:
        resolved = self.resolve_profile_key(profile)
        dp = self.bundle.demo_profiles.get(resolved)
        preferred, _pref_src = self._active_preferences(resolved, explicit_prefs)

        # Prefer the real trained tabular Q-learning service when artifacts are loaded.
        if self.bundle.rl_artifact_dir is not None:
            from reinforcement.config import GENRE_IDS as RL_GENRE_IDS
            from reinforcement.service import simulate_experiment

            rl_profile = "new" if resolved == "new" else "history"
            rl_preferred = [g for g in preferred if g in RL_GENRE_IDS]
            raw = simulate_experiment(
                seed=seed,
                steps=steps,
                profile=rl_profile,
                preferred_genre_ids=rl_preferred,
                artifact_dir=self.bundle.rl_artifact_dir,
            )
            traces_out: list[SimulationTrace] = []
            for tr in raw["traces"]:  # type: ignore[index]
                rounds_out: list[SimulationRound] = []
                for rd in tr["rounds"]:
                    item_id = int(rd["item_id"])
                    gid = str(rd["genre_id"])
                    movie_rec = self.bundle.movies_by_id.get(item_id)
                    title_zh = movie_rec.title_zh if movie_rec else f"影片 {item_id}"
                    g_label = GENRE_BY_ID.get(gid, (gid, gid, False, 999))[1]
                    st = rd["state"]
                    rounds_out.append(
                        SimulationRound(
                            step=int(rd["step"]),
                            state=SimulationState(
                                preferred_genre_id=st.get("preferred_genre_id"),
                                previous_genre_id=st.get("previous_genre_id"),
                                previous_feedback=st["previous_feedback"],
                            ),
                            genre_id=gid,
                            genre_label_zh=g_label,
                            item_id=item_id,
                            title_zh=title_zh,
                            watched_pct=float(rd["watched_pct"]),
                            reward=float(rd["reward"]),
                        )
                    )
                traces_out.append(
                    SimulationTrace(
                        strategy=tr["strategy"],
                        total_reward=float(tr["total_reward"]),
                        rounds=rounds_out,
                    )
                )
            return SimulationResult(
                seed=int(raw["seed"]),  # type: ignore[arg-type]
                steps=int(raw["steps"]),  # type: ignore[arg-type]
                source=raw["source"],  # type: ignore[arg-type]
                model_version=raw.get("model_version"),  # type: ignore[arg-type]
                environment_version=str(raw["environment_version"]),
                preferred_genre_ids=list(raw["preferred_genre_ids"]),  # type: ignore[arg-type]
                traces=traces_out,
            )

        # Fallback rule_preview simulator when RL artifacts are unavailable.
        preferred_set = set(preferred)
        seen_ids = {int(h["item_id"]) for h in (dp.history if dp else [])}

        pool = list(self._pilot_movies) if self._pilot_movies else list(self.bundle.movies[:40])
        quantiles = self._lcg_quantiles(seed, steps)

        def movie_rate(m: CatalogMovieRecord) -> float:
            if m.historical_completion_rate is not None:
                return m.historical_completion_rate
            hist = self.bundle.watch_histograms.get(m.item_id)
            if hist and sum(hist) > 0:
                return sum(hist[80:]) / sum(hist)
            return 0.5

        def relevance(m: CatalogMovieRecord, active_pref: Optional[str]) -> float:
            pref_ids = preferred_set | ({active_pref} if active_pref else set())
            if not pref_ids:
                return 0.0
            if m.genre_ids[0] in pref_ids:
                return 1.0
            if any(g in pref_ids for g in m.genre_ids):
                return 0.65
            return 0.0

        def preview_movie_score(m: CatalogMovieRecord, active_pref: Optional[str]) -> float:
            base = movie_rate(m) + 0.13 * relevance(m, active_pref)
            return max(0.0, min(0.99, base - (0.09 if m.item_id in seen_ids else 0.0)))

        primary_strategy = "rule_preview"
        source = "rule_preview"
        model_version = None

        def run_strategy(strategy_name: str) -> SimulationTrace:
            remaining = list(pool)
            active_pref: Optional[str] = preferred[0] if preferred else None
            prev_genre: Optional[str] = None
            prev_feedback: str = "start"
            rounds: list[SimulationRound] = []

            for step_idx in range(1, steps + 1):
                state = SimulationState(
                    preferred_genre_id=active_pref,
                    previous_genre_id=prev_genre,
                    previous_feedback=prev_feedback,  # type: ignore[arg-type]
                )

                if strategy_name == "popularity":
                    chosen = max(remaining, key=lambda m: (m.watch_count, -m.item_id))
                elif strategy_name == "greedy":
                    chosen = max(
                        remaining,
                        key=lambda m: (
                            movie_rate(m) + 0.12 * relevance(m, active_pref),
                            m.watch_count,
                            -m.item_id,
                        ),
                    )
                else:
                    # Multi-step policy (q_table if loaded, else rule_preview)
                    def action_score(m: CatalogMovieRecord) -> float:
                        matches_prev = prev_genre is not None and m.genre_ids[0] == prev_genre
                        penalty = 0.0
                        if matches_prev:
                            penalty = -0.10 if prev_feedback == "completed" else -0.26
                        return movie_rate(m) + 0.20 * relevance(m, active_pref) + penalty

                    best_genre_movie = max(
                        remaining,
                        key=lambda m: (action_score(m), m.watch_count, -m.item_id),
                    )
                    target_genre = best_genre_movie.genre_ids[0]
                    same_genre = [m for m in remaining if m.genre_ids[0] == target_genre]
                    chosen = max(
                        same_genre,
                        key=lambda m: (preview_movie_score(m, active_pref), m.watch_count, -m.item_id),
                    )

                pct = self._sample_watched_pct(chosen, quantiles[step_idx - 1])
                reward = round(pct / 100.0, 4)
                gid = chosen.genre_ids[0]
                g_label = GENRE_BY_ID.get(gid, (gid, gid, False, 999))[1]

                rounds.append(
                    SimulationRound(
                        step=step_idx,
                        state=state,
                        genre_id=gid,
                        genre_label_zh=g_label,
                        item_id=chosen.item_id,
                        title_zh=chosen.title_zh,
                        watched_pct=pct,
                        reward=reward,
                    )
                )

                remaining = [m for m in remaining if m.item_id != chosen.item_id]
                prev_genre = gid
                prev_feedback = self._feedback_bucket(pct)
                if active_pref is None and prev_feedback == "completed":
                    active_pref = gid

            total_reward = round(sum(r.reward for r in rounds), 4)
            return SimulationTrace(
                strategy=strategy_name,  # type: ignore[arg-type]
                total_reward=total_reward,
                rounds=rounds,
            )

        traces = [
            run_strategy(primary_strategy),
            run_strategy("popularity"),
            run_strategy("greedy"),
        ]
        return SimulationResult(
            seed=seed,
            steps=steps,
            source=source,  # type: ignore[arg-type]
            model_version=model_version,
            environment_version="kion-pilot40-train-hist-v1",
            preferred_genre_ids=preferred,
            traces=traces,
        )

    def interactive_q_learning(
        self,
        profile: str,
        explicit_prefs: list[str],
        behavior_fav_ids: list[int],
        behavior_view_ids: list[int],
        history: list[InteractiveQStepIn],
    ) -> InteractiveQResponse:
        """Human-in-the-loop 5-step Q-learning directly querying trained qtable-v2."""
        resolved = self.resolve_profile_key(profile)
        behavior_inferred = self.infer_behavior_genres(behavior_fav_ids, behavior_view_ids)
        preferred, _src = self._active_preferences(resolved, explicit_prefs, behavior_inferred)

        feedback_rewards = {"low": 0.1, "medium": 0.5, "completed": 1.0}
        max_steps = 5

        if self.bundle.rl_artifact_dir is not None:
            from reinforcement.config import FEEDBACK_LEVELS, GENRE_IDS as RL_GENRE_IDS
            from reinforcement.service import load_artifacts

            rl_art = load_artifacts(self.bundle.rl_artifact_dir)
            stats = rl_art.stats
            qtable = rl_art.qtable
            rl_genres = tuple(RL_GENRE_IDS)

            rl_pref_candidates = [g for g in preferred if g in rl_genres]
            active_pref: Optional[str] = rl_pref_candidates[0] if rl_pref_candidates else None
            prev_genre: Optional[str] = None
            prev_feedback: str = "start"
            used_items: set[int] = set()
            enriched_history: list[InteractiveQHistoryItem] = []

            for idx, step_in in enumerate(history[:max_steps], start=1):
                used_items.add(step_in.item_id)
                reward = feedback_rewards[step_in.feedback]
                m_rec = self.bundle.movies_by_id.get(step_in.item_id)
                title_zh = m_rec.title_zh if m_rec else f"影片 {step_in.item_id}"
                g_label = GENRE_BY_ID.get(step_in.genre_id, (step_in.genre_id, step_in.genre_id, False, 999))[1]
                enriched_history.append(
                    InteractiveQHistoryItem(
                        step=idx,
                        item_id=step_in.item_id,
                        title_zh=title_zh,
                        genre_id=step_in.genre_id,
                        genre_label_zh=g_label,
                        feedback=step_in.feedback,
                        reward=reward,
                    )
                )
                prev_genre = step_in.genre_id if step_in.genre_id in rl_genres else prev_genre
                prev_feedback = step_in.feedback
                if active_pref is None and step_in.feedback == "completed" and step_in.genre_id in rl_genres:
                    active_pref = step_in.genre_id

            total_reward = round(sum(h.reward for h in enriched_history), 4)
            state_out = SimulationState(
                preferred_genre_id=active_pref,
                previous_genre_id=prev_genre,
                previous_feedback=prev_feedback,  # type: ignore[arg-type]
            )

            if len(enriched_history) >= max_steps or qtable is None:
                return InteractiveQResponse(
                    source="q_table" if qtable is not None else "rule_preview",
                    model_version=str(qtable.version) if qtable is not None else None,
                    environment_version=str(rl_art.metadata.get("environment_version", "kion-session-v2")),
                    current_step=min(max_steps, len(enriched_history)),
                    max_steps=max_steps,
                    finished=True,
                    total_reward=total_reward,
                    state=state_out,
                    q_values=[],
                    recommended_genre_id=None,
                    recommended_genre_label_zh=None,
                    recommended_movie=None,
                    history=enriched_history,
                )

            current_step = len(enriched_history) + 1
            pref_idx = 0 if active_pref is None else rl_genres.index(active_pref) + 1
            prev_idx = 0 if prev_genre is None else rl_genres.index(prev_genre) + 1
            fb_idx = FEEDBACK_LEVELS.index(prev_feedback)
            mdp_state = (current_step, pref_idx, prev_idx, fb_idx)

            # Determine available genres (those with remaining unrecommended movies in the RL catalog)
            available_actions: list[int] = []
            next_movie_for_action: dict[int, int] = {}
            for a_idx, gid in enumerate(rl_genres):
                ranked_ids = stats.items_by_genre[gid]
                for iid in ranked_ids:
                    if int(iid) not in used_items:
                        available_actions.append(a_idx)
                        next_movie_for_action[a_idx] = int(iid)
                        break

            q_vec = qtable.action_values(mdp_state)
            best_action_idx = qtable.best_action(mdp_state, available_actions)
            chosen_genre_id = rl_genres[best_action_idx]
            chosen_item_id = next_movie_for_action[best_action_idx]
            chosen_label = GENRE_BY_ID.get(chosen_genre_id, (chosen_genre_id, chosen_genre_id, False, 999))[1]

            q_values_out = [
                InteractiveQActionValue(
                    genre_id=gid,
                    label_zh=GENRE_BY_ID.get(gid, (gid, gid, False, 999))[1],
                    q_value=round(float(q_vec[a_idx]), 4),
                    available=(a_idx in next_movie_for_action),
                    is_chosen=(a_idx == best_action_idx),
                )
                for a_idx, gid in enumerate(rl_genres)
            ]

            return InteractiveQResponse(
                source="q_table",
                model_version=str(qtable.version),
                environment_version=str(rl_art.metadata.get("environment_version", "kion-session-v2")),
                current_step=current_step,
                max_steps=max_steps,
                finished=False,
                total_reward=total_reward,
                state=state_out,
                q_values=q_values_out,
                recommended_genre_id=chosen_genre_id,
                recommended_genre_label_zh=chosen_label,
                recommended_movie=self._cards.get(chosen_item_id),
                history=enriched_history,
            )

        # Fallback when RL artifacts are disabled/missing
        used_items = {h.item_id for h in history}
        enriched_history = []
        active_pref = preferred[0] if preferred else None
        prev_genre = None
        prev_feedback = "start"
        for idx, step_in in enumerate(history[:max_steps], start=1):
            m_rec = self.bundle.movies_by_id.get(step_in.item_id)
            enriched_history.append(
                InteractiveQHistoryItem(
                    step=idx,
                    item_id=step_in.item_id,
                    title_zh=m_rec.title_zh if m_rec else f"影片 {step_in.item_id}",
                    genre_id=step_in.genre_id,
                    genre_label_zh=GENRE_BY_ID.get(step_in.genre_id, (step_in.genre_id, step_in.genre_id, False, 999))[1],
                    feedback=step_in.feedback,
                    reward=feedback_rewards[step_in.feedback],
                )
            )
            prev_genre = step_in.genre_id
            prev_feedback = step_in.feedback
            if active_pref is None and step_in.feedback == "completed":
                active_pref = step_in.genre_id

        state_out = SimulationState(
            preferred_genre_id=active_pref,
            previous_genre_id=prev_genre,
            previous_feedback=prev_feedback,  # type: ignore[arg-type]
        )
        total_reward = round(sum(h.reward for h in enriched_history), 4)
        pool = [m for m in (self._pilot_movies or self.bundle.movies[:40]) if m.item_id not in used_items]
        if len(enriched_history) >= max_steps or not pool:
            return InteractiveQResponse(
                source="rule_preview",
                model_version=None,
                environment_version="kion-pilot40-train-hist-v1",
                current_step=min(max_steps, len(enriched_history)),
                max_steps=max_steps,
                finished=True,
                total_reward=total_reward,
                state=state_out,
                history=enriched_history,
            )
        chosen = max(pool, key=lambda m: (m.historical_completion_rate or 0.5, m.watch_count, -m.item_id))
        gid = chosen.genre_ids[0]
        return InteractiveQResponse(
            source="rule_preview",
            model_version=None,
            environment_version="kion-pilot40-train-hist-v1",
            current_step=len(enriched_history) + 1,
            max_steps=max_steps,
            finished=False,
            total_reward=total_reward,
            state=state_out,
            q_values=[],
            recommended_genre_id=gid,
            recommended_genre_label_zh=GENRE_BY_ID.get(gid, (gid, gid, False, 999))[1],
            recommended_movie=self._cards.get(chosen.item_id),
            history=enriched_history,
        )
