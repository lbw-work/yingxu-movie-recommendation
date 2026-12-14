"""FastAPI application entrypoint for Yingxu Movie Recommendation."""
from __future__ import annotations

from contextlib import asynccontextmanager
import csv
import io
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .catalog_loader import FEATURED_ITEM_IDS, LoadedCatalogBundle, load_catalog_bundle
from .config import Settings
from .db import Database
from .recommender import RecommendationService
from .schemas import (
    DatasetSummaryResponse,
    FavoriteItemOut,
    FavoritesListResponse,
    GenreListResponse,
    InteractiveQRequest,
    InteractiveQResponse,
    MovieDetail,
    MoviePageResponse,
    PreferencesPayload,
    ProfileId,
    ProfileWatchHistoryItem,
    ProfileWatchHistoryResponse,
    RealtimeSimilarResponse,
    RecentViewIn,
    RecentViewItemOut,
    RecentViewsResponse,
    RecommendationResult,
    SessionResponse,
    SimilarResult,
    SimulationRequest,
    SimulationResult,
    SplitStats,
    WatchInput,
)
from .security import (
    ApiError,
    generate_session_token,
    generate_visitor_id,
    hash_session_token,
    verify_same_origin,
)


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    db = Database(cfg.db_path, cfg.schema_path)
    state: dict[str, object] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        bundle = load_catalog_bundle(cfg)
        db.init_schema()
        db.sync_catalog(bundle)
        state["bundle"] = bundle
        state["recommender"] = RecommendationService(bundle)
        state["genre_ids"] = db.get_all_genre_ids()
        yield

    app = FastAPI(
        title="映序电影推荐 API",
        version="0.2.0",
        lifespan=lifespan,
    )

    def get_bundle() -> LoadedCatalogBundle:
        return state["bundle"]  # type: ignore[return-value]

    def get_recommender() -> RecommendationService:
        return state["recommender"]  # type: ignore[return-value]

    def require_visitor(request: Request) -> str:
        token = request.cookies.get(cfg.cookie_name)
        if not token:
            raise ApiError(401, "session_required", "缺少有效会话，请先初始化会话")
        visitor_id = db.find_visitor_by_token_hash(hash_session_token(token))
        if not visitor_id:
            raise ApiError(401, "session_invalid", "会话已失效，请重新建立会话")
        return visitor_id

    def optional_visitor(request: Request) -> Optional[str]:
        token = request.cookies.get(cfg.cookie_name)
        if not token:
            return None
        return db.find_visitor_by_token_hash(hash_session_token(token))

    def validate_genre_id(genre_id: Optional[str]) -> Optional[str]:
        if genre_id is None or genre_id == "":
            return None
        valid: set[str] = state["genre_ids"]  # type: ignore[assignment]
        if genre_id not in valid:
            raise ApiError(422, "invalid_genre_id", f"无效的题材编号：{genre_id}")
        return genre_id

    # --- Unified Error Handlers ---

    @app.exception_handler(ApiError)
    async def api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": exc.message},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []))
        msg = first.get("msg", "请求参数校验失败")
        return JSONResponse(
            status_code=422,
            content={"code": "validation_error", "message": f"{loc}: {msg}" if loc else msg},
        )

    # --- /api/v1 Endpoints ---

    @app.post("/api/v1/session", response_model=SessionResponse)
    def open_session(
        request: Request,
        response: Response,
        recommender: RecommendationService = Depends(get_recommender),
    ) -> SessionResponse:
        verify_same_origin(request)
        token = request.cookies.get(cfg.cookie_name)
        visitor_id = db.find_visitor_by_token_hash(hash_session_token(token)) if token else None
        if not visitor_id:
            visitor_id = generate_visitor_id()
            new_token = generate_session_token()
            db.create_visitor(visitor_id, hash_session_token(new_token))
            response.set_cookie(
                key=cfg.cookie_name,
                value=new_token,
                httponly=True,
                samesite="lax",
                secure=cfg.cookie_secure,
                max_age=cfg.cookie_max_age,
                path="/",
            )
        featured = db.get_movie_details_by_ids(list(FEATURED_ITEM_IDS))
        return SessionResponse(
            visitor_id=visitor_id,
            profiles=recommender.list_profile_options(),
            default_profile="new",
            featured_movies=featured,
        )

    @app.post("/api/v1/session/reset", status_code=204)
    def reset_profile_state(
        request: Request,
        profile: ProfileId = Query(default="new"),
        visitor_id: str = Depends(require_visitor),
    ) -> Response:
        verify_same_origin(request)
        db.reset_profile_state(visitor_id, profile)
        return Response(status_code=204)

    @app.get("/api/v1/genres", response_model=GenreListResponse)
    def list_genres() -> GenreListResponse:
        return GenreListResponse(items=db.list_genres())

    @app.get("/api/v1/movies", response_model=MoviePageResponse)
    def list_movies(
        q: Optional[str] = Query(default=None, max_length=100),
        genre_id: Optional[str] = Query(default=None),
        sort: Literal["hot", "year"] = Query(default="hot"),
        limit: int = Query(default=24, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> MoviePageResponse:
        checked_genre = validate_genre_id(genre_id)
        total, items = db.list_movies(q=q, genre_id=checked_genre, sort=sort, limit=limit, offset=offset)
        return MoviePageResponse(total=total, offset=offset, limit=limit, items=items)

    @app.get("/api/v1/movies/{item_id}", response_model=MovieDetail)
    def get_movie(
        item_id: int,
        request: Request,
        profile: ProfileId = Query(default="new"),
        bundle: LoadedCatalogBundle = Depends(get_bundle),
    ) -> MovieDetail:
        if item_id < 1:
            raise ApiError(422, "invalid_item_id", "影片编号必须为正整数")
        detail = db.get_movie_detail(item_id)
        if not detail:
            raise ApiError(404, "movie_not_found", "影片不存在")
        detail.runtime_minutes = bundle.movies_by_id[item_id].runtime_minutes
        visitor_id = optional_visitor(request)
        if visitor_id:
            saved = db.watch_records(visitor_id, profile, item_id)
            if saved:
                detail.runtime_minutes = saved[0].runtime_minutes
                detail.watched_minutes = saved[0].watched_minutes
        return detail

    @app.put("/api/v1/watches/{item_id}", status_code=204)
    def mark_watched(
        request: Request,
        item_id: int,
        payload: WatchInput,
        profile: ProfileId = Query(default="new"),
        visitor_id: str = Depends(require_visitor),
        bundle: LoadedCatalogBundle = Depends(get_bundle),
    ) -> Response:
        verify_same_origin(request)
        if item_id not in bundle.movies_by_id:
            raise ApiError(404, "movie_not_found", "影片不存在")
        if payload.watched_minutes > payload.runtime_minutes:
            raise ApiError(422, "invalid_progress", "观看时长不能超过影片总时长")
        if bundle.logistic_model is None:
            raise ApiError(503, "model_unavailable", "动态推荐模型暂不可用，请稍后再试")
        db.save_watch(visitor_id, profile, item_id, payload)
        return Response(status_code=204)

    @app.get("/api/v1/movies/{item_id}/similar", response_model=SimilarResult)
    def list_similar_movies(
        item_id: int,
        limit: int = Query(default=6, ge=1, le=39),
        recommender: RecommendationService = Depends(get_recommender),
    ) -> SimilarResult:
        if item_id < 1:
            raise ApiError(422, "invalid_item_id", "影片编号必须为正整数")
        result = recommender.similar_movies(item_id=item_id, limit=limit)
        if not result:
            raise ApiError(404, "movie_not_found", "影片不存在")
        return result

    @app.get("/api/v1/recommendations", response_model=RecommendationResult)
    def list_recommendations(
        request: Request,
        profile: ProfileId = Query(default="new"),
        q: Optional[str] = Query(default=None, max_length=100),
        genre_id: Optional[str] = Query(default=None),
        mode: Literal["recommended", "model", "popular"] = Query(default="recommended"),
        ranker: Literal["optimized", "baseline"] = Query(default="optimized"),
        exclude_watched: bool = Query(default=True),
        compare: bool = Query(default=False),
        limit: int = Query(default=24, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        recommender: RecommendationService = Depends(get_recommender),
    ) -> RecommendationResult:
        checked_genre = validate_genre_id(genre_id)
        visitor_id = optional_visitor(request)
        explicit_prefs = db.get_preferences(visitor_id, profile) if visitor_id else []
        fav_ids, view_ids = db.get_behavior_item_ids(visitor_id, profile) if visitor_id else ([], [])
        return recommender.recommend(
            profile=profile,
            explicit_prefs=explicit_prefs,
            records=db.watch_records(visitor_id, profile) if visitor_id else [],
            compare=compare,
            q=q,
            genre_id=checked_genre,
            mode=mode,
            ranker=ranker,
            exclude_watched=exclude_watched,
            limit=limit,
            offset=offset,
            behavior_fav_ids=fav_ids,
            behavior_view_ids=view_ids,
        )

    @app.get("/api/v1/recommendations/realtime-similar", response_model=RealtimeSimilarResponse)
    def get_realtime_similar(
        request: Request,
        profile: ProfileId = Query(default="new"),
        limit: int = Query(default=6, ge=1, le=24),
        recommender: RecommendationService = Depends(get_recommender),
    ) -> RealtimeSimilarResponse:
        visitor_id = optional_visitor(request)
        if not visitor_id:
            return RealtimeSimilarResponse(trigger=None, seed_movie=None, similar=None)
        fav_ids, view_ids = db.get_behavior_item_ids(visitor_id, profile)
        return recommender.realtime_similar(fav_ids, view_ids, limit=limit)

    @app.get("/api/v1/preferences", response_model=PreferencesPayload)
    def get_preferences(
        profile: ProfileId = Query(default="new"),
        visitor_id: str = Depends(require_visitor),
    ) -> PreferencesPayload:
        return PreferencesPayload(genre_ids=db.get_preferences(visitor_id, profile))

    @app.put("/api/v1/preferences", status_code=204)
    def replace_preferences(
        request: Request,
        payload: PreferencesPayload,
        profile: ProfileId = Query(default="new"),
        visitor_id: str = Depends(require_visitor),
    ) -> Response:
        verify_same_origin(request)
        valid: set[str] = state["genre_ids"]  # type: ignore[assignment]
        invalid = [g for g in payload.genre_ids if g not in valid]
        if invalid:
            raise ApiError(422, "invalid_genre_id", f"包含无效题材编号：{', '.join(invalid)}")
        db.replace_preferences(visitor_id, profile, payload.genre_ids)
        return Response(status_code=204)

    @app.get("/api/v1/favorites", response_model=FavoritesListResponse)
    def list_favorites(
        profile: ProfileId = Query(default="new"),
        visitor_id: str = Depends(require_visitor),
    ) -> FavoritesListResponse:
        event_count, rows = db.list_favorites(visitor_id, profile)
        return FavoritesListResponse(
            event_count=event_count,
            items=[FavoriteItemOut(movie=card, created_at=created_at) for card, created_at in rows],
        )

    @app.put("/api/v1/favorites/{item_id}", status_code=204)
    def add_favorite(
        request: Request,
        item_id: int,
        profile: ProfileId = Query(default="new"),
        visitor_id: str = Depends(require_visitor),
    ) -> Response:
        verify_same_origin(request)
        if item_id < 1 or not db.movie_exists(item_id):
            raise ApiError(404, "movie_not_found", "影片不存在")
        db.set_favorite(visitor_id, profile, item_id, favorited=True)
        return Response(status_code=204)

    @app.delete("/api/v1/favorites/{item_id}", status_code=204)
    def remove_favorite(
        request: Request,
        item_id: int,
        profile: ProfileId = Query(default="new"),
        visitor_id: str = Depends(require_visitor),
    ) -> Response:
        verify_same_origin(request)
        if item_id < 1 or not db.movie_exists(item_id):
            raise ApiError(404, "movie_not_found", "影片不存在")
        db.set_favorite(visitor_id, profile, item_id, favorited=False)
        return Response(status_code=204)

    @app.get("/api/v1/favorites/events.csv")
    def export_favorite_events(
        profile: ProfileId = Query(default="new"),
        visitor_id: str = Depends(require_visitor),
    ) -> PlainTextResponse:
        events = db.list_favorite_events(visitor_id, profile)
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\r\n")
        writer.writerow(["visitor_id", "profile", "item_id", "event_type", "occurred_at"])
        for ev in events:
            writer.writerow(
                [ev["visitor_id"], ev["profile"], ev["item_id"], ev["event_type"], ev["occurred_at"]]
            )
        return PlainTextResponse(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="yingxu-favorites-{profile}.csv"'},
        )

    @app.get("/api/v1/history", response_model=RecentViewsResponse)
    def list_recent_views(
        profile: ProfileId = Query(default="new"),
        visitor_id: str = Depends(require_visitor),
    ) -> RecentViewsResponse:
        rows = db.list_recent_views(visitor_id, profile)
        return RecentViewsResponse(
            items=[RecentViewItemOut(movie=card, last_viewed_at=ts) for card, ts in rows]
        )

    @app.post("/api/v1/history", status_code=204)
    def record_movie_view(
        request: Request,
        payload: RecentViewIn,
        profile: ProfileId = Query(default="new"),
        visitor_id: str = Depends(require_visitor),
    ) -> Response:
        verify_same_origin(request)
        if not db.movie_exists(payload.item_id):
            raise ApiError(404, "movie_not_found", "影片不存在")
        db.record_view(visitor_id, profile, payload.item_id)
        return Response(status_code=204)

    @app.get("/api/v1/profiles/{profile}/watch-history", response_model=ProfileWatchHistoryResponse)
    def get_profile_watch_history(
        request: Request,
        profile: ProfileId,
        bundle: LoadedCatalogBundle = Depends(get_bundle),
        recommender: RecommendationService = Depends(get_recommender),
    ) -> ProfileWatchHistoryResponse:
        resolved = recommender.resolve_profile_key(profile)
        dp = bundle.demo_profiles[resolved]
        items: list[ProfileWatchHistoryItem] = []
        for row in dp.history:
            card = recommender.get_card(int(row["item_id"]))
            if card:
                items.append(
                    ProfileWatchHistoryItem(
                        movie=card,
                        last_watch_dt=str(row["last_watch_dt"]),
                        watched_pct=float(row["watched_pct"]),
                        total_dur=int(row["total_dur"]),
                    )
                )
        visitor_id = optional_visitor(request)
        records = db.watch_records(visitor_id, profile) if visitor_id else []
        return ProfileWatchHistoryResponse(
            profile=recommender.get_profile_option(resolved),
            items=items,
            personal=list(recommender.latest_watches(records).values()),
        )

    @app.get("/api/v1/experiments/dataset", response_model=DatasetSummaryResponse)
    def get_dataset_summary(
        bundle: LoadedCatalogBundle = Depends(get_bundle),
        recommender: RecommendationService = Depends(get_recommender),
    ) -> DatasetSummaryResponse:
        def to_split(key: str) -> SplitStats:
            s = bundle.splits.get(key) or {}
            return SplitStats(
                rows=int(s.get("rows", 0)),
                users=int(s.get("users", 0)),
                movies=int(s.get("movies", 0)),
                first_date=s.get("first_date"),
                last_date=s.get("last_date"),
            )

        return DatasetSummaryResponse(
            movie_count=len(bundle.movies),
            watch_rows=bundle.all_watch_rows,
            as_of=bundle.as_of,
            model_version=bundle.model_version,
            cold_start_ranker_available=bundle.cold_start_ranker is not None,
            clustering_available=bundle.clustering is not None,
            clustering_k=bundle.clustering.k if bundle.clustering else None,
            clustering_silhouette=bundle.clustering.silhouette if bundle.clustering else None,
            q_table_available=bundle.rl_artifact_dir is not None,
            q_model_version=bundle.rl_model_version,
            q_environment_version=bundle.rl_environment_version,
            train=to_split("train"),
            validation=to_split("validation"),
            test=to_split("test"),
            evaluation=bundle.evaluation,
            rl_evaluation=bundle.rl_evaluation,
            pilot_movies=recommender.get_pilot_cards(),
        )

    @app.post("/api/v1/experiments/q-learning", response_model=SimulationResult)
    def simulate_q_learning(
        request: Request,
        payload: SimulationRequest,
        profile: ProfileId = Query(default="new"),
        recommender: RecommendationService = Depends(get_recommender),
    ) -> SimulationResult:
        verify_same_origin(request)
        visitor_id = optional_visitor(request)
        explicit_prefs = db.get_preferences(visitor_id, profile) if visitor_id else []
        return recommender.simulate_q_learning(
            profile=profile,
            explicit_prefs=explicit_prefs,
            seed=payload.seed,
            steps=payload.steps,
        )

    @app.post("/api/v1/experiments/q-learning/interactive", response_model=InteractiveQResponse)
    def interactive_q_learning(
        request: Request,
        payload: InteractiveQRequest,
        profile: ProfileId = Query(default="new"),
        recommender: RecommendationService = Depends(get_recommender),
    ) -> InteractiveQResponse:
        verify_same_origin(request)
        visitor_id = optional_visitor(request)
        explicit_prefs = db.get_preferences(visitor_id, profile) if visitor_id else []
        fav_ids, view_ids = db.get_behavior_item_ids(visitor_id, profile) if visitor_id else ([], [])
        return recommender.interactive_q_learning(
            profile=profile,
            explicit_prefs=explicit_prefs,
            behavior_fav_ids=fav_ids,
            behavior_view_ids=view_ids,
            history=payload.history,
        )

    # --- Static Assets & Frontend Mount ---

    poster_dir = (
        cfg.full_catalog_dir / "posters"
        if cfg.use_full_catalog and (cfg.full_catalog_dir / "posters").is_dir()
        else cfg.pilot_data_dir / "posters"
    )
    if poster_dir.is_dir():
        app.mount("/posters", StaticFiles(directory=str(poster_dir)), name="posters")

    if cfg.frontend_assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(cfg.frontend_assets_dir)), name="assets")

    if cfg.frontend_app_dir.is_dir():
        @app.middleware("http")
        async def no_cache_frontend(request: Request, call_next):
            response = await call_next(request)
            if request.url.path == "/" or request.url.path.startswith("/app/"):
                response.headers["Cache-Control"] = "no-store"
            return response

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(cfg.frontend_app_dir / "index.html")

        app.mount("/app", StaticFiles(directory=str(cfg.frontend_app_dir)), name="frontend-app")

    return app


app = create_app()
