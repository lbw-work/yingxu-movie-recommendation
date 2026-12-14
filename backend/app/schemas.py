"""Pydantic schemas and error helpers matching backend/openapi.yaml."""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


ProfileId = Literal[
    "new",
    "history",
    "history-scifi",
    "history-animation",
    "history-action",
    "history-comedy",
    "history-drama",
]

VALID_PROFILES: tuple[str, ...] = (
    "new",
    "history",
    "history-scifi",
    "history-animation",
    "history-action",
    "history-comedy",
    "history-drama",
)


class ErrorResponse(BaseModel):
    code: str
    message: str


class GenreOut(BaseModel):
    genre_id: str
    label_zh: str
    is_preference_option: bool = False


class GenreListResponse(BaseModel):
    items: list[GenreOut]


class MovieCard(BaseModel):
    item_id: int
    title_zh: str
    title_en: str
    release_year: Optional[int] = None
    poster_url: str
    has_poster: bool = True
    hero_url: Optional[str] = None
    synopsis_zh: str
    watch_count: int = 0
    historical_completion_rate: Optional[float] = None
    genres: list[GenreOut]


class MovieDetail(MovieCard):
    synopsis_en: str
    tmdb_url: Optional[str] = None
    runtime_minutes: Optional[int] = None
    watched_minutes: Optional[int] = None


class WatchInput(BaseModel):
    watched_minutes: int = Field(strict=True, ge=1, le=1440)
    runtime_minutes: int = Field(strict=True, ge=1, le=1440)


class WatchRecord(WatchInput):
    item_id: int
    title_zh: str
    recorded_at: str


class MoviePageResponse(BaseModel):
    total: int
    offset: int
    limit: int
    items: list[MovieCard]


class ProfileOption(BaseModel):
    id: ProfileId
    label: str
    genre_id: Optional[str] = None
    genre_label_zh: Optional[str] = None
    history_count: int = 0
    completed_count: int = 0
    genre_completed_count: int = 0
    default_preferred_genre_ids: list[str] = Field(default_factory=list)


class SessionResponse(BaseModel):
    visitor_id: str
    profiles: list[ProfileOption]
    default_profile: ProfileId = "new"
    featured_movies: list[MovieDetail]


class PreferencesPayload(BaseModel):
    genre_ids: list[str] = Field(default_factory=list)


class FavoriteItemOut(BaseModel):
    movie: MovieCard
    created_at: str


class FavoritesListResponse(BaseModel):
    event_count: int
    items: list[FavoriteItemOut]


class RecentViewIn(BaseModel):
    item_id: int = Field(ge=1)


class RecentViewItemOut(BaseModel):
    movie: MovieCard
    last_viewed_at: str


class RecentViewsResponse(BaseModel):
    items: list[RecentViewItemOut]


class ProfileWatchHistoryItem(BaseModel):
    movie: MovieCard
    last_watch_dt: str
    watched_pct: float
    total_dur: int


class ProfileWatchHistoryResponse(BaseModel):
    profile: ProfileOption
    items: list[ProfileWatchHistoryItem]
    personal: list[WatchRecord] = Field(default_factory=list)


class GenreDistributionItem(BaseModel):
    genre_id: str
    label_zh: str
    count: int


class RecommendationItemOut(BaseModel):
    movie: MovieCard
    completion_probability: Optional[float] = None
    previous_probability: Optional[float] = None
    historical_completion_rate: Optional[float] = None
    watch_count: int = 0


class RecommendationResult(BaseModel):
    total: int
    offset: int
    limit: int
    source: Literal["logistic", "popularity"]
    model_version: Optional[str] = None
    ranker_mode: Literal["optimized", "baseline"] = "optimized"
    preference_source: Literal["explicit", "realtime_behavior", "profile_default", "none"] = "none"
    active_preferred_genre_ids: list[str] = Field(default_factory=list)
    behavior_inferred_genre_ids: list[str] = Field(default_factory=list)
    behavior_favorite_count: int = 0
    behavior_view_count: int = 0
    page_interest_matches: int = 0
    page_genre_distribution: list[GenreDistributionItem] = Field(default_factory=list)
    items: list[RecommendationItemOut]
    personal_watch_count: int = 0
    last_watch: Optional[WatchRecord] = None
    previous_watch: Optional[WatchRecord] = None
    was_cold_start: bool = False
    before_items: Optional[list[RecommendationItemOut]] = None


class SimilarItemOut(BaseModel):
    movie: MovieCard
    similarity: Optional[float] = None
    shared_genre_ids: list[str] = Field(default_factory=list)


class SimilarResult(BaseModel):
    source: Literal["kmeans_cosine", "genre_rule"]
    model_version: Optional[str] = None
    cluster_id: Optional[int] = None
    cluster_size: Optional[int] = None
    k: Optional[int] = None
    silhouette: Optional[float] = None
    representative_item_ids: list[int] = Field(default_factory=list)
    representative_titles: list[str] = Field(default_factory=list)
    items: list[SimilarItemOut]


class SplitStats(BaseModel):
    rows: int
    users: int
    movies: int = 0
    first_date: Optional[str] = None
    last_date: Optional[str] = None


class DatasetSummaryResponse(BaseModel):
    movie_count: int
    watch_rows: int
    as_of: str
    model_version: Optional[str] = None
    cold_start_ranker_available: bool = False
    clustering_available: bool = False
    clustering_k: Optional[int] = None
    clustering_silhouette: Optional[float] = None
    q_table_available: bool = False
    q_model_version: Optional[str] = None
    q_environment_version: Optional[str] = None
    train: SplitStats
    validation: SplitStats
    test: SplitStats
    evaluation: dict[str, Any] = Field(default_factory=dict)
    rl_evaluation: dict[str, Any] = Field(default_factory=dict)
    pilot_movies: list[MovieCard] = Field(default_factory=list)


class SimulationRequest(BaseModel):
    seed: int = Field(ge=0, le=4294967295)
    steps: int = Field(ge=1, le=5)


class SimulationState(BaseModel):
    preferred_genre_id: Optional[str] = None
    previous_genre_id: Optional[str] = None
    previous_feedback: Literal["start", "low", "medium", "completed"]


class SimulationRound(BaseModel):
    step: int
    state: SimulationState
    genre_id: str
    genre_label_zh: str
    item_id: int
    title_zh: str
    watched_pct: float
    reward: float


class SimulationTrace(BaseModel):
    strategy: Literal["q_policy", "rule_preview", "popularity", "greedy"]
    total_reward: float
    rounds: list[SimulationRound]


class RealtimeSimilarResponse(BaseModel):
    trigger: Optional[Literal["favorite", "recent_view"]] = None
    seed_movie: Optional[MovieCard] = None
    similar: Optional[SimilarResult] = None


class InteractiveQStepIn(BaseModel):
    item_id: int = Field(ge=1)
    genre_id: str
    feedback: Literal["low", "medium", "completed"]


class InteractiveQRequest(BaseModel):
    history: list[InteractiveQStepIn] = Field(default_factory=list, max_length=5)


class InteractiveQActionValue(BaseModel):
    genre_id: str
    label_zh: str
    q_value: float
    available: bool = True
    is_chosen: bool = False


class InteractiveQHistoryItem(BaseModel):
    step: int
    item_id: int
    title_zh: str
    genre_id: str
    genre_label_zh: str
    feedback: Literal["low", "medium", "completed"]
    reward: float


class InteractiveQResponse(BaseModel):
    source: Literal["q_table", "rule_preview"]
    model_version: Optional[str] = None
    environment_version: str
    current_step: int
    max_steps: int = 5
    finished: bool = False
    total_reward: float = 0.0
    state: SimulationState
    q_values: list[InteractiveQActionValue] = Field(default_factory=list)
    recommended_genre_id: Optional[str] = None
    recommended_genre_label_zh: Optional[str] = None
    recommended_movie: Optional[MovieCard] = None
    history: list[InteractiveQHistoryItem] = Field(default_factory=list)


class SimulationResult(BaseModel):
    seed: int
    steps: int
    source: Literal["q_table", "rule_preview"]
    model_version: Optional[str] = None
    environment_version: str
    preferred_genre_ids: list[str] = Field(default_factory=list)
    traces: list[SimulationTrace]
