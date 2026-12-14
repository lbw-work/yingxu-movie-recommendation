"""Configuration for the Yingxu FastAPI backend."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    repo_root: Path = REPO_ROOT
    db_path: Path = REPO_ROOT / "artifacts" / "app.sqlite3"
    schema_path: Path = REPO_ROOT / "backend" / "schema.sql"
    full_catalog_dir: Path = REPO_ROOT / "artifacts" / "kion_all_films"
    pilot_data_dir: Path = REPO_ROOT / "data"
    logistic_model_path: Path = REPO_ROOT / "artifacts" / "logistic-all-films-calibrated" / "model.joblib"
    cold_start_ranker_path: Path = (
        REPO_ROOT
        / "artifacts"
        / "recsys-night-20261208"
        / "production-proxy"
        / "full_ui_eight_tags_tag_model.npz"
    )
    clustering_results_path: Path = REPO_ROOT / "models" / "clustering" / "results.json"
    rl_artifact_dir: Path = REPO_ROOT / "reinforcement" / "artifacts"
    frontend_app_dir: Path = REPO_ROOT / "frontend" / "app"
    frontend_assets_dir: Path = REPO_ROOT / "frontend" / "assets"
    cookie_name: str = "yingxu_session"
    cookie_secure: bool = False
    cookie_max_age: int = 60 * 60 * 24 * 30  # 30 days
    enable_models: bool = True
    use_full_catalog: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        db_env = os.environ.get("YINGXU_DB_PATH")
        secure_env = os.environ.get("YINGXU_COOKIE_SECURE", "").lower() in {"1", "true", "yes"}
        return cls(
            db_path=Path(db_env) if db_env else cls.db_path,
            cookie_secure=secure_env,
        )
