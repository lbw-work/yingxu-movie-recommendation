"""Shared constants and default paths for the reinforcement-learning module.

The module is self-contained: it only reads the frozen movie catalog and the
KION training split that are already committed to the repository.
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
DATA_DIR = REPO_ROOT / "data"
DEFAULT_ARTIFACT_DIR = PACKAGE_DIR / "artifacts"

# The seven primary genres of the frozen 40-movie catalog.
# Order is part of the artifact contract: it fixes action indices and tie-breaks.
GENRE_LABELS = {
    "action": "动作",
    "adventure": "冒险",
    "animation": "动画",
    "comedy": "喜剧",
    "drama": "剧情",
    "sci-fi": "科幻",
    "thriller": "惊悚",
}
GENRE_IDS = tuple(GENRE_LABELS)

# ``movies.json`` stores the audited TMDB primary genre in title case.
AUDIT_GENRE_TO_ID = {
    "Action": "action",
    "Adventure": "adventure",
    "Animation": "animation",
    "Comedy": "comedy",
    "Drama": "drama",
    "Sci-Fi": "sci-fi",
    "Thriller": "thriller",
}

# Feedback buckets used by the state. ``start`` is only used before step 1.
FEEDBACK_LEVELS = ("start", "low", "medium", "completed")
FEEDBACK_TO_INDEX = {name: index for index, name in enumerate(FEEDBACK_LEVELS)}
FEEDBACK_THRESHOLDS = (20.0, 80.0)

HORIZON = 5
PCT_BINS = 101  # watched_pct is an integer percentage in [0, 100]

MODEL_VERSION = "qtable-v2"
ENVIRONMENT_VERSION = "kion-session-v2"
GENRE_CATALOG_VERSION = "genre-catalog-v1"

# Empirical-Bayes shrinkage towards the movie marginal. The two-way
# (preference x movie) table borrows from the movie distribution, and the
# three-way (preference x previous feedback x movie) table borrows from the
# two-way table. This is the smooth version of the README's "fall back to the
# movie marginal when a group is too small" rule.
PREFERENCE_SHRINKAGE = 20.0
FEEDBACK_SHRINKAGE = 30.0

DEFAULT_COLD_START_PROB = 0.5
DEFAULT_EPISODES = 50000
DEFAULT_ALPHA = 0.15
DEFAULT_GAMMA = 0.9
DEFAULT_EPSILON_START = 0.3
DEFAULT_EPSILON_END = 0.01
DEFAULT_TRAIN_SEED = 7
DEFAULT_EVAL_EPISODES = 5000
DEFAULT_EVAL_SEED = 1000

DEFAULT_HISTORY_PREFERRED_GENRE_ID = "action"
