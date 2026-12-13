"""Reinforcement-learning part of the Yingxu movie recommender.

Public entry points:

* :mod:`reinforcement.train` trains the Q table and writes reproducibility artifacts.
* :mod:`reinforcement.service` exposes ``simulate_experiment`` for the FastAPI backend.
"""

from .config import ENVIRONMENT_VERSION, GENRE_IDS, GENRE_LABELS, MODEL_VERSION

__all__ = [
    "ENVIRONMENT_VERSION",
    "GENRE_IDS",
    "GENRE_LABELS",
    "MODEL_VERSION",
]
