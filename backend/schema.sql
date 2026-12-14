-- Run on a fresh database. Enable foreign_keys on every server connection.
PRAGMA foreign_keys = ON;

BEGIN;

CREATE TABLE IF NOT EXISTS movies (
    item_id INTEGER PRIMARY KEY CHECK (item_id > 0),
    tmdb_id INTEGER,
    imdb_id TEXT,
    title_zh TEXT NOT NULL,
    title_en TEXT NOT NULL,
    title_original TEXT NOT NULL DEFAULT '',
    release_year INTEGER,
    synopsis_zh TEXT NOT NULL,
    synopsis_en TEXT NOT NULL,
    poster_path TEXT NOT NULL,
    has_poster INTEGER NOT NULL DEFAULT 1 CHECK (has_poster IN (0, 1)),
    hero_path TEXT,
    watch_count INTEGER NOT NULL DEFAULT 0 CHECK (watch_count >= 0),
    historical_completion_rate REAL,
    is_pilot40 INTEGER NOT NULL DEFAULT 0 CHECK (is_pilot40 IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_movies_watch_count
    ON movies (watch_count DESC, item_id ASC);

CREATE INDEX IF NOT EXISTS idx_movies_release_year
    ON movies (release_year DESC, watch_count DESC, item_id ASC);

CREATE TABLE IF NOT EXISTS genres (
    genre_id TEXT PRIMARY KEY NOT NULL,
    label_zh TEXT NOT NULL UNIQUE,
    is_preference_option INTEGER NOT NULL DEFAULT 0 CHECK (is_preference_option IN (0, 1)),
    display_order INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS movie_genres (
    item_id INTEGER NOT NULL REFERENCES movies(item_id) ON DELETE CASCADE,
    genre_id TEXT NOT NULL REFERENCES genres(genre_id),
    position INTEGER NOT NULL CHECK (position >= 0),
    PRIMARY KEY (item_id, genre_id),
    UNIQUE (item_id, position)
);

CREATE INDEX IF NOT EXISTS idx_movie_genres_by_genre
    ON movie_genres (genre_id, item_id);

-- visitor_id is safe to export. The browser receives a separate random session token.
CREATE TABLE IF NOT EXISTS visitors (
    visitor_id TEXT PRIMARY KEY NOT NULL,
    session_token_hash TEXT NOT NULL UNIQUE CHECK (length(session_token_hash) = 64),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS visitor_preferences (
    visitor_id TEXT NOT NULL REFERENCES visitors(visitor_id) ON DELETE CASCADE,
    profile TEXT NOT NULL CHECK (profile IN (
        'new', 'history',
        'history-scifi', 'history-animation', 'history-action',
        'history-comedy', 'history-drama'
    )),
    genre_id TEXT NOT NULL REFERENCES genres(genre_id),
    PRIMARY KEY (visitor_id, profile, genre_id)
);

CREATE TABLE IF NOT EXISTS favorites (
    visitor_id TEXT NOT NULL REFERENCES visitors(visitor_id) ON DELETE CASCADE,
    profile TEXT NOT NULL CHECK (profile IN (
        'new', 'history',
        'history-scifi', 'history-animation', 'history-action',
        'history-comedy', 'history-drama'
    )),
    item_id INTEGER NOT NULL REFERENCES movies(item_id),
    created_at TEXT NOT NULL,
    PRIMARY KEY (visitor_id, profile, item_id)
);

CREATE INDEX IF NOT EXISTS idx_favorites_by_time
    ON favorites (visitor_id, profile, created_at DESC, item_id);

CREATE TABLE IF NOT EXISTS favorite_events (
    event_id INTEGER PRIMARY KEY,
    visitor_id TEXT NOT NULL REFERENCES visitors(visitor_id) ON DELETE CASCADE,
    profile TEXT NOT NULL CHECK (profile IN (
        'new', 'history',
        'history-scifi', 'history-animation', 'history-action',
        'history-comedy', 'history-drama'
    )),
    item_id INTEGER NOT NULL REFERENCES movies(item_id),
    event_type TEXT NOT NULL CHECK (event_type IN ('favorite_add', 'favorite_remove')),
    occurred_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_favorite_events_by_time
    ON favorite_events (visitor_id, profile, occurred_at, event_id);

CREATE TABLE IF NOT EXISTS recent_views (
    visitor_id TEXT NOT NULL REFERENCES visitors(visitor_id) ON DELETE CASCADE,
    profile TEXT NOT NULL CHECK (profile IN (
        'new', 'history',
        'history-scifi', 'history-animation', 'history-action',
        'history-comedy', 'history-drama'
    )),
    item_id INTEGER NOT NULL REFERENCES movies(item_id),
    last_viewed_at TEXT NOT NULL,
    PRIMARY KEY (visitor_id, profile, item_id)
);

CREATE INDEX IF NOT EXISTS idx_recent_views_by_time
    ON recent_views (visitor_id, profile, last_viewed_at DESC, item_id);

-- Keep revisions so the lab can replay the state immediately before the last edit.
CREATE TABLE IF NOT EXISTS watch_records (
    record_id INTEGER PRIMARY KEY,
    visitor_id TEXT NOT NULL REFERENCES visitors(visitor_id) ON DELETE CASCADE,
    profile TEXT NOT NULL,
    item_id INTEGER NOT NULL REFERENCES movies(item_id),
    watched_minutes INTEGER NOT NULL CHECK (watched_minutes BETWEEN 1 AND runtime_minutes),
    runtime_minutes INTEGER NOT NULL CHECK (runtime_minutes > 0),
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_watch_records_by_profile
    ON watch_records (visitor_id, profile, record_id);

COMMIT;
