-- Run on a fresh database. Enable foreign_keys on every server connection.
PRAGMA foreign_keys = ON;

BEGIN;

CREATE TABLE IF NOT EXISTS movies (
    item_id INTEGER PRIMARY KEY CHECK (item_id > 0),
    tmdb_id INTEGER NOT NULL UNIQUE,
    imdb_id TEXT NOT NULL UNIQUE,
    title_zh TEXT NOT NULL,
    title_en TEXT NOT NULL,
    release_year INTEGER NOT NULL,
    synopsis_zh TEXT NOT NULL,
    synopsis_en TEXT NOT NULL,
    poster_path TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS genres (
    genre_id TEXT PRIMARY KEY NOT NULL,
    label_zh TEXT NOT NULL UNIQUE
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
    profile TEXT NOT NULL CHECK (profile IN ('new', 'history')),
    genre_id TEXT NOT NULL REFERENCES genres(genre_id),
    PRIMARY KEY (visitor_id, profile, genre_id)
);

CREATE TABLE IF NOT EXISTS favorites (
    visitor_id TEXT NOT NULL REFERENCES visitors(visitor_id) ON DELETE CASCADE,
    profile TEXT NOT NULL CHECK (profile IN ('new', 'history')),
    item_id INTEGER NOT NULL REFERENCES movies(item_id),
    created_at TEXT NOT NULL,
    PRIMARY KEY (visitor_id, profile, item_id)
);

CREATE INDEX IF NOT EXISTS idx_favorites_by_time
    ON favorites (visitor_id, profile, created_at DESC, item_id);

CREATE TABLE IF NOT EXISTS favorite_events (
    event_id INTEGER PRIMARY KEY,
    visitor_id TEXT NOT NULL REFERENCES visitors(visitor_id) ON DELETE CASCADE,
    profile TEXT NOT NULL CHECK (profile IN ('new', 'history')),
    item_id INTEGER NOT NULL REFERENCES movies(item_id),
    event_type TEXT NOT NULL CHECK (event_type IN ('favorite_add', 'favorite_remove')),
    occurred_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_favorite_events_by_time
    ON favorite_events (visitor_id, profile, occurred_at, event_id);

CREATE TABLE IF NOT EXISTS recent_views (
    visitor_id TEXT NOT NULL REFERENCES visitors(visitor_id) ON DELETE CASCADE,
    profile TEXT NOT NULL CHECK (profile IN ('new', 'history')),
    item_id INTEGER NOT NULL REFERENCES movies(item_id),
    last_viewed_at TEXT NOT NULL,
    PRIMARY KEY (visitor_id, profile, item_id)
);

CREATE INDEX IF NOT EXISTS idx_recent_views_by_time
    ON recent_views (visitor_id, profile, last_viewed_at DESC, item_id);

COMMIT;
