// Fetch wrapper for /api/v1 with per-movie serialized favorite mutations.

const API_BASE = '/api/v1';

class ApiClientError extends Error {
  constructor(status, code, message) {
    super(message || `请求失败 (${status})`);
    this.status = status;
    this.code = code || 'request_failed';
  }
}

async function request(path, options = {}) {
  const { method = 'GET', params, body } = options;
  const url = new URL(`${API_BASE}${path}`, window.location.origin);
  if (params) {
    for (const [key, value] of Object.entries(params)) {
      if (value !== undefined && value !== null && value !== '') {
        url.searchParams.set(key, String(value));
      }
    }
  }
  const init = {
    method,
    credentials: 'same-origin',
    headers: {},
  };
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  const res = await fetch(url.toString(), init);
  if (res.status === 204) return null;

  const contentType = res.headers.get('content-type') || '';
  const data = contentType.includes('application/json') ? await res.json() : await res.text();
  if (!res.ok) {
    const code = typeof data === 'object' && data ? data.code : 'http_error';
    const msg = typeof data === 'object' && data ? data.message : `请求失败 (${res.status})`;
    throw new ApiClientError(res.status, code, msg);
  }
  return data;
}

// Per-(profile, item_id) promise chain so rapid toggles commit strictly in order.
const favoriteQueues = new Map();

function enqueueFavorite(profile, itemId, task) {
  const key = `${profile}:${itemId}`;
  const prev = favoriteQueues.get(key) || Promise.resolve();
  const next = prev.catch(() => {}).then(task);
  favoriteQueues.set(key, next);
  next.finally(() => {
    if (favoriteQueues.get(key) === next) favoriteQueues.delete(key);
  });
  return next;
}

export const api = {
  openSession() {
    return request('/session', { method: 'POST' });
  },
  resetProfile(profile) {
    return request('/session/reset', {
      method: 'POST',
      params: { profile },
    });
  },
  listGenres() {
    return request('/genres');
  },
  listMovies({ q, genreId, sort = 'hot', limit = 24, offset = 0 } = {}) {
    return request('/movies', {
      params: { q, genre_id: genreId, sort, limit, offset },
    });
  },
  getMovie(itemId, profile) {
    return request(`/movies/${itemId}`, { params: { profile } });
  },
  markWatched(profile, itemId, watchedMinutes, runtimeMinutes) {
    return request(`/watches/${itemId}`, {
      method: 'PUT',
      params: { profile },
      body: { watched_minutes: watchedMinutes, runtime_minutes: runtimeMinutes },
    });
  },
  listSimilar(itemId, limit = 6) {
    return request(`/movies/${itemId}/similar`, { params: { limit } });
  },
  listRecommendations({
    profile = 'new',
    q,
    genreId,
    mode = 'recommended',
    ranker = 'optimized',
    excludeWatched = true,
    compare = false,
    limit = 24,
    offset = 0,
  } = {}) {
    return request('/recommendations', {
      params: {
        profile,
        q,
        genre_id: genreId,
        mode,
        ranker,
        exclude_watched: excludeWatched,
        compare,
        limit,
        offset,
      },
    });
  },
  getPreferences(profile) {
    return request('/preferences', { params: { profile } });
  },
  replacePreferences(profile, genreIds) {
    return request('/preferences', {
      method: 'PUT',
      params: { profile },
      body: { genre_ids: genreIds },
    });
  },
  listFavorites(profile) {
    return request('/favorites', { params: { profile } });
  },
  setFavorite(profile, itemId, favorited) {
    return enqueueFavorite(profile, itemId, () =>
      request(`/favorites/${itemId}`, {
        method: favorited ? 'PUT' : 'DELETE',
        params: { profile },
      })
    );
  },
  exportEventsUrl(profile) {
    return `${API_BASE}/favorites/events.csv?profile=${encodeURIComponent(profile)}`;
  },
  listHistory(profile) {
    return request('/history', { params: { profile } });
  },
  recordView(profile, itemId) {
    return request('/history', {
      method: 'POST',
      params: { profile },
      body: { item_id: itemId },
    });
  },
  getProfileWatchHistory(profile) {
    return request(`/profiles/${encodeURIComponent(profile)}/watch-history`);
  },
  getDatasetSummary() {
    return request('/experiments/dataset');
  },
  simulateQ(profile, seed, steps) {
    return request('/experiments/q-learning', {
      method: 'POST',
      params: { profile },
      body: { seed, steps },
    });
  },
  getRealtimeSimilar(profile, limit = 6) {
    return request('/recommendations/realtime-similar', {
      params: { profile, limit },
    });
  },
  interactiveQ(profile, history = []) {
    return request('/experiments/q-learning/interactive', {
      method: 'POST',
      params: { profile },
      body: { history },
    });
  },
};
