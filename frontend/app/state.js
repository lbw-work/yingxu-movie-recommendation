// Centralized client state for the Yingxu full-stack web app.

export const state = {
  visitorId: '',
  profiles: [],
  profilesById: new Map(),
  featuredMovies: [],
  genres: [],
  genresById: new Map(),
  preferenceGenres: [],
  dataset: null,

  profile: 'new',
  preferences: [],
  favoriteIds: new Set(),
  favoritesEventCount: 0,
  prefDraft: [],

  // Discover state
  slide: 0,
  filterGenreId: '',
  search: '',
  order: 'recommended', // recommended | hot | year
  catalogPage: 1,
  pageSize: 24,

  // Collection state
  shelfTab: 'favorites', // favorites | history

  // Lab state
  labTab: 'logistic', // logistic | clusters | q
  labOrder: 'recommended', // recommended | model | popular
  labRanker: 'optimized', // optimized | baseline
  labPage: 1,
  clusterMovieId: 12841,
  qMode: 'interactive', // interactive | simulation
  qInteractiveHistory: [],
  qInteractiveState: null,
  simulationSeed: 42,
  simulationTurns: 0,
  simulationResult: null,

  // Routing
  currentSection: 'discover',
  previousSection: 'discover',
  renderSeq: 0,
};

export function currentProfileOption() {
  return state.profilesById.get(state.profile) || {
    id: state.profile,
    label: '新用户',
    genre_id: null,
    genre_label_zh: null,
    history_count: 0,
    completed_count: 0,
    genre_completed_count: 0,
    default_preferred_genre_ids: [],
  };
}

export function genreLabel(genreId) {
  return state.genresById.get(genreId)?.label_zh || genreId;
}

export function isSaved(itemId) {
  return state.favoriteIds.has(Number(itemId));
}

export function activePreferredGenreIds() {
  if (state.preferences.length || state.profile === 'new') {
    return state.preferences;
  }
  return currentProfileOption().default_preferred_genre_ids || [];
}
