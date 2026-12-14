// Main entry point: session bootstrap, routing, profile switching, and event delegation.
import { api } from './api.js';
import { esc, heroBanner, icon, showToast } from './components.js';
import { activePreferredGenreIds, currentProfileOption, isSaved, state } from './state.js';
import { renderCollection } from './views/collection.js';
import { renderDetail } from './views/detail.js';
import { refreshDiscoverCatalog, renderDiscoverShell } from './views/discover.js';
import { renderLab } from './views/lab.js';

const appEl = document.getElementById('app');
const profileSelect = document.getElementById('profile');
const prefDialog = document.getElementById('preferences');
const watchDialog = document.getElementById('watch-dialog');
const resetDialog = document.getElementById('reset-dialog');
const watchForm = document.getElementById('watch-form');
const watchChannel = 'BroadcastChannel' in window ? new BroadcastChannel('yingxu-watches') : null;

function hydrateStaticIcons() {
  document.querySelectorAll('[data-icon]').forEach(el => {
    el.innerHTML = icon(el.dataset.icon);
  });
}

function updateHeader(section) {
  for (const name of ['discover', 'collection', 'lab']) {
    const link = document.getElementById(`nav-${name}`);
    if (!link) continue;
    if (name === section) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  const navCount = document.getElementById('nav-count');
  if (navCount) {
    navCount.textContent = String(state.favoriteIds.size);
    navCount.hidden = state.favoriteIds.size === 0;
  }
}

async function syncProfileUserState() {
  const [prefsRes, favRes] = await Promise.all([
    api.getPreferences(state.profile),
    api.listFavorites(state.profile),
  ]);
  state.preferences = prefsRes.genre_ids || [];
  state.favoriteIds = new Set(favRes.items.map(r => r.movie.item_id));
  state.favoritesEventCount = favRes.event_count || 0;
  updateHeader(state.currentSection === 'detail' ? state.previousSection : state.currentSection);
}

async function renderRoute({ recordView = false, scroll = false } = {}) {
  const seq = ++state.renderSeq;
  const route = window.location.hash.slice(1) || 'discover';
  const match = route.match(/^film\/(\d+)$/);
  const filmId = match ? Number(match[1]) : null;
  const section = filmId ? 'detail' : ['collection', 'lab'].includes(route) ? route : 'discover';

  if (section === 'detail' && state.currentSection !== 'detail') {
    state.previousSection = state.currentSection;
  }
  state.currentSection = section;
  updateHeader(filmId ? state.previousSection : section);

  if (filmId) {
    await renderDetail(appEl, filmId, { recordView });
  } else if (section === 'collection') {
    document.title = '映序 · 我的片单';
    await renderCollection(appEl);
  } else if (section === 'lab') {
    document.title = '映序 · 推荐实验';
    await renderLab(appEl);
  } else {
    document.title = '映序 · 电影发现';
    renderDiscoverShell(appEl);
    await refreshDiscoverCatalog();
  }

  if (seq === state.renderSeq && scroll) {
    window.scrollTo(0, 0);
  }
}

function renderPrefOptions() {
  const host = document.getElementById('pref-options');
  if (!host) return;
  host.innerHTML = state.preferenceGenres.map(g => `
    <button type="button" class="pill" data-action="choose-pref" data-genre="${esc(g.genre_id)}"
      aria-pressed="${state.prefDraft.includes(g.genre_id)}">${esc(g.label_zh)}</button>
  `).join('');
}

async function toggleFavorite(button) {
  const itemId = Number(button.dataset.id);
  const title = button.dataset.title || '';
  const adding = !isSaved(itemId);
  const targetProfile = state.profile;

  // Optimistic UI update
  if (adding) state.favoriteIds.add(itemId);
  else state.favoriteIds.delete(itemId);

  for (const btn of appEl.querySelectorAll(`[data-action="save"][data-id="${itemId}"]`)) {
    const verb = adding ? '移出片单' : '收藏';
    btn.classList.toggle('is-saved', adding);
    btn.setAttribute('aria-pressed', String(adding));
    btn.setAttribute('aria-label', `${verb}《${title}》`);
    btn.title = verb;
    if (!btn.classList.contains('save-float')) {
      btn.innerHTML = icon('save') + (adding ? '已收藏' : '收藏');
    }
  }
  updateHeader(state.currentSection === 'detail' ? state.previousSection : state.currentSection);

  try {
    await api.setFavorite(targetProfile, itemId, adding);
    showToast(adding ? '已加入我的片单（实时推荐已同步更新）' : '已移出我的片单');
    if (state.currentSection === 'collection' && state.profile === targetProfile) {
      await renderCollection(appEl);
    } else if (state.currentSection === 'discover' && state.profile === targetProfile && state.order === 'recommended') {
      await refreshDiscoverCatalog();
    }
  } catch (err) {
    // Revert on error
    if (state.profile === targetProfile) {
      if (adding) state.favoriteIds.delete(itemId);
      else state.favoriteIds.add(itemId);
      await renderRoute();
    }
    showToast(err.message || '保存收藏失败');
  }
}

let searchDebounceTimer;
let focusWatchUpdate = false;

function updateWatchProgress() {
  const { watched, runtime } = watchForm.elements;
  const minutes = watched.valueAsNumber;
  const duration = runtime.valueAsNumber;
  const over = minutes > duration;
  watched.setCustomValidity(over ? '观看时长不能超过影片总时长' : '');
  const ratio = minutes > 0 && duration > 0 && !over ? minutes / duration : 0;
  watchForm.querySelector('progress').value = ratio;
  watchForm.querySelector('output').textContent = ratio
    ? `${(ratio * 100).toFixed(1)}% · ${ratio >= 0.8 ? '已达标' : '未达标'}`
    : '待填写';
  watchForm.querySelector('.watch-error').textContent = over ? '观看时长不能超过影片总时长' : '';
}

async function openWatchDialog(button) {
  const profile = state.profile;
  button.disabled = true;
  try {
    const movie = await api.getMovie(Number(button.dataset.id), profile);
    if (!button.isConnected || profile !== state.profile || watchDialog.open) return;
    watchForm.dataset.id = movie.item_id;
    watchForm.dataset.profile = profile;
    watchForm.elements.watched.value = movie.watched_minutes ?? '';
    watchForm.elements.runtime.value = movie.runtime_minutes ?? '';
    document.getElementById('watch-title').textContent = movie.watched_minutes ? '修改观看时长' : '标记为已看';
    document.getElementById('watch-caption').textContent = `${currentProfileOption().label} · 《${movie.title_zh}》`;
    updateWatchProgress();
    watchDialog.showModal();
  } catch (err) {
    showToast(err.message || '读取观看记录失败');
  } finally {
    button.disabled = false;
  }
}

async function saveWatch() {
  const { profile, id } = watchForm.dataset;
  const { watched, runtime } = watchForm.elements;
  const submit = watchForm.querySelector('[type="submit"]');
  if (submit.disabled || profile !== state.profile) return;
  for (const button of watchForm.querySelectorAll('button, input')) button.disabled = true;
  try {
    await api.markWatched(profile, id, watched.valueAsNumber, runtime.valueAsNumber);
  } catch (err) {
    watchForm.querySelector('.watch-error').textContent = err.message || '保存失败，请重试';
    return;
  } finally {
    for (const button of watchForm.querySelectorAll('button, input')) button.disabled = false;
  }
  watchDialog.close();
  watchChannel?.postMessage({ profile });
  if (profile !== state.profile) return;
  clearTimeout(searchDebounceTimer);
  state.catalogPage = state.labPage = 1;
  state.search = state.filterGenreId = '';
  state.order = 'recommended';
  state.labTab = 'logistic';
  showToast('观看记录已保存，正在更新推荐');
  if (state.currentSection === 'lab') {
    await renderRoute();
    document.getElementById('watch-changes')?.scrollIntoView();
  } else if (state.previousSection === 'lab') {
    focusWatchUpdate = true;
    window.location.hash = 'lab';
  } else {
    focusWatchUpdate = true;
    state.labOrder = 'recommended';
    window.location.hash = 'discover';
  }
}

function bindEvents() {
  watchForm.addEventListener('input', updateWatchProgress);
  watchDialog.addEventListener('cancel', event => {
    if (watchForm.querySelector('[type="submit"]').disabled) event.preventDefault();
  });
  watchChannel?.addEventListener('message', event => {
    if (event.data.profile !== state.profile || watchDialog.open) return;
    state.catalogPage = state.labPage = 1;
    renderRoute();
  });
  document.addEventListener('click', async event => {
    if (event.target.closest('[data-action="view-changes"]')) {
      state.labTab = 'logistic';
      state.labOrder = 'recommended';
      state.labPage = 1;
      focusWatchUpdate = true;
    }
    const button = event.target.closest('button[data-action]');
    if (!button || button.disabled) return;
    const { action, genre, tab } = button.dataset;

    switch (action) {
      case 'watch':
        await openWatchDialog(button);
        break;
      case 'close-watch':
        watchDialog.close();
        break;
      case 'save':
        await toggleFavorite(button);
        break;
      case 'hero-prev':
      case 'hero-next':
        if (state.featuredMovies.length) {
          state.slide = (state.slide + (action === 'hero-next' ? 1 : state.featuredMovies.length - 1)) % state.featuredMovies.length;
          const slot = document.getElementById('hero-slot');
          if (slot) slot.innerHTML = heroBanner();
          document.querySelector(`[data-action="${action}"]`)?.focus({ preventScroll: true });
        }
        break;
      case 'genre':
        state.filterGenreId = genre || '';
        state.catalogPage = 1;
        await refreshDiscoverCatalog();
        break;
      case 'clear-filter':
        state.filterGenreId = '';
        state.search = '';
        state.catalogPage = 1;
        const input = document.getElementById('search');
        if (input) input.value = '';
        await refreshDiscoverCatalog();
        input?.focus({ preventScroll: true });
        break;
      case 'previous-page':
      case 'next-page':
        state.catalogPage += action === 'next-page' ? 1 : -1;
        await refreshDiscoverCatalog({ focusTitle: true });
        break;
      case 'lab-prev':
      case 'lab-next':
        state.labPage += action === 'lab-next' ? 1 : -1;
        await renderLab(appEl);
        document.getElementById('lab-results-title')?.focus();
        break;
      case 'open-pref':
        state.prefDraft = [...activePreferredGenreIds()];
        renderPrefOptions();
        prefDialog.showModal();
        break;
      case 'close-pref':
        prefDialog.close();
        break;
      case 'choose-pref': {
        const gid = genre;
        if (state.prefDraft.includes(gid)) {
          state.prefDraft = state.prefDraft.filter(x => x !== gid);
        } else {
          state.prefDraft = [...state.prefDraft, gid];
        }
        button.setAttribute('aria-pressed', String(state.prefDraft.includes(gid)));
        break;
      }
      case 'clear-pref':
        state.prefDraft = [];
        renderPrefOptions();
        break;
      case 'apply-pref':
        try {
          await api.replacePreferences(state.profile, state.prefDraft);
          state.preferences = [...state.prefDraft];
          state.catalogPage = 1;
          state.labPage = 1;
          state.simulationTurns = 0;
          state.simulationResult = null;
          state.qInteractiveHistory = [];
          state.qInteractiveState = null;
          prefDialog.close();
          await renderRoute();
          showToast(state.preferences.length ? '偏好已保存到服务端并更新推荐' : state.profile !== 'new' ? '已恢复历史画像默认偏好' : '已清空偏好');
        } catch (err) {
          showToast(err.message || '保存偏好失败');
        }
        break;
      case 'shelf':
        state.shelfTab = tab;
        await renderCollection(appEl);
        break;
      case 'lab':
        state.labTab = tab;
        await renderLab(appEl);
        break;
      case 'sim-step':
      case 'sim-run':
      case 'sim-reset':
      case 'sim-seed':
        if (action === 'sim-seed') {
          state.simulationSeed += 1;
          state.simulationTurns = 0;
          state.simulationResult = null;
        } else if (action === 'sim-reset') {
          state.simulationTurns = 0;
          state.simulationResult = null;
        } else if (action === 'sim-step') {
          state.simulationTurns = Math.min(5, state.simulationTurns + 1);
        } else if (action === 'sim-run') {
          state.simulationTurns = 5;
        }
        await renderLab(appEl);
        break;
      case 'q-mode':
        state.qMode = button.dataset.mode || 'interactive';
        await renderLab(appEl);
        break;
      case 'q-interactive-reset':
        state.qInteractiveHistory = [];
        state.qInteractiveState = null;
        await renderLab(appEl);
        break;
      case 'reset-profile': {
        const label = currentProfileOption().label;
        const caption = document.getElementById('reset-caption');
        if (caption) {
          caption.textContent = `确定要清空「${label}」当前会话的偏好、收藏、浏览历史、观看记录与实时 Q-learning 会话吗？其他画像和 11,713 部全片库不受影响。`;
        }
        resetDialog?.showModal();
        break;
      }
      case 'close-reset':
        resetDialog?.close();
        break;
      case 'confirm-reset': {
        const label = currentProfileOption().label;
        try {
          await api.resetProfile(state.profile);
          state.preferences = [];
          state.favoriteIds = new Set();
          state.favoritesEventCount = 0;
          state.catalogPage = 1;
          state.labPage = 1;
          state.simulationTurns = 0;
          state.simulationResult = null;
          state.qInteractiveHistory = [];
          state.qInteractiveState = null;
          resetDialog?.close();
          updateHeader(state.currentSection === 'detail' ? state.previousSection : state.currentSection);
          await renderRoute();
          showToast(`已清空「${label}」的演示状态`);
        } catch (err) {
          showToast(err.message || '重置状态失败');
        }
        break;
      }
      case 'q-feedback': {
        const fb = button.dataset.feedback;
        const itemId = Number(button.dataset.itemId);
        const genreId = button.dataset.genreId;
        if (!fb || !itemId || !genreId) break;
        state.qInteractiveHistory = [
          ...state.qInteractiveHistory,
          { item_id: itemId, genre_id: genreId, feedback: fb },
        ].slice(0, 5);
        state.qInteractiveState = null;
        await renderLab(appEl);
        break;
      }
    }
  });

  document.addEventListener('input', event => {
    if (event.target.id !== 'search') return;
    state.search = event.target.value;
    state.catalogPage = 1;
    window.clearTimeout(searchDebounceTimer);
    searchDebounceTimer = window.setTimeout(() => {
      refreshDiscoverCatalog();
    }, 200);
  });

  document.addEventListener('submit', async event => {
    if (event.target === watchForm) {
      event.preventDefault();
      await saveWatch();
      return;
    }
    if (event.target.id !== 'catalog-page-form') return;
    event.preventDefault();
    const page = Number(document.getElementById('catalog-page')?.value);
    if (!Number.isSafeInteger(page) || page < 1) return;
    state.catalogPage = page;
    await refreshDiscoverCatalog({ focusTitle: true });
  });

  document.addEventListener('change', async event => {
    const target = event.target;
    if (target === profileSelect) {
      state.profile = profileSelect.value;
      state.catalogPage = 1;
      state.labPage = 1;
      state.simulationTurns = 0;
      state.simulationResult = null;
      state.qInteractiveHistory = [];
      state.qInteractiveState = null;
      try {
        await syncProfileUserState();
        await renderRoute();
        showToast(`已切换到「${currentProfileOption().label}」`);
      } catch (err) {
        showToast(err.message || '切换画像失败');
      }
    } else if (target.id === 'order') {
      state.order = target.value;
      state.catalogPage = 1;
      await refreshDiscoverCatalog();
    } else if (target.id === 'lab-order') {
      state.labOrder = target.value;
      state.labPage = 1;
      await renderLab(appEl);
      document.getElementById('watch-changes')?.scrollIntoView();
    } else if (target.id === 'lab-ranker') {
      state.labRanker = target.value;
      state.labPage = 1;
      await renderLab(appEl);
    } else if (target.id === 'cluster-movie') {
      state.clusterMovieId = Number(target.value);
      await renderLab(appEl);
    }
  });

  window.addEventListener('hashchange', async () => {
    const showChanges = focusWatchUpdate;
    focusWatchUpdate = false;
    await renderRoute({ recordView: true, scroll: true });
    if (showChanges) {
      document.querySelector('#watch-changes, #catalog-title')?.scrollIntoView();
    }
  });
}

async function bootstrap() {
  hydrateStaticIcons();
  bindEvents();
  try {
    const [session, genresRes, dataset] = await Promise.all([
      api.openSession(),
      api.listGenres(),
      api.getDatasetSummary(),
    ]);
    state.visitorId = session.visitor_id;
    state.profiles = session.profiles || [];
    state.profilesById = new Map(state.profiles.map(p => [p.id, p]));
    state.profile = session.default_profile || 'new';
    state.featuredMovies = session.featured_movies || [];

    state.genres = genresRes.items || [];
    state.genresById = new Map(state.genres.map(g => [g.genre_id, g]));
    state.preferenceGenres = state.genres.filter(g => g.is_preference_option);
    state.dataset = dataset;

    profileSelect.innerHTML = state.profiles.map(p =>
      `<option value="${esc(p.id)}">${esc(p.label)}</option>`
    ).join('');
    profileSelect.value = state.profile;

    await syncProfileUserState();
    await renderRoute({ recordView: true });
  } catch (err) {
    appEl.innerHTML = `<div class="container page"><div class="empty"><h3>初始化失败</h3><p>${esc(err.message || '无法连接后端服务')}</p></div></div>`;
  }
}

bootstrap();
