// Discover page: hero banner, full-catalog search/filter/sort, and personalized recommendations.
import { api } from '../api.js';
import { cardsGrid, countFmt, emptyState, esc, heroBanner, icon, loadingState } from '../components.js';
import { currentProfileOption, genreLabel, state } from '../state.js';

function summaryText() {
  if (state.order !== 'recommended') {
    return '浏览 11,713 部完整片库（包括历史画像已看过的影片）。';
  }
  if (state.filterGenreId) {
    return `当前只看「${genreLabel(state.filterGenreId)}」类影片；点击「全部」恢复多题材推荐。`;
  }
  if (state.preferences.length) {
    const names = state.preferences.map(genreLabel).join('、');
    return `偏好 ${names}，每行穿插其他题材探索；下方标签可单独筛选某一题材。`;
  }
  const prof = currentProfileOption();
  if (state.profile !== 'new') {
    return `${prof.label} · 参考 ${prof.history_count} 部影片的真实历史观看，同时保留跨题材探索位。`;
  }
  return '先从多种题材的热门电影逛起，也可以点击右上角「选偏好」定制兴趣。';
}

export function renderDiscoverShell(container) {
  container.innerHTML = `
    <div id="hero-slot">${heroBanner()}</div>
    <section class="container catalog" aria-labelledby="catalog-title">
      <div class="section-top">
        <div>
          <h2 id="catalog-title" tabindex="-1">为你推荐</h2>
          <p id="catalog-summary">${esc(summaryText())}</p>
        </div>
        <div class="catalog-tools">
          <label class="search">
            ${icon('search')}
            <input id="search" type="search" autocomplete="off" aria-label="搜索影片" placeholder="搜索片名、简介或编号" value="${esc(state.search)}">
          </label>
          <select class="control" id="order" aria-label="排序">
            <option value="recommended" ${state.order === 'recommended' ? 'selected' : ''}>推荐顺序</option>
            <option value="hot" ${state.order === 'hot' ? 'selected' : ''}>全部影片 · 观看热度</option>
            <option value="year" ${state.order === 'year' ? 'selected' : ''}>全部影片 · 上映年份</option>
          </select>
          <button type="button" class="secondary" data-action="open-pref">${icon('filter')} 选偏好</button>
        </div>
      </div>
      <div id="watch-update" aria-live="polite"></div>
      <div id="catalog-filters">
        <div class="filters" aria-label="题材筛选">
          <button type="button" class="pill" data-action="genre" data-genre="" aria-pressed="${state.filterGenreId === ''}">全部</button>
          ${state.genres.map(g => `<button type="button" class="pill" data-action="genre" data-genre="${esc(g.genre_id)}" aria-pressed="${state.filterGenreId === g.genre_id}">${esc(g.label_zh)}</button>`).join('')}
          <span class="result-count" id="catalog-count" aria-live="polite"></span>
        </div>
      </div>
      <div id="catalog-results">${loadingState('正在加载片单…')}</div>
    </section>`;
}

let catalogReqSeq = 0;

export async function refreshDiscoverCatalog({ focusTitle = false } = {}) {
  const reqId = ++catalogReqSeq;
  const resultsEl = document.getElementById('catalog-results');
  const titleEl = document.getElementById('catalog-title');
  const summaryEl = document.getElementById('catalog-summary');
  const countEl = document.getElementById('catalog-count');
  const watchUpdate = document.getElementById('watch-update');
  if (!resultsEl || !titleEl) return;

  const query = state.search.trim();
  titleEl.textContent = query ? '搜索结果' : state.order === 'recommended' ? '为你推荐' : '全部影片';
  if (summaryEl) summaryEl.textContent = summaryText();
  watchUpdate.replaceChildren();

  document.querySelectorAll('#catalog-filters button[data-action="genre"]').forEach(btn => {
    btn.setAttribute('aria-pressed', String((btn.dataset.genre || '') === state.filterGenreId));
  });

  const offset = (state.catalogPage - 1) * state.pageSize;
  try {
    let data;
    if (state.order === 'recommended') {
      data = await api.listRecommendations({
        profile: state.profile,
        q: query,
        genreId: state.filterGenreId,
        mode: 'recommended',
        ranker: state.labRanker,
        excludeWatched: !query,
        limit: state.pageSize,
        offset,
      });
    } else {
      data = await api.listMovies({
        q: query,
        genreId: state.filterGenreId,
        sort: state.order,
        limit: state.pageSize,
        offset,
      });
    }
    if (reqId !== catalogReqSeq) return;

    if (data.last_watch && !query) {
      const last = data.last_watch;
      if (!state.filterGenreId && !state.preferences.length) {
        summaryEl.textContent = `已结合你记录的 ${data.personal_watch_count} 部电影更新推荐，已看影片可通过搜索找回。`;
      }
      watchUpdate.innerHTML = `<a class="watch-update" href="#lab" data-action="view-changes">
        <span>最近观看《${esc(last.title_zh)}》 · ${last.watched_minutes} 分钟</span>
        <strong>查看推荐变化 ${icon('arrow')}</strong></a>`;
    }
    const total = data.total || 0;
    const pages = Math.max(1, Math.ceil(total / state.pageSize));
    if (state.catalogPage > pages) {
      state.catalogPage = pages;
      return refreshDiscoverCatalog({ focusTitle });
    }
    if (countEl) countEl.textContent = `${countFmt(total)} 部影片`;

    if (!data.items.length) {
      resultsEl.innerHTML = emptyState(
        '没有找到影片',
        '试试片名的一部分，或清除当前筛选条件。',
        '<button type="button" class="secondary" data-action="clear-filter">清除筛选</button>'
      );
    } else {
      const start = offset + 1;
      const end = offset + data.items.length;
      const pagination = pages > 1
        ? `<nav class="pagination" aria-label="影片分页">
            <span class="caption" aria-live="polite">第 ${countFmt(start)}–${countFmt(end)} 部，共 ${countFmt(total)} 部</span>
            <form id="catalog-page-form">
              <button type="button" class="secondary" data-action="previous-page" ${state.catalogPage <= 1 ? 'disabled' : ''}>上一页</button>
              <label for="catalog-page">页码</label>
              <input type="number" id="catalog-page" name="page" min="1" max="${pages}" value="${state.catalogPage}" required>
              <span class="caption">/ ${countFmt(pages)}</span>
              <button type="submit" class="secondary">跳转</button>
              <button type="button" class="secondary" data-action="next-page" ${state.catalogPage >= pages ? 'disabled' : ''}>下一页</button>
            </form>
          </nav>`
        : '';
      resultsEl.innerHTML = cardsGrid(data.items) + pagination;
    }

    if (focusTitle) titleEl.focus();
  } catch (err) {
    if (reqId !== catalogReqSeq) return;
    resultsEl.innerHTML = emptyState('加载失败', err.message || '请稍后重试');
  }
}
