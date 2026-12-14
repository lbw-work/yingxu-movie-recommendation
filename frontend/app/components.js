// Reusable HTML rendering utilities and UI components.
import { isSaved, state } from './state.js';

const ICONS = {
  film: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v16M17 4v16M3 9h4m-4 6h4m10-6h4m-4 6h4"/><path d="m10 9 4 3-4 3z" fill="currentColor" stroke="none"/>',
  user: '<circle cx="12" cy="7.5" r="3.5"/><path d="M4 21v-2a5 5 0 0 1 5-5h6a5 5 0 0 1 5 5v2"/>',
  left: '<path d="m15 18-6-6 6-6"/>',
  right: '<path d="m9 18 6-6-6-6"/>',
  arrow: '<path d="M4.5 12h14m-5-5 5 5-5 5"/>',
  back: '<path d="M19.5 12h-14m5-5-5 5 5 5"/>',
  save: '<path d="M6 4.5a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v16l-6-4-6 4z"/>',
  search: '<circle cx="10.8" cy="10.8" r="6"/><path d="m15 15 4.6 4.6"/>',
  filter: '<path d="M4 7h7m4 0h5M4 17h3m4 0h9"/><circle cx="13" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  download: '<path d="M12 3v12m-4-4 4 4 4-4M4 17v4h16v-4"/>',
  reset: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
};

export function icon(name) {
  return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ''}</svg>`;
}

export function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, m => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  })[m]);
}

export function countFmt(number) {
  return Number(number || 0).toLocaleString('zh-CN');
}

export function percentFmt(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '暂无';
  return `${(Number(value) * 100).toFixed(1)}%`;
}

export function filmLink(itemId) {
  return `#film/${itemId}`;
}

export function favoriteButton(movie, placement = 'inline') {
  const active = isSaved(movie.item_id);
  const verb = active ? '移出片单' : '收藏';
  const cls = placement === 'card' ? 'icon-btn save-float' : 'secondary';
  return `<button type="button" class="${cls}${active ? ' is-saved' : ''}" data-action="save" data-id="${movie.item_id}" data-title="${esc(movie.title_zh)}"
    aria-pressed="${active}" aria-label="${verb}《${esc(movie.title_zh)}》" title="${verb}">${icon('save')}${placement === 'card' ? '' : active ? '已收藏' : '收藏'}</button>`;
}

export function movieCard(movie, extra = null) {
  const tags = (movie.genres || []).slice(0, 2).map(g => g.label_zh).join(' / ');
  const probHtml = extra?.showPrediction
    ? `<p class="movie-prediction">看至 80% 的概率：${extra.completion_probability != null ? percentFmt(extra.completion_probability) : '热度基线'}</p>
       <details class="movie-stat"><summary>查看历史观看统计</summary><p>${movie.watch_count ? `训练数据中，${countFmt(movie.watch_count)} 条累计观看记录里，看到 80% 的占比为 ${percentFmt(movie.historical_completion_rate)}。` : '该片没有训练期观看记录，暂无历史占比。'}</p></details>
       <button class="watch-action" type="button" data-action="watch" data-id="${movie.item_id}" aria-label="记录观看《${esc(movie.title_zh)}》">记录观看</button>`
    : '';
  return `<article class="movie">
    <a class="movie-link" href="${filmLink(movie.item_id)}">
      <div class="poster-frame"><img alt="" width="420" height="630" loading="lazy" src="${esc(movie.poster_url)}"></div>
      <h3 class="movie-title" title="${esc(movie.title_zh)}">${esc(movie.title_zh)}</h3>
      <p class="movie-meta"><span>${movie.release_year ?? '年份未知'}</span><span aria-hidden="true">·</span><span>${esc(tags || '其他')}</span></p>
      <p class="movie-synopsis">${esc(movie.synopsis_zh?.trim() || '暂无剧情简介，点击查看影片资料。')}</p>
    </a>
    ${favoriteButton(movie, 'card')}
    ${probHtml}
  </article>`;
}

export function cardsGrid(items, { showPrediction = false } = {}) {
  return `<div class="grid">${items.map(entry => {
    const movie = entry.movie || entry;
    return movieCard(movie, showPrediction ? {
      showPrediction: true,
      completion_probability: entry.completion_probability,
    } : null);
  }).join('')}</div>`;
}

export function heroBanner() {
  if (!state.featuredMovies.length) return '';
  const movie = state.featuredMovies[state.slide % state.featuredMovies.length];
  const tags = (movie.genres || []).slice(0, 3).map(g => g.label_zh).join(' / ');
  return `<section class="hero" aria-label="推荐轮播">
    <img class="hero-image" alt="" src="${esc(movie.hero_url || movie.poster_url)}" fetchpriority="high">
    <div class="hero-shade"></div>
    <div class="hero-inner"><div class="container"><div class="hero-copy">
      <p class="featured">精选影片</p>
      <h1>${esc(movie.title_zh)}</h1>
      <p class="hero-subtitle">${esc(movie.title_en)}</p>
      <p class="hero-meta">${movie.release_year ?? '年份未知'} <span class="dot"></span> ${esc(tags)}</p>
      <p class="hero-summary">${esc(movie.synopsis_zh)}</p>
      <div class="cta"><a href="${filmLink(movie.item_id)}" class="primary">查看影片 ${icon('arrow')}</a>${favoriteButton(movie)}</div>
    </div></div></div>
    <div class="hero-controls">
      <button type="button" class="icon-btn" data-action="hero-prev" aria-label="上一张推荐">${icon('left')}</button>
      <span class="indicator" aria-live="polite"><strong>0${state.slide + 1}</strong> / 0${state.featuredMovies.length}</span>
      <button type="button" class="icon-btn" data-action="hero-next" aria-label="下一张推荐">${icon('right')}</button>
    </div>
  </section>`;
}

export function emptyState(title, copy, actionHtml = '') {
  return `<div class="empty"><h3>${esc(title)}</h3><p>${esc(copy)}</p>${actionHtml}</div>`;
}

export function loadingState(text = '正在加载数据…') {
  return `<div class="loading-box">${esc(text)}</div>`;
}

export function sampleRow(movie, rightText, secondaryText) {
  return `<li><a class="lab-item" href="${filmLink(movie.item_id)}">
    <img alt="" width="36" height="52" loading="lazy" src="${esc(movie.poster_url)}">
    <div><b>${esc(movie.title_zh)}</b><small>${secondaryText}</small></div>
    <strong>${rightText}</strong>
  </a></li>`;
}

let toastTimer;
export function showToast(message) {
  const el = document.getElementById('toast');
  if (!el) return;
  window.clearTimeout(toastTimer);
  el.textContent = message;
  toastTimer = window.setTimeout(() => { el.textContent = ''; }, 2400);
}
