// Movie detail page: full metadata, view-history recording, and similar movie recall.
import { api } from '../api.js';
import { cardsGrid, countFmt, emptyState, esc, favoriteButton, icon, loadingState, percentFmt } from '../components.js';
import { state } from '../state.js';

export async function renderDetail(container, itemId, { recordView = true } = {}) {
  const seq = state.renderSeq;
  const profile = state.profile;
  const backLabel = { discover: '返回发现', collection: '返回我的片单', lab: '返回推荐实验' }[state.previousSection] || '返回发现';
  container.innerHTML = `<div class="container page">
    <a class="back-link" href="#${esc(state.previousSection)}">${icon('back')} ${backLabel}</a>
    ${loadingState('正在读取影片详情与相似推荐…')}
  </div>`;

  try {
    const [movie, similar] = await Promise.all([
      api.getMovie(itemId, profile),
      api.listSimilar(itemId, 6),
    ]);
    if (recordView) {
      api.recordView(profile, itemId).catch(() => {});
    }
    if (seq !== state.renderSeq) return;

    document.title = `映序 · ${movie.title_zh}`;
    const tags = (movie.genres || []).map(g => g.label_zh).join(' / ');
    const simSourceLabel = similar.source === 'kmeans_cosine'
      ? `TF-IDF + KMeans 聚类召回（簇 #${similar.cluster_id} · ${similar.model_version || ''}）`
      : '全片库共同题材规则召回（当前影片未接入 KMeans 簇）';
    const statLine = movie.watch_count
      ? `KION 训练集：${countFmt(movie.watch_count)} 条观看记录 · 80% 完看占比 ${percentFmt(movie.historical_completion_rate)}`
      : 'KION 训练集暂无该片观看记录';

    container.innerHTML = `<div class="container page">
      <a class="back-link" href="#${esc(state.previousSection)}">${icon('back')} ${backLabel}</a>
      <article class="detail-card">
        <div class="poster-frame">
          <img alt="${movie.has_poster ? `《${esc(movie.title_zh)}》海报` : '暂无海报'}" width="420" height="630" src="${esc(movie.poster_url)}">
        </div>
        <div>
          <p class="kicker">影片详情 · KION #${movie.item_id}</p>
          <h1>${esc(movie.title_zh)}</h1>
          <p class="foreign">${esc(movie.title_en)}</p>
          <p class="detail-meta">${movie.release_year ?? '年份未知'} <span class="dot"></span> ${esc(tags)}</p>
          <p class="caption">${esc(statLine)}</p>
          <p class="detail-summary">${esc(movie.synopsis_zh || '暂无简介')}</p>
          <div class="cta">
            <button type="button" class="primary" data-action="watch" data-id="${itemId}">${movie.watched_minutes ? '已看 · 修改时长' : '标记为已看'}</button>
            ${favoriteButton(movie)}
            ${movie.tmdb_url ? `<a class="secondary" href="${esc(movie.tmdb_url)}" target="_blank" rel="noopener">TMDB 条目 ${icon('arrow')}</a>` : ''}
          </div>
          ${movie.watched_minutes ? `<p class="caption">已看 ${movie.watched_minutes} / ${movie.runtime_minutes} 分钟 · ${percentFmt(movie.watched_minutes / movie.runtime_minutes)}</p>` : ''}
        </div>
      </article>
      <section class="cluster-group" aria-labelledby="similar-title">
        <div class="section-top">
          <div>
            <h2 id="similar-title">相似影片</h2>
            <p>${esc(simSourceLabel)}</p>
          </div>
          <span class="badge ${similar.source === 'kmeans_cosine' ? 'accent' : ''}">${esc(similar.source)}</span>
        </div>
        ${similar.items.length ? cardsGrid(similar.items) : emptyState('暂无相似影片', '未找到同题材候选影片。')}
      </section>
    </div>`;
  } catch (err) {
    if (seq !== state.renderSeq) return;
    container.innerHTML = `<div class="container page">
      <a class="back-link" href="#discover">${icon('back')} 返回发现</a>
      ${emptyState('未能打开影片详情', err.message || '影片不存在或服务不可用')}
    </div>`;
  }
}
