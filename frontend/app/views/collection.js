// Collection page: favorites, recent views, and server-side SQLite CSV export.
import { api } from '../api.js';
import { cardsGrid, emptyState, esc, icon, loadingState } from '../components.js';
import { currentProfileOption, state } from '../state.js';

export async function renderCollection(container) {
  const seq = state.renderSeq;
  const prof = currentProfileOption();
  container.innerHTML = `<div class="container page">
    <div class="page-top">
      <p class="kicker">${esc(prof.label)}</p>
      <h1>我的片单</h1>
      <p>收藏想看的电影，或回到最近浏览过的影片。数据按当前会话与画像隔离持久化在后端 SQLite。</p>
    </div>
    ${loadingState('正在读取收藏与浏览记录…')}
  </div>`;

  try {
    const [favRes, histRes] = await Promise.all([
      api.listFavorites(state.profile),
      api.listHistory(state.profile),
    ]);
    if (seq !== state.renderSeq) return;

    state.favoriteIds = new Set(favRes.items.map(r => r.movie.item_id));
    state.favoritesEventCount = favRes.event_count || 0;

    const favItems = favRes.items;
    const histItems = histRes.items;

    let contentHtml;
    if (state.shelfTab === 'favorites') {
      contentHtml = favItems.length
        ? cardsGrid(favItems)
        : emptyState('片单还是空的', '收藏一部影片，就能在这里随时找到。', '<a href="#discover" class="primary">去发现</a>');
    } else {
      contentHtml = histItems.length
        ? cardsGrid(histItems)
        : emptyState('还没有浏览记录', '打开一部电影的详情后，这里会记下它。', '<a href="#discover" class="primary">浏览电影</a>');
    }

    const csvUrl = api.exportEventsUrl(state.profile);
    container.innerHTML = `<div class="container page">
      <div class="page-top">
        <p class="kicker">${esc(prof.label)} · 访客 ${esc(state.visitorId)}</p>
        <h1>我的片单</h1>
        <p>收藏想看的电影，或回到最近浏览过的影片。不同画像的收藏与浏览互相独立。</p>
      </div>
      <div class="shelf-tabs" aria-label="片单视图">
        <button type="button" class="pill" data-action="shelf" data-tab="favorites" aria-pressed="${state.shelfTab === 'favorites'}">我的收藏 · ${favItems.length}</button>
        <button type="button" class="pill" data-action="shelf" data-tab="history" aria-pressed="${state.shelfTab === 'history'}">浏览历史 · ${histItems.length}</button>
      </div>
      ${contentHtml}
      <section class="shelf-section panel">
        <div class="panel-heading">
          <div>
            <h3>收藏反馈事件（SQLite 持久化）</h3>
            <p class="caption">当前画像已记录 ${state.favoritesEventCount} 条真实收藏/取消事件 · 可导出匿名访客标识、画像、影片编号、操作类型和 UTC 时间</p>
          </div>
          ${state.favoritesEventCount > 0
            ? `<a class="secondary" href="${esc(csvUrl)}" download>${icon('download')} 导出 CSV</a>`
            : `<button type="button" class="secondary" disabled>${icon('download')} 导出 CSV</button>`}
        </div>
      </section>
    </div>`;
  } catch (err) {
    if (seq !== state.renderSeq) return;
    container.innerHTML = `<div class="container page">${emptyState('读取片单失败', err.message || '请稍后重试')}</div>`;
  }
}
