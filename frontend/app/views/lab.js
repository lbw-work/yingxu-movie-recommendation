// Recommendation Lab page: Logistic/Cold-start comparison, KMeans similarity, and Q-learning simulation.
import { api } from '../api.js';
import { cardsGrid, countFmt, emptyState, esc, favoriteButton, filmLink, icon, loadingState, percentFmt, sampleRow } from '../components.js';
import { activePreferredGenreIds, currentProfileOption, genreLabel, state } from '../state.js';

function renderDatasetSplits() {
  const ds = state.dataset;
  if (!ds) return '';
  const items = [
    ['训练集', '用来学习用户与影片的关系', ds.train],
    ['验证集', '用来选参数、校准概率', ds.validation],
    ['测试集', '用来检查预测与真实观看的差距', ds.test],
  ];
  return `<div class="profile-tiles">
    ${items.map(([title, desc, sp]) => `
      <div class="metric">
        <span>${title} · KION</span>
        <strong>${countFmt(sp.rows)}</strong>
        <small>条观看记录 · ${countFmt(sp.users)} 位匿名用户</small>
        <p class="caption">${desc}<br>${esc(sp.first_date || '')} 至 ${esc(sp.last_date || '')}</p>
      </div>`).join('')}
  </div>
  <p class="caption">全量片库 ${countFmt(ds.movie_count)} 部电影、${countFmt(ds.watch_rows)} 条累计观看记录。按用户哈希分桶与时间窗口切分，避免数据穿越。</p>`;
}

function renderEvalTable() {
  const ev = state.dataset?.evaluation;
  if (!ev || !ev.selected) return '';
  const { original, selected, historical_rate: baseline, constant_validation_rate: constant } = ev;
  return `<details class="panel lab-help">
    <summary>模型表现如何？查看测试结果与指标解释</summary>
    <p class="caption">完看概率来自全片库校准逻辑回归（${esc(state.dataset.model_version || '')}）。下表基于 ${countFmt(selected.rows)} 条测试集观看记录。</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>方法</th><th>区分能力 AUC ↑</th><th>概率误差 Log Loss ↓</th></tr></thead>
        <tbody>
          ${constant ? `<tr><td>常量基准（全片同一概率）</td><td>${Number(constant.roc_auc).toFixed(4)}</td><td>${Number(constant.log_loss).toFixed(4)}</td></tr>` : ''}
          ${baseline ? `<tr><td>只看影片历史统计</td><td>${Number(baseline.roc_auc).toFixed(4)}</td><td>${Number(baseline.log_loss).toFixed(4)}</td></tr>` : ''}
          ${original ? `<tr><td>逻辑回归</td><td>${Number(original.roc_auc).toFixed(4)}</td><td>${Number(original.log_loss).toFixed(4)}</td></tr>` : ''}
          <tr><td>逻辑回归 + 概率校准</td><td>${Number(selected.roc_auc).toFixed(4)}</td><td>${Number(selected.log_loss).toFixed(4)}</td></tr>
        </tbody>
      </table>
    </div>
    <dl class="metric-legend">
      <div><dt>AUC（越高越好）</dt><dd>衡量模型把“更可能看到 80%”的观看记录排在前面的能力，0.5 接近随机，1.0 表示完全区分。</dd></div>
      <div><dt>Log Loss（越低越好）</dt><dd>衡量预测概率与真实 0/1 完看标签的校准误差，过度自信的错误惩罚更重。</dd></div>
      <div><dt>什么时候使用标签排序？</dt><dd>新用户还没有观看记录时可比较冷启动策略。记录观看后，首页会根据观看进度重新预测，并继续参考你选的题材。</dd></div>
    </dl>
  </details>`;
}

async function renderHistorySection() {
  try {
    const res = await api.getProfileWatchHistory(state.profile);
    const prof = res.profile;
    const personal = res.personal?.length ? `<section class="panel shelf-section">
      <h3>我记录的观看 · ${res.personal.length} 部</h3>
      <p class="caption">点击片名可修改时长。每部影片按最后保存的进度参与预测。</p>
      <div class="watch-list">${res.personal.map(row => `<button type="button" class="watch-history-row"
        data-action="watch" data-id="${row.item_id}"><span>${esc(row.title_zh)}</span>
        <span>${row.watched_minutes} / ${row.runtime_minutes} 分钟 · ${percentFmt(row.watched_minutes / row.runtime_minutes)}</span>
        </button>`).join('')}</div></section>` : '';
    if (!res.items.length) return personal;
    const evidence = prof.genre_label_zh
      ? `累计看到至少 80% 的 ${prof.completed_count} 部影片中，有 ${prof.genre_completed_count} 部以「${prof.genre_label_zh}」为主题材。`
      : '';
    return personal + `<section class="panel shelf-section">
      <h3>${esc(prof.label)}的 KION 真实观看历史</h3>
      <p class="caption">2021-08-07 截点前的匿名观看记录。${esc(evidence)}</p>
      <details class="lab-actions">
        <summary>查看历史观看（${res.items.length} 部影片）</summary>
        <ol class="lab-list">
          ${res.items.map(row => sampleRow(row.movie, `累计看了 ${Math.round(row.watched_pct)}%`, `${esc(row.last_watch_dt)} · 累计观看 ${countFmt(row.total_dur)} 秒`)).join('')}
        </ol>
      </details>
    </section>`;
  } catch {
    return '';
  }
}

function watchChanges(data, strategy) {
  const watch = data.last_watch;
  if (!watch || !data.before_items) return '';
  const progress = record => `${record.watched_minutes} / ${record.runtime_minutes} 分钟（${percentFmt(record.watched_minutes / record.runtime_minutes)}）`;
  const previous = data.previous_watch ? `${progress(data.previous_watch)} → ` : '';
  const oldRanks = new Map(data.before_items.map((item, index) => [item.movie.item_id, index + 1]));
  const newIds = new Set(data.items.map(item => item.movie.item_id));
  const dropped = data.before_items.filter(item => !newIds.has(item.movie.item_id));
  const entered = data.items.filter(item => !oldRanks.has(item.movie.item_id)).length;
  const moved = data.items.filter((item, i) => oldRanks.has(item.movie.item_id) && oldRanks.get(item.movie.item_id) !== i + 1).length;
  const rows = data.items.map(({ movie, completion_probability: now, previous_probability: prior }, index) => {
    const rank = index + 1;
    const old = oldRanks.get(movie.item_id);
    const change = !old ? '新进' : old > rank ? `↑ ${old - rank}` : old < rank ? `↓ ${rank - old}` : '持平';
    const trend = !old || old > rank ? 'up' : old < rank ? 'down' : '';
    return `<a class="change-row" href="#film/${movie.item_id}" title="${esc(movie.title_zh)}">
      <span class="change-film"><img src="${esc(movie.poster_url)}" alt="" loading="lazy">
        <span>${esc(movie.title_zh)}<small>${esc(movie.genres[0]?.label_zh)}</small></span></span>
      <span>${old ?? '榜外'} → <b>${rank}</b> <em class="${trend}">${change}</em></span>
      <span>${percentFmt(prior)} → <b>${percentFmt(now)}</b></span>
    </a>`;
  });
  const firstWatch = data.was_cold_start && state.labOrder === 'recommended';
  return `<section id="watch-changes" class="panel watch-changes" aria-label="观看前后的推荐变化">
    <div class="panel-heading">
      <div><h2>观看前后 · 前 ${state.pageSize} 部</h2>
        <p class="caption">${esc(currentProfileOption().label)} · 最近记录《${esc(watch.title_zh)}》 · ${previous}${progress(watch)}</p>
      </div>
      <button class="secondary" data-action="watch" data-id="${watch.item_id}">修改时长</button>
    </div>
    <div class="change-counts"><span><b>${entered}</b> 部新进</span><span><b>${moved}</b> 部调位</span><span><b>${dropped.length}</b> 部移出</span></div>
    <p class="caption">${strategy} · 按当前偏好对比最近一次保存前后。${firstWatch ? '有了观看记录后，排序从冷启动转为模型预测。' : ''}${state.labOrder === 'popular' ? '热度顺序仅受已看过滤影响。' : ''}</p>
    <div class="change-row change-head"><span>更新后的影片</span><span>排名 · 前 → 后</span><span>看至 80% 的概率 · 前 → 后</span></div>
    ${rows.slice(0, 4).join('')}
    <details><summary>查看完整对比及移出影片</summary>
      ${rows.slice(4).join('')}
      ${dropped.length ? `<h3>移出前 ${state.pageSize} 部</h3><div class="dropped-movies">${dropped.map(({ movie }) =>
        `<a href="#film/${movie.item_id}">${oldRanks.get(movie.item_id)} · ${esc(movie.title_zh)}${movie.item_id === watch.item_id ? '（已看）' : ''}</a>`).join('')}</div>` : ''}
    </details>
  </section>`;
}

async function renderLogisticPanel(panelEl, seq) {
  panelEl.innerHTML = loadingState('正在请求后端推荐结果…');
  const offset = (state.labPage - 1) * state.pageSize;
  const data = await api.listRecommendations({
    profile: state.profile,
    mode: state.labOrder,
    ranker: state.labRanker,
    excludeWatched: true,
    compare: state.labPage === 1,
    limit: state.pageSize,
    offset,
  });
  if (seq !== state.renderSeq) return;

  const prof = currentProfileOption();
  const historyText = data.personal_watch_count
    ? `已按 ${data.personal_watch_count} 部手动记录的电影更新预测${prof.history_count ? `，同时参考原画像的 ${prof.history_count} 部影片` : ''}`
    : state.profile === 'new' ? '新用户暂无观看历史' : `参考 ${prof.history_count} 部影片的真实历史观看`;
  const preferredIds = data.active_preferred_genre_ids || activePreferredGenreIds();
  const preferredNames = preferredIds.map(genreLabel);
  const pages = Math.max(1, Math.ceil(data.total / state.pageSize));
  const methods = { recommended: '首页最终推荐（多样性混排）', model: '只按模型完看概率', popular: '只按训练集观看热度' };
  const descriptions = {
    recommended: '与发现页「全部题材、推荐顺序」一致：有兴趣偏好且候选充足时，每 6 部安排约 4 部兴趣匹配、2 部跨题材探索。',
    model: '完全按逻辑回归预计“看到 80%”的概率从高到低排序，不做题材均衡。',
    popular: '仅按训练集观看记录数排序，不考虑当前用户的个人历史与兴趣。',
  };

  panelEl.innerHTML = `
    ${watchChanges(data, methods[state.labOrder])}
    <section class="panel lab-overview" aria-labelledby="lab-results-title">
      <div class="panel-heading">
        <div>
          <p class="kicker">当前示例用户 · ${esc(prof.label)}</p>
          <h2 id="lab-results-title" tabindex="-1">${data.last_watch ? '更新后的推荐' : '不同推荐策略的实时对照'}</h2>
        </div>
        <div class="panel-row">
          <button type="button" class="secondary" data-action="open-pref">调整兴趣偏好</button>
        </div>
      </div>
      <p class="caption">${esc(historyText)}${preferredNames.length ? ` · 当前兴趣：${esc(preferredNames.join('、'))}` : ''}。</p>
      ${data.last_watch ? '' : '<p class="caption">在下方任选一部影片，点击「记录观看」，即可在这里对比观看前后的排名和概率。</p>'}
      <div class="panel-row lab-actions">
        <label for="lab-order">对比策略</label>
        <select class="control" id="lab-order">
          ${Object.entries(methods).map(([k, v]) => `<option value="${k}" ${state.labOrder === k ? 'selected' : ''}>${v}</option>`).join('')}
        </select>
        ${state.profile === 'new' && !data.last_watch && state.dataset?.cold_start_ranker_available ? `
          <label for="lab-ranker">新用户冷启动打分</label>
          <select class="control" id="lab-ranker">
            <option value="optimized" ${state.labRanker === 'optimized' ? 'selected' : ''}>已训练八标签排序</option>
            <option value="baseline" ${state.labRanker === 'baseline' ? 'selected' : ''}>观看热度基线</option>
          </select>
        ` : ''}
      </div>
      <p class="caption">${descriptions[state.labOrder]} 模型版本：${esc(data.model_version || 'popularity_baseline')}。</p>
      <div class="profile-tiles">
        <div class="metric"><span>本页影片</span><strong>${data.items.length} 部</strong><small>共 ${countFmt(data.total)} 部可推荐候选</small></div>
        <div class="metric"><span>本页题材</span><strong>${data.page_genre_distribution.length} 种</strong><small>按每部影片的主题材统计</small></div>
        <div class="metric"><span>匹配当前兴趣</span><strong>${preferredIds.length ? `${data.page_interest_matches} / ${data.items.length}` : '未选择'}</strong><small>${preferredIds.length ? '至少一个标签符合当前兴趣' : '选择偏好后统计匹配数'}</small></div>
      </div>
      <div class="genre-summary" aria-label="本页主题材分布">
        ${data.page_genre_distribution.map(g => `<span>${esc(g.label_zh)} ${g.count} 部</span>`).join('')}
      </div>
    </section>
    <section class="lab-results" aria-label="推荐影片对比">
      ${cardsGrid(data.items, { showPrediction: true })}
      <nav class="pagination" aria-label="实验影片分页">
        <span class="caption" aria-live="polite">第 ${countFmt(offset + 1)}–${countFmt(offset + data.items.length)} 部，共 ${countFmt(data.total)} 部 · 第 ${state.labPage} / ${pages} 页</span>
        <div class="panel-row">
          <button type="button" class="secondary" data-action="lab-prev" ${state.labPage <= 1 ? 'disabled' : ''}>上一页</button>
          <button type="button" class="secondary" data-action="lab-next" ${state.labPage >= pages ? 'disabled' : ''}>下一页</button>
        </div>
      </nav>
    </section>
    ${renderEvalTable()}
    <details class="panel lab-help">
      <summary>数据从哪里来？训练、验证和测试切分统计</summary>
      ${renderDatasetSplits()}
    </details>`;
}

async function renderClustersPanel(panelEl, seq) {
  panelEl.innerHTML = loadingState('正在查询相似影片…');
  const pilot = state.dataset?.pilot_movies || [];
  if (pilot.length && !pilot.some(m => m.item_id === state.clusterMovieId)) {
    state.clusterMovieId = pilot[0].item_id;
  }
  const [selected, similar] = await Promise.all([
    api.getMovie(state.clusterMovieId),
    api.listSimilar(state.clusterMovieId, 6),
  ]);
  if (seq !== state.renderSeq) return;

  const isKmeans = similar.source === 'kmeans_cosine';
  panelEl.innerHTML = `<div class="lab-grid">
    <section class="panel">
      <div class="panel-heading">
        <h2>从一部电影找相似片</h2>
        <span class="badge ${isKmeans ? 'accent' : ''}">${esc(similar.source)}</span>
      </div>
      <div class="panel-row lab-actions">
        <label for="cluster-movie">参照影片</label>
        <select class="control" id="cluster-movie">
          ${pilot.map(m => `<option value="${m.item_id}" ${m.item_id === selected.item_id ? 'selected' : ''}>${esc(m.title_zh)} (${m.release_year ?? ''})</option>`).join('')}
        </select>
      </div>
      <p class="caption">
        ${esc((selected.genres || []).map(g => g.label_zh).join(' · '))} ·
        ${isKmeans ? `簇 #${similar.cluster_id}${similar.cluster_size ? `（簇内共 ${similar.cluster_size} 部）` : ''}，同簇优先按 TF-IDF 余弦相似度排序` : '后端暂未挂载 KMeans 聚类产物，当前自动回退全片库共同题材规则'}。
      </p>
      <ol class="lab-list">
        ${similar.items.map(item => {
          const shared = (item.shared_genre_ids || []).map(genreLabel).join('、');
          const right = item.similarity !== null && item.similarity !== undefined
            ? `相似度 ${Number(item.similarity).toFixed(3)}`
            : esc(item.movie.genres?.[0]?.label_zh || '其他');
          return sampleRow(item.movie, right, shared ? `共同题材：${esc(shared)}` : '无共同题材（同簇文本召回）');
        }).join('')}
      </ol>
    </section>
    <section class="panel">
      <h2>${isKmeans ? '聚类结果（TF-IDF + KMeans）' : '接口与降级说明'}</h2>
      <dl class="metric-legend">
        ${isKmeans ? `
          <div><dt>代表影片</dt><dd>${esc((similar.representative_titles || []).join('、') || '暂无')}</dd></div>
          <div><dt>模型配置</dt><dd>TF-IDF + KMeans · ${similar.k ?? '-'} 个簇 · 版本 ${esc(similar.model_version || '')}</dd></div>
          <div><dt>余弦轮廓系数</dt><dd>${similar.silhouette != null ? Number(similar.silhouette).toFixed(4) : '暂无'}</dd></div>
          <div><dt>排序规则</dt><dd>右侧数值为内容向量的余弦相似度，同簇影片优先召回，候选不足时从其余簇补齐；11,713 全片库中未覆盖的长尾影片自动回退 <code>genre_rule</code>。</dd></div>
        ` : `
          <div><dt>统一接口</dt><dd>详情页与本实验页共用 <code>GET /api/v1/movies/{item_id}/similar</code>。</dd></div>
          <div><dt>降级状态</dt><dd>未检测到 <code>models/clustering/results.json</code>，自动回退全片库共同题材召回。</dd></div>
        `}
      </dl>
    </section>
  </div>`;
}

async function renderQInteractiveView(panelEl, seq, modeSwitcherHtml) {
  let qData = state.qInteractiveState;
  if (!qData) {
    panelEl.innerHTML = modeSwitcherHtml + loadingState('正在查询 qtable-v2 实时决策…');
    qData = await api.interactiveQ(state.profile, state.qInteractiveHistory);
    if (seq !== state.renderSeq) return;
    state.qInteractiveState = qData;
  }

  const isTrainedQ = qData.source === 'q_table';
  const fbLabels = { start: '会话开始', low: '不感兴趣 (<20%)', medium: '一般 (20%–79%)', completed: '很喜欢 / 看完 (≥80%)' };
  const prefText = qData.state.preferred_genre_id ? genreLabel(qData.state.preferred_genre_id) : '冷启动（待首次喜欢后锁定）';
  const prevText = qData.state.previous_genre_id
    ? `${genreLabel(qData.state.previous_genre_id)} · ${fbLabels[qData.state.previous_feedback] || qData.state.previous_feedback}`
    : '会话初始状态';

  const maxQ = Math.max(0.01, ...(qData.q_values || []).map(v => Math.max(0, v.q_value)));
  const movie = qData.recommended_movie;

  const movieCardHtml = qData.finished
    ? `<div class="empty lab-actions">
        <h3>5 步真人交互已完成！</h3>
        <p>本次会话累计实时反馈奖励 <strong>${qData.total_reward.toFixed(2)} / 5.00</strong>，最终锁定偏好：${esc(prefText)}。</p>
        <button type="button" class="primary" data-action="q-interactive-reset">重新开始 5 步体验</button>
      </div>`
    : movie
      ? `<div class="q-live-card">
          <a href="${filmLink(movie.item_id)}" class="poster-frame">
            <img alt="《${esc(movie.title_zh)}》海报" width="280" height="420" src="${esc(movie.poster_url)}">
          </a>
          <div>
            <p class="kicker">第 ${qData.current_step} / ${qData.max_steps} 步 · Q 表选中题材「${esc(qData.recommended_genre_label_zh || '')}」</p>
            <h3><a href="${filmLink(movie.item_id)}">${esc(movie.title_zh)}</a></h3>
            <p class="caption">${movie.release_year ?? '年份未知'} · ${esc((movie.genres || []).map(g => g.label_zh).join(' / '))}</p>
            <p class="q-synopsis">${esc(movie.synopsis_zh || '点击查看影片详情')}</p>
            <div class="q-feedback-bar">
              <button type="button" class="primary q-btn-like" data-action="q-feedback" data-feedback="completed" data-item-id="${movie.item_id}" data-genre-id="${esc(qData.recommended_genre_id || '')}">❤️ 很喜欢 / 看完 (+1.0)</button>
              <button type="button" class="secondary q-btn-mid" data-action="q-feedback" data-feedback="medium" data-item-id="${movie.item_id}" data-genre-id="${esc(qData.recommended_genre_id || '')}">😐 一般 / 看一半 (+0.5)</button>
              <button type="button" class="secondary q-btn-low" data-action="q-feedback" data-feedback="low" data-item-id="${movie.item_id}" data-genre-id="${esc(qData.recommended_genre_id || '')}">👎 不感兴趣 (+0.1)</button>
              ${favoriteButton(movie)}
            </div>
          </div>
        </div>`
      : emptyState('暂无可推荐影片', '请重置后重试。');

  const historyTableHtml = qData.history.length
    ? `<div class="table-wrap"><table>
        <thead><tr><th>步</th><th>推荐题材与影片</th><th>你的实时反馈</th><th>单步奖励</th></tr></thead>
        <tbody>
          ${qData.history.map(h => `<tr>
            <td>${h.step}</td>
            <td>${esc(h.genre_label_zh)} · <a href="${filmLink(h.item_id)}">${esc(h.title_zh)}</a></td>
            <td>${esc(fbLabels[h.feedback] || h.feedback)}</td>
            <td class="sim-reward">${h.reward.toFixed(2)}</td>
          </tr>`).join('')}
        </tbody>
      </table></div>`
    : '';

  panelEl.innerHTML = `${modeSwitcherHtml}
    <div class="lab-grid">
      <section class="panel">
        <div class="panel-heading">
          <h2>真人实时交互 · 5 步 Q-learning 决策</h2>
          <div class="panel-row">
            <span class="badge ${isTrainedQ ? 'mint' : ''}">${esc(qData.source)} · ${esc(qData.model_version || 'preview')}</span>
            <button type="button" class="secondary" data-action="q-interactive-reset">重置会话</button>
          </div>
        </div>
        <p class="caption">由<strong>你本人</strong>点击反馈驱动 MDP 状态转移，后端实时查询已训练的 <code>qtable-v2</code> 决策下一步题材与影片（冷启动下首次点击「很喜欢」后将自动锁定会话偏好）。</p>
        <div class="q-state-pills">
          <span class="badge accent">当前偏好：${esc(prefText)}</span>
          <span class="badge">上步状态：${esc(prevText)}</span>
        </div>
        ${movieCardHtml}
        ${historyTableHtml}
      </section>
      <section class="panel">
        <div class="panel-heading">
          <h2>当前状态 7 题材 Q 值透视</h2>
          <span class="kicker">累计奖励 ${qData.total_reward.toFixed(2)} / 5.00</span>
        </div>
        <p class="caption">展示当前状态 <code>s=(step=${qData.current_step}, pref, prev, fb)</code> 下，训练好的 Q 表对 7 个动作题材的预期长期回报估计，金色高亮为本步选中动作。</p>
        ${qData.q_values.length ? `<div class="bars">
          ${qData.q_values.map(qv => `<div class="q-val-row ${qv.is_chosen ? 'is-chosen' : ''}">
            <div class="bar-label">
              <span>${esc(qv.label_zh)}${qv.is_chosen ? ' ★ 本步选中' : ''}${qv.available ? '' : '（已无候选）'}</span>
              <strong>${qv.q_value.toFixed(3)}</strong>
            </div>
            <div class="bar"><i style="width:${Math.max(4, Math.min(100, (Math.max(0, qv.q_value) / maxQ) * 100))}%"></i></div>
          </div>`).join('')}
        </div>` : '<p class="caption lab-actions">5 步会话已结束，点击左侧「重新开始」可再次观察不同反馈路径下的 Q 值动态变化。</p>'}
        <div class="flow">
          <div><strong>实时在线验证</strong>真人逐步反馈检验策略响应</div>
          <div><strong>离线统计验证</strong>切右侧看 5,000 回合评估</div>
          <div><strong>模型版本</strong>${esc(qData.model_version || 'rule_preview')}</div>
        </div>
      </section>
    </div>`;
}

async function renderQLearningPanel(panelEl, seq) {
  const modeSwitcherHtml = `<div class="shelf-tabs" aria-label="Q-learning 模式切换">
    <button type="button" class="pill" data-action="q-mode" data-mode="interactive" aria-pressed="${state.qMode === 'interactive'}">⚡ 真人实时交互（5 步反馈）</button>
    <button type="button" class="pill" data-action="q-mode" data-mode="simulation" aria-pressed="${state.qMode === 'simulation'}">📊 离线仿真对照（三策略 + 5,000 回合评估）</button>
  </div>`;

  if (state.qMode === 'interactive') {
    return renderQInteractiveView(panelEl, seq, modeSwitcherHtml);
  }

  let sim = state.simulationResult;
  if (state.simulationTurns > 0 && (!sim || sim.seed !== state.simulationSeed || sim.steps !== state.simulationTurns)) {
    panelEl.innerHTML = modeSwitcherHtml + loadingState('正在后端运行多步仿真…');
    sim = await api.simulateQ(state.profile, state.simulationSeed, state.simulationTurns);
    if (seq !== state.renderSeq) return;
    state.simulationResult = sim;
  }

  const primaryTrace = sim?.traces?.[0];
  const popTrace = sim?.traces?.[1];
  const greedyTrace = sim?.traces?.[2];
  const turns = state.simulationTurns;
  const feedbackMap = { start: '会话开始', low: '观看<20%', medium: '20%–79%', completed: '看到≥80%' };
  const isTrainedQ = (sim?.source || (state.dataset?.q_table_available ? 'q_table' : 'rule_preview')) === 'q_table';
  const primaryLabel = isTrainedQ ? 'Q-learning 策略 (q_policy)' : '多步规则预览 (rule_preview)';
  const modelVersion = sim?.model_version || state.dataset?.q_model_version || null;
  const envVersion = sim?.environment_version || state.dataset?.q_environment_version || 'kion-session-v2';
  const rlEval = state.dataset?.rl_evaluation;
  const rlScenarioNames = {
    cold_start: '冷启动新用户',
    history_validation: '验证画像历史',
    history_test: '测试画像历史',
  };

  const rlEvalHtml = rlEval?.scenarios && Object.keys(rlEval.scenarios).length
    ? `<details class="panel lab-help" open>
        <summary>查看 Q-learning 离线仿真评估（${countFmt(rlEval.n_episodes || 5000)} 回合 · ${esc(modelVersion || '')}）</summary>
        <p class="caption">训练回合数：${countFmt(rlEval.training?.episodes || 50000)} · 收敛状态数：${countFmt(rlEval.training?.state_count || 0)} · 评估说明：结果为仿真环境中的表现，非线上 A/B。</p>
        <div class="table-wrap"><table>
          <thead><tr><th>评估场景</th><th>Q-learning 累计奖励</th><th>热门基线</th><th>相对热门提升</th><th>单步贪心基线</th><th>Q-learning 80% 达标率</th></tr></thead>
          <tbody>
            ${Object.entries(rlEval.scenarios).map(([key, pols]) => {
              const qm = pols.q_policy?.mean ?? 0;
              const pm = pols.popularity?.mean ?? 0;
              const gm = pols.greedy?.mean ?? 0;
              const lift = pm > 0 ? `${((qm - pm) / pm * 100).toFixed(2)}%` : '-';
              const cr = pols.q_policy?.completion_rate != null ? `${(pols.q_policy.completion_rate * 100).toFixed(1)}%` : '-';
              return `<tr>
                <td>${esc(rlScenarioNames[key] || key)}</td>
                <td class="sim-reward">${qm.toFixed(3)}</td>
                <td>${pm.toFixed(3)}</td>
                <td>+${lift}</td>
                <td>${gm.toFixed(3)}</td>
                <td>${cr}</td>
              </tr>`;
            }).join('')}
          </tbody>
        </table></div>
      </details>`
    : '';

  const activePrefText = sim?.preferred_genre_ids?.length
    ? `当前仿真偏好：${sim.preferred_genre_ids.map(genreLabel).join('、')}`
    : state.profile === 'new' ? '当前仿真偏好：空（冷启动，首次达标后自动识别偏好）' : '当前画像默认偏好';

  panelEl.innerHTML = `${modeSwitcherHtml}<div class="lab-grid">
    <section class="panel">
      <div class="panel-heading">
        <h2>多步推荐仿真（${isTrainedQ ? '已接入表格 Q-learning' : '规则预览'}）</h2>
        <span class="kicker">随机种子 ${state.simulationSeed}</span>
      </div>
      <p class="caption">调用 <code>POST /api/v1/experiments/q-learning</code>，在 KION 训练集条件观看分布上运行 1–5 步连续推荐。三条策略共用同一随机种子，较短步数为较长步数的严格前缀。${esc(activePrefText)}。</p>
      <div class="panel-row lab-actions">
        <button type="button" class="primary" data-action="sim-step" ${turns >= 5 ? 'disabled' : ''}>推进一步 ${icon('arrow')}</button>
        <button type="button" class="secondary" data-action="sim-run" ${turns >= 5 ? 'disabled' : ''}>跑完 5 步</button>
        <button type="button" class="secondary" data-action="sim-reset">重置</button>
        <button type="button" class="secondary" data-action="sim-seed">换一组随机种子</button>
      </div>
      ${primaryTrace ? `<div class="table-wrap"><table>
        <thead><tr><th>步</th><th>上一步状态</th><th>${esc(primaryLabel)}</th><th>单步奖励</th><th>热门基线</th><th>单步贪心基线</th></tr></thead>
        <tbody>
          ${primaryTrace.rounds.map((r, i) => {
            const p = popTrace.rounds[i];
            const g = greedyTrace.rounds[i];
            const st = r.state.previous_genre_id
              ? `${genreLabel(r.state.previous_genre_id)} · ${feedbackMap[r.state.previous_feedback] || r.state.previous_feedback}`
              : '会话开始';
            return `<tr>
              <td>${r.step}</td>
              <td>${esc(st)}</td>
              <td>${esc(r.genre_label_zh)} · ${esc(r.title_zh)}</td>
              <td class="sim-reward">${r.reward.toFixed(2)}</td>
              <td>${esc(p.title_zh)} · ${p.reward.toFixed(2)}</td>
              <td>${esc(g.title_zh)} · ${g.reward.toFixed(2)}</td>
            </tr>`;
          }).join('')}
        </tbody>
      </table></div>` : '<div class="lab-actions empty">点击「推进一步」或「跑完 5 步」，实时运行已训练的表格 Q-learning 与两条基线策略并对比轨迹。</div>'}
    </section>
    <section class="panel">
      <div class="panel-heading">
        <h2>累计仿真奖励</h2>
        <span class="badge ${isTrainedQ ? 'accent' : ''}">${esc(sim?.source || (isTrainedQ ? 'q_table' : 'rule_preview'))}</span>
      </div>
      <p class="caption">第 ${turns} / 5 步 · 累计奖励上限为已走步数</p>
      <div class="bars">
        <div>
          <div class="bar-label"><span>${esc(primaryLabel)}</span><strong>${(primaryTrace?.total_reward || 0).toFixed(2)}</strong></div>
          <div class="bar"><i style="width:${turns ? (primaryTrace.total_reward / turns) * 100 : 0}%"></i></div>
        </div>
        <div>
          <div class="bar-label"><span>热门基线 (popularity)</span><strong>${(popTrace?.total_reward || 0).toFixed(2)}</strong></div>
          <div class="bar alt"><i style="width:${turns ? (popTrace.total_reward / turns) * 100 : 0}%"></i></div>
        </div>
        <div>
          <div class="bar-label"><span>单步贪心基线 (greedy)</span><strong>${(greedyTrace?.total_reward || 0).toFixed(2)}</strong></div>
          <div class="bar alt2"><i style="width:${turns ? (greedyTrace.total_reward / turns) * 100 : 0}%"></i></div>
        </div>
      </div>
      <div class="flow">
        <div><strong>状态</strong>步数、偏好、上一步题材与反馈</div>
        <div><strong>动作</strong>7 个主类型，选达标率最高未推片</div>
        <div><strong>奖励</strong>条件分布采样观看比例 ÷ 100</div>
      </div>
      <p class="caption">模型版本：${esc(modelVersion || 'rule_preview')} · 仿真环境：${esc(envVersion)}。</p>
    </section>
  </div>${rlEvalHtml}`;
}

export async function renderLab(container) {
  const seq = state.renderSeq;
  const totalMovies = state.dataset?.movie_count || 11713;
  const clusterTabLabel = state.dataset?.clustering_available ? '相似影片 · KMeans 聚类' : '相似影片 · 题材规则';
  const qTabLabel = state.dataset?.q_table_available ? '多步推荐 · Q-learning' : '多步推荐 · 仿真预览';

  container.innerHTML = `<div class="container page lab-page">
    <div class="page-top">
      <p class="kicker">KION · 前后端联调实验台</p>
      <h1>推荐实验</h1>
      <p>在 ${countFmt(totalMovies)} 部全片库中实时调用后端 API，对照不同画像与推荐策略的片单、完看概率、相似召回与多步仿真结果。</p>
    </div>
    <div class="lab-tabs" aria-label="推荐方法">
      <button type="button" class="pill" data-action="lab" data-tab="logistic" aria-pressed="${state.labTab === 'logistic'}">推荐效果对比</button>
      <button type="button" class="pill" data-action="lab" data-tab="clusters" aria-pressed="${state.labTab === 'clusters'}">${clusterTabLabel}</button>
      <button type="button" class="pill" data-action="lab" data-tab="q" aria-pressed="${state.labTab === 'q'}">${qTabLabel}</button>
    </div>
    <div id="lab-panel"></div>
    <div id="lab-history"></div>
  </div>`;

  const panelEl = document.getElementById('lab-panel');
  const historyEl = document.getElementById('lab-history');
  try {
    const tasks = [];
    if (state.labTab === 'logistic') tasks.push(renderLogisticPanel(panelEl, seq));
    else if (state.labTab === 'clusters') tasks.push(renderClustersPanel(panelEl, seq));
    else tasks.push(renderQLearningPanel(panelEl, seq));

    tasks.push(
      renderHistorySection().then(html => {
        if (seq === state.renderSeq && historyEl) historyEl.innerHTML = html;
      })
    );
    await Promise.all(tasks);
  } catch (err) {
    if (seq !== state.renderSeq) return;
    panelEl.innerHTML = emptyState('实验数据加载失败', err.message || '请稍后重试');
  }
}
