// Run the actual inline application in a minimal DOM; no duplicated ranking code.
const assert = require('node:assert/strict');
const {existsSync, readFileSync} = require('node:fs');
const {join} = require('node:path');
const {pathToFileURL} = require('node:url');
const vm = require('node:vm');

const html = readFileSync(join(__dirname, 'demo.html'), 'utf8');
const script = html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
const json = Object.fromEntries([...html.matchAll(/<script type="application\/json" id="([^"]+)">([\s\S]*?)<\/script>/g)]
  .map(([, id, value]) => [id, value]));
const fullCatalogPath = join(__dirname, '../kion_all_films/web_catalog.js');

const candidatePayload = {window:{}};
vm.runInNewContext(readFileSync(join(__dirname, 'cold_start_candidate.js'),'utf8'),candidatePayload);
function boot(initialStorage = {}, fullCatalog, mode = '') {
  const storage = {...initialStorage};
  const nodes = new Map();
  const handlers = new Map();
  function node(key) {
    if (!nodes.has(key)) nodes.set(key, {
      textContent: json[key.slice(1)] || '', innerHTML: '', value: '', open: false, opens: 0,
      src: key === '#full-catalog' ? pathToFileURL(fullCatalogPath).href : '',
      dataset: {}, classList: {toggle() {}, contains() { return false; }},
      setAttribute() {}, removeAttribute() {}, focus() {},
      querySelector: child => node(`${key} ${child}`), querySelectorAll: () => [],
      addEventListener(type, callback) { handlers.set(`${key}:${type}`, callback); },
      showModal() { this.open = true; this.opens++; }, close() { this.open = false; },
    });
    return nodes.get(key);
  }
  const context = vm.createContext({
    assert, console, URL, URLSearchParams, location: {hash: '', search: mode},
    crypto: {getRandomValues: values => values.fill(123)},
    document: {
      getElementById: id => node(`#${id}`), querySelector: node, querySelectorAll: () => [],
      addEventListener: (type, callback) => handlers.set(type, callback),
    },
    window: {
      yingxuFullCatalog: fullCatalog, yingxuColdCandidate: candidatePayload.window.yingxuColdCandidate,
      localStorage: {getItem: key => storage[key] || null, setItem: (key, value) => { storage[key] = value; }},
      setTimeout: () => 1, clearTimeout() {}, scrollTo() {}, addEventListener() {},
    },
  });
  vm.runInContext(script, context, {filename: 'demo.html'});
  vm.runInContext(`
    const ids = items => [...items].map(movie => movie.id);
    const linkedIds = markup => [...markup.matchAll(/href="#film\\/(\\d+)"/g)].map(match => Number(match[1]));
  `, context);
  return {
    run: code => vm.runInContext(code, context), storage, node,
    click: (action, extra = {}) => handlers.get('click')({target: {closest: () => ({
      dataset: {action, ...extra}, setAttribute() {},
    })}}),
    change: (id, value) => {
      const target = node(`#${id}`);
      target.id = id;
      target.value = value;
      handlers.get('change')({target});
    },
    cancel: () => handlers.get('#preferences:cancel')(),
  };
}

const app = boot();
app.run(`
  const originalCatalog = JSON.stringify(movies);
  account().preferences = [];
  const noPreferences = rankRecommendations(movies);
  assert.equal(noPreferences.length, movies.length);
  assert.equal(new Set(ids(noPreferences)).size, movies.length);
  assert.deepEqual(ids(rankRecommendations([...movies].reverse())), ids(noPreferences));
  assert(new Set(noPreferences.slice(0, 24).map(movie => movie.genre)).size > 1);
  for (let mask = 1; mask < 256; mask++) {
    const chosen = genres.filter((genre, i) => mask & (1 << i));
    account().preferences = chosen;
    const ranked = rankRecommendations(movies);
    const top = ranked.slice(0, 24);
    const matches = movie => movie.tags.some(tag => chosen.includes(tag));
    const matchingSupply = movies.filter(matches).length;
    const otherSupply = movies.length - matchingSupply;
    assert.equal(new Set(ids(ranked)).size, movies.length);
    assert.deepEqual([...ids(ranked)].sort((a,b) => a-b), [...ids(movies)].sort((a,b) => a-b));
    assert(top.filter(matches).length >= Math.min(16, matchingSupply), 'interests need their available share');
    assert(top.filter(movie => !matches(movie)).length >= Math.min(8, otherSupply), 'discovery needs its available share');
    assert.deepEqual(ids(rankRecommendations([...movies].reverse())), ids(ranked));
    account().preferences = [...chosen].reverse();
    assert.deepEqual(ids(rankRecommendations(movies)), ids(ranked), 'tag selection order must not change results');
  }
  assert.equal(JSON.stringify(movies), originalCatalog, 'ranking must not mutate the catalog');
  account().preferences = ['悬疑'];
  const noMatch = movies.filter(movie => !movie.tags.includes('悬疑'));
  assert.deepEqual([...ids(rankRecommendations(noMatch))].sort((a,b) => a-b), ids(noMatch).sort((a,b) => a-b));
  assert.deepEqual(ids(rankRecommendations([])), []);
  assert.deepEqual(ids(rankRecommendations([movies[0]])), [movies[0].id]);
  profile = 'history';
  account().preferences = [];
  const finished = new Set(data.profileHistory.filter(row => row.pct >= 80).map(row => row.id));
  const unfinished = new Set(data.profileHistory.filter(row => row.pct < 80).map(row => row.id));
  const warm = rankRecommendations(movies);
  assert.equal(warm.length, movies.length - finished.size);
  assert(warm.every(movie => !finished.has(movie.id)));
  for (const id of unfinished) assert(warm.some(movie => movie.id === id));
  assert.deepEqual(ids(rankRecommendations([...movies].reverse())), ids(warm));
  for (const movie of movies) {
    assert(Number.isFinite(score(movie)) && score(movie) >= 0 && score(movie) <= 1);
    assert.equal(score(movie), modelData.profiles.history.items.find(row => row.item_id === movie.id).completion_probability);
  }
  const probabilities = movies.map(score);
  account().preferences = ['剧情'];
  rankRecommendations(movies);
  assert.deepEqual(movies.map(score), probabilities, 'diversity and explicit tags must not alter model probabilities');
  simulationTurns = 5;
  const simulation = JSON.stringify(simulate(true));
  const realScore = score;
  score = () => { throw Error('Q preview must not consume supervised model probabilities'); };
  assert.equal(JSON.stringify(simulate(true)), simulation);
  score = realScore;

  const escapedCard = cards([{...movies[0], synopsis:'<img src=x onerror="alert(1)"> & plot'}]);
  assert(escapedCard.includes('&lt;img src=x onerror=&quot;alert(1)&quot;&gt; &amp; plot'));
  assert(!escapedCard.includes('<img src=x'));
  const localizedMovie = {...movies[0], synopsis:'一名旅人在陌生城市寻找失散的家人。',
    synopsisEn:'ORIGINAL_ENGLISH_SYNOPSIS_MUST_NOT_BE_RENDERED'};
  for (const markup of [cards([localizedMovie]), detail(localizedMovie)]) {
    assert(markup.includes(localizedMovie.synopsis), 'cards and fallback details must show the Chinese synopsis');
    assert(!markup.includes(localizedMovie.synopsisEn), 'legacy English synopsis must never be rendered');
  }
  for (const synopsis of [undefined, null, '', '   ']) {
    const fallback = cards([{...movies[0], synopsis}]);
    assert(/暂无.*简介/.test(fallback));
    assert(!fallback.includes('>undefined<') && !fallback.includes('>null<'));
  }
  const predictionCards = cards(warm.slice(0, 6), true);
  assert.equal((predictionCards.match(/class="movie-synopsis"/g) || []).length, 6);
  assert.equal((predictionCards.match(/class="movie-prediction"/g) || []).length, 6);
  assert.equal((predictionCards.match(/class="movie-stat"/g) || []).length, 6);
  assert(!/movie-reason|根据历史观看偏好推荐/.test(predictionCards), 'cards should not repeat the same recommendation reason');
  const help = logistic();
  for (const term of ['80%', 'AUC', 'Log Loss', '0.5', '累计', '观看记录']) assert(help.includes(term));
  assert(/不是准确率/.test(help));
  assert(/规则|标签/.test(clusters()) && /尚未训练/.test(clusters()));
  assert(/规则/.test(qLearning()));
  profile = 'new';
  account().preferences = [];
`);

assert.equal(app.node('#preferences').opens, 1, 'first visit prompts for optional tags');
app.click('close-pref');
assert.equal(app.node('#preferences').open, false);
assert.equal(boot(app.storage).node('#preferences').opens, 0, 'skip persists across reload');
const escape = boot();
escape.cancel();
assert.equal(boot(escape.storage).node('#preferences').opens, 0, 'Escape also records the skip');
const select = boot();
select.click('choose-pref', {genre: '悬疑'});
select.click('choose-pref', {genre: '剧情'});
select.click('apply-pref');
assert.equal(select.node('#preferences').open, false);
const reloaded = boot(select.storage);
assert.equal(reloaded.node('#preferences').opens, 0);
reloaded.run(`assert.deepEqual(account().preferences, ['悬疑', '剧情']);`);
app.run(`
  profile = 'history'; account().preferences = []; search = '机器人总动员'; order = 'recommended';
  renderCatalog();
  assert(document.querySelector('#catalog-results').innerHTML.includes('机器人总动员'), 'explicit search must find watched movies');
`);
console.log('Passed: 255 tag combinations, soft preference/discovery balance, deterministic complete rankings, untouched probabilities, card safety, Q isolation and onboarding.');

if (existsSync(fullCatalogPath)) {
  const generated = {window: {}};
  vm.runInNewContext(readFileSync(fullCatalogPath, 'utf8'), generated);
  const full = boot({}, generated.window.yingxuFullCatalog);
  full.run(`
    assert.equal(movies.length, 11713);
    assert.equal(films.size, movies.length);
    assert.equal(profileOptions.size, 6);
    assert.equal(new Set(fullCatalog.demoProfiles.map(item => item.genre)).size, 5);
    assert.equal(modelScores.new.size, movies.length);
    for (const movie of movies) {
      assert(typeof movie.synopsis === 'string' && /[\u3400-\u9fff]/u.test(movie.synopsis),
        'full-catalog synopsis must contain Chinese: ' + movie.id);
      assert(!('synopsisEn' in movie), 'full catalog must not export an English synopsis: ' + movie.id);
    }
    const originalCatalog = JSON.stringify(movies);
    const results = () => document.querySelector('#catalog-results').innerHTML;
    const visibleIds = () => linkedIds(results());
    assert.equal(visibleIds().length, 24);
    const firstPage = visibleIds();
    catalogPage = 2;
    renderCatalog();
    assert.equal(visibleIds().length, 24);
    assert(visibleIds().every(id => !firstPage.includes(id)));
    order = 'popular'; catalogPage = 489;
    renderCatalog();
    assert.equal(visibleIds().length, 1);
    assert(results().includes('11,713'));
    search = '4495'; renderCatalog();
    assert.deepEqual(visibleIds(), [4495]);
    assert(films.get(4495).poster.includes('4495-'));
    assert(detail(films.get(12519)).includes('alt="暂无海报"'));
    search = ''; filter = '纪录片'; profile = 'history-animation'; order = 'recommended';
    renderCatalog();
    assert(visibleIds().length > 0 && visibleIds().every(id => films.get(id).tags.includes('纪录片')), 'hard genre filter must never inject discovery from outside the candidates');
    filter = '全部';

    const first24 = new Set();
    const typeDistributions = new Set();
    const summaries = [];
    for (const option of profileOptions.values()) {
      profile = option.id;
      account().preferences = [];
      const preferred = activePreferences();
      const matches = movie => movie.tags.some(tag => preferred.includes(tag));
      const ranked = rankRecommendations(movies);
      const watched = new Set(option.history.filter(row => row.pct >= 80).map(row => row.id));
      const eligible = movies.filter(movie => !watched.has(movie.id));
      assert.equal(modelScores[profile].size, movies.length);
      assert(option.history.every(row => row.day < modelData.as_of));
      assert.deepEqual([...ids(ranked)].sort((a,b) => a-b), ids(eligible).sort((a,b) => a-b));
      assert.deepEqual(ids(rankRecommendations([...movies].reverse())), ids(ranked));
      for (const movie of ranked) {
        assert(Number.isFinite(score(movie)));
        assert.equal(score(movie), modelScores[profile].get(movie.id));
      }
      if (profile !== 'new') {
        let remainingMatches = ranked.filter(matches).length;
        let remainingOthers = ranked.length - remainingMatches;
        for (let start = 0; start + 24 <= ranked.length; start += 24) {
          const page = ranked.slice(start, start + 24);
          const n = page.filter(matches).length;
          if (remainingMatches >= 16 && remainingOthers >= 8) {
            assert.equal(n, 16, option.label + ' needs 16 interests and 8 discoveries per full page with enough supply');
          }
          remainingMatches -= n;
          remainingOthers -= 24 - n;
        }
        assert.equal(ranked.slice(0, 24).filter(matches).length, 16);
        assert(logistic().includes(option.label) && historicalPanel().includes(option.label));
      }
      const top = ranked.slice(0, 24);
      const distribution = [...new Set(top.map(movie => movie.genre))].sort()
        .map(genre => [genre, top.filter(movie => movie.genre === genre).length]);
      first24.add(ids(top).join(','));
      typeDistributions.add(JSON.stringify(distribution));
      summaries.push({user:option.label, types:distribution.length,
        matches:preferred.length ? top.filter(matches).length : null,
        animationPrimary:top.filter(movie => movie.genre === '动画').length,
        scifiComedy:top.filter(movie => movie.tags.includes('科幻') && movie.tags.includes('喜剧')).length,
        distribution});
    }
    assert.equal(first24.size, 6, 'all six example users should have different leading recommendations');
    assert(typeDistributions.size >= 3, 'different interests should produce visibly different genre distributions');
    assert.equal(JSON.stringify(movies), originalCatalog);
    console.log('Six-user Top24:', JSON.stringify(summaries));

    profile = 'history-scifi'; account().preferences = []; filter = '全部'; search = ''; order = 'recommended'; catalogPage = 1;
    renderCatalog();
    labOrder = 'recommended'; labPage = 1;
    const labFirst = linkedIds(logistic());
    assert.equal(labFirst.length, 24, 'lab must show a complete page rather than five films');
    assert.deepEqual(labFirst, visibleIds(), 'default experiment view must use the homepage ordering');
    assert.deepEqual(labFirst, ids(rankRecommendations(movies).slice(0, 24)));
  `);
  full.click('lab-next');
  full.run(`
    const labSecond = linkedIds(document.querySelector('#lab-panel').innerHTML);
    assert.equal(labSecond.length, 24);
    assert(labSecond.every(id => !labFirst.includes(id)));
    assert.deepEqual(labSecond, ids(rankRecommendations(movies).slice(24, 48)));
  `);
  full.change('lab-order', 'model');
  full.run(`
    assert.equal(labPage, 1, 'changing comparison resets pagination');
    const modelList = eligibleMovies(movies).sort((a,b) => score(b)-score(a) || b.count-a.count || a.id-b.id);
    const modelVisible = linkedIds(document.querySelector('#lab-panel').innerHTML);
    assert.deepEqual(modelVisible, ids(modelList.slice(0, 24)));
    for (let i=1; i<modelVisible.length; i++) assert(score(films.get(modelVisible[i-1])) >= score(films.get(modelVisible[i])));
  `);
  full.change('lab-order', 'popular');
  full.run(`
    const popularList = eligibleMovies(movies).sort((a,b) => b.count-a.count || a.id-b.id);
    assert.deepEqual(linkedIds(document.querySelector('#lab-panel').innerHTML), ids(popularList.slice(0, 24)));
    const probabilities = movies.map(score);
    account().preferences = ['剧情'];
    rankRecommendations(movies); logistic();
    assert.deepEqual(movies.map(score), probabilities);
    const [scifi, animation] = fullCatalog.demoProfiles;
    for (const item of [scifi, animation]) {
      profile = item.id;
      assert.equal(account().favorites.length, 0);
      if (item === scifi) account().favorites.push(4495);
    }
    search = String(viewer().history.find(row => row.pct >= 80).id);
    filter = '全部'; order = 'recommended'; renderCatalog();
    assert(visibleIds().includes(Number(search)), 'explicit search must still find already-watched films');
  `);
  full.run('labPage = 3; catalogPage = 2;');
  full.change('profile', 'history-comedy');
  full.run(`assert.equal(labPage, 1); assert.equal(catalogPage, 1);`);
  console.log('Passed: full library, six distinct user rankings, every eligible 16+8 page, hard filters, browsing, lab modes/pagination and account isolation.');
} else {
  console.log('Not checked: full-catalog behavior; local web_catalog.js is absent.');
}

for (const movie of JSON.parse(json.dataset).movies) {
  for (const resource of [movie.poster, movie.hero].filter(Boolean)) {
    assert(existsSync(join(__dirname, resource)), `Missing preview resource: ${resource}`);
  }
}
const baseline = boot({}, undefined, '?ranker=baseline');
assert.equal(baseline.node('#ranker-mode').textContent, '标签推荐：使用观看热度评分');
assert.equal(app.node('#ranker-mode').textContent,'标签推荐：使用已训练的偏好评分');
const verifyRank = `
  profile = 'new';
  account().preferences = ['动作'];
  assert(movies.every(movie => Number.isFinite(coldStartScore(movie))));
  const actionScores = movies.filter(movie => movie.tags.includes('动作')).map(coldStartScore).join(',');
`;
app.run(verifyRank); baseline.run(verifyRank);
baseline.run('assert(movies.every(movie => coldStartScore(movie) === Math.log1p(movie.count)));');
assert.notEqual(app.run('actionScores'), baseline.run('actionScores'));
console.log('Passed: trained cold-start scoring, shared diversity rules, baseline toggle and local preview assets.');
