"""Build a non-destructive A/B preview that uses the evaluated cold-start artifact."""
from pathlib import Path
import hashlib,json,os,re,sys
import numpy as np
ROOT=Path.cwd()
OUT=Path(sys.argv[1])
UI=ROOT/'frontend/demo.html'
genres=['动作','科幻','动画','奇幻','喜剧','剧情','悬疑','惊悚']
def js(x): return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def encode(p):
    z=np.load(p)
    return {'config':z['config'].tolist(),'rows':{
        str(i):[z[k][:,j].tolist() for k in ('lift','exposure','rate')] for j,i in enumerate(z['ids'])}}
original=UI.read_text()
baseline_hash=hashlib.sha256(original.encode()).hexdigest()
m={'demo':encode(OUT/'demo40_tag_model.npz'),
   'full':encode(OUT/'production-proxy/full_ui_eight_tags_tag_model.npz')}
header='<aside class="container" style="padding-top:12px;font-size:13px;color:#c3c4cf"><span id="ranker-mode"></span> · <a href="?ranker=baseline">按观看热度评分</a> · <a href="?ranker=optimized">用已训练的偏好评分</a><br>比较新用户选择兴趣后的推荐；两种方式都混合不同题材。影片下的观看概率均来自校准逻辑回归。</aside>'
insertion="""const rankerMode = new URLSearchParams(location.search || '').get('ranker');
const coldCandidate = rankerMode === 'baseline' ? undefined :
  window.yingxuColdCandidate?.[fullCatalog ? 'full' : 'demo'];
document.getElementById('ranker-mode').textContent = coldCandidate
  ? '标签推荐：使用已训练的偏好评分' : '标签推荐：使用观看热度评分';
const coldTagOrder = ['动作','科幻','动画','奇幻','喜剧','剧情','悬疑','惊悚'];
"""
scoring="""function coldStartScore(movie) {
  const base = Math.log1p(movie.count);
  const preferred = account().preferences;
  const selected = coldTagOrder.flatMap((tag, i) => preferred.includes(tag) ? [i] : []);
  const feat = coldCandidate?.rows[movie.id];
  if (!feat || !selected.length || !movie.tags.some(tag => preferred.includes(tag))) return base;
  const [a,b,c] = coldCandidate.config;
  const [lift, exposure, rate] = feat;
  const mean = x => selected.reduce((acc,i) => acc+x[i],0)/selected.length;
  const tagHits = selected.filter(i => movie.tags.includes(coldTagOrder[i])).length;
  return base+a*mean(lift)+b*mean(rate)+c*Math.max(0,tagHits-1)+0.10*a*mean(exposure);
}
"""
page=original.replace('<main id="app"></main>',header+'\n<main id="app"></main>')
catalog_path=os.path.relpath(ROOT/'artifacts/kion_all_films/web_catalog.js',OUT)
page=page.replace('../artifacts/kion_all_films/web_catalog.js',catalog_path)
rl_path = Path(os.path.relpath(ROOT / 'reinforcement', OUT)).as_posix()
page = page.replace('../reinforcement/', rl_path + '/')
page=page.replace('assets/hero-',os.path.relpath(ROOT/'frontend/assets',OUT)+'/hero-')
page=page.replace('../data/posters/',os.path.relpath(ROOT/'data/posters',OUT)+'/')
page=page.replace('\n<script>\n','\n<script src="cold_start_candidate.js"></script>\n<script>\n',1)
page=page.replace('const fullCatalog = window.yingxuFullCatalog;','const fullCatalog = window.yingxuFullCatalog;\n'+insertion)
page=page.replace("const storageKey = 'yingxu-movie-demo-v1';","const storageKey = 'yingxu-cold-start-experiment-v1';")
page,replaced=re.subn(r'function coldStartScore\(movie\) \{\n.*?\n\}',lambda _:scoring.rstrip(),page,count=1,flags=re.S)
assert replaced==1, 'Source HTML must expose exactly one coldStartScore(movie) function.'
assert page!=original and page.count('function coldStartScore(movie)')==1 and page.count('cold_start_candidate.js')==1
(OUT/'cold_start_candidate.js').write_text('window.yingxuColdCandidate = '+js(m)+';\n')
(OUT/'demo.html').write_text(page)
assert hashlib.sha256(UI.read_bytes()).hexdigest()==baseline_hash
test=(ROOT/'frontend/test_recommendations.cjs').read_text()
test=test.replace("../artifacts/kion_all_films/web_catalog.js",catalog_path)
test=test.replace("function boot(initialStorage = {}, fullCatalog) {","""const candidatePayload = {window:{}};
vm.runInNewContext(readFileSync(join(__dirname, 'cold_start_candidate.js'),'utf8'),candidatePayload);
function boot(initialStorage = {}, fullCatalog, mode = '') {""")
test=test.replace("assert, console, URL, location: {hash: ''},","assert, console, URL, URLSearchParams, location: {hash: '', search: mode},")
test=test.replace("yingxuFullCatalog: fullCatalog,","yingxuFullCatalog: fullCatalog, yingxuColdCandidate: candidatePayload.window.yingxuColdCandidate,")
test+="""\nfor (const movie of JSON.parse(json.dataset).movies) {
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
"""
(OUT/'test_recommendations.cjs').write_text(test)
