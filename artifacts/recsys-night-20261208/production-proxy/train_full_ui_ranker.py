"""Train tag-conditional rankings and evaluate both the demo and the full catalog."""
from pathlib import Path
import hashlib, json, re, sys
from collections import defaultdict
from functools import lru_cache
import numpy as np
import pandas as pd
from models.logistic.evaluate_cold_start import GENRES as DEMO_GENRES, ALIASES as DEMO_ALIASES, rank, bootstrap
from frontend.build_full_catalog import GENRE_LABEL

ROOT=Path.cwd()
DATA=ROOT/'artifacts/kion_all_films'
OUT=Path(sys.argv[1])
S=DATA/'splits'
UI=ROOT/'frontend/demo.html'
full_ui=json.loads((DATA/'web_catalog.js').read_text().removeprefix('window.yingxuFullCatalog = ').strip().removesuffix(';'))
GENRES=tuple(DEMO_GENRES)
TAGID={g:i for i,g in enumerate(GENRES)}
def proxy_preferences(history,catalog):
    tags={x['item_id']:{GENRE_LABEL[g] for g in x['kion_genres_en'] if g in GENRE_LABEL and GENRE_LABEL[g] in TAGID} for x in catalog}
    rows={}
    for r in history.loc[history.watch_ge_80,['user_id','item_id']].itertuples(index=False):
        gs=tags[r.item_id]
        if not gs: continue
        t=rows.setdefault(r.user_id,defaultdict(float))
        for g in gs: t[g]+=1/len(gs)
    return {u:tuple(sorted(t,key=lambda g:(-t[g],TAGID[g]))[:2]) for u,t in rows.items()}
DATE='last_watch_dt'
def dump(name,x):
    (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def log(s): print(s,flush=True)
def histmap(h):
    return h.groupby('user_id').item_id.agg(set).to_dict()
def compute_probs(train,catalog,ids,idx,exclude):
    """Learn from earlier tags and later watched items on TRAIN only."""
    idx=pd.Index(ids)
    gcount=np.zeros((len(GENRES),len(ids)))
    gpos=gcount.copy()
    for start,end in (('2021-04-19','2021-05-17'),('2021-05-17','2021-06-14'),
                      ('2021-06-14','2021-07-05'),('2021-07-05','2021-07-23')):
        a=pd.Timestamp(start).date(); b=pd.Timestamp(end).date()
        hist=train.loc[(train[DATE]<a)&~train.item_id.isin(exclude)]
        t=train.loc[(train[DATE]>=a)&(train[DATE]<b)&train.item_id.isin(idx)]
        prefs=proxy_preferences(hist.loc[hist.user_id.isin(t.user_id)],catalog)
        t=t.loc[t.user_id.isin(prefs)].copy()
        # Eligible examples are unseen; same item exposures were already removed by the published KION release,
        # but explicitly enforce this condition on every fit.
        prior=train.loc[(train[DATE]<a)&train.user_id.isin(t.user_id),['user_id','item_id']].drop_duplicates()
        t=t.merge(prior.assign(_seen=True),on=['user_id','item_id'],how='left')
        t=t.loc[t._seen.isna()]
        t['tags']=t.user_id.map(prefs)
        t=t.explode('tags')
        cols=idx.get_indexer(t.item_id)
        rows=t.tags.map(TAGID).to_numpy(dtype=int)
        np.add.at(gcount,(rows,cols),1)
        np.add.at(gpos,(rows,cols),t.watch_ge_80.to_numpy(dtype=int))
        log(f'tag fit {len(ids)} {start}: {len(t)} exploded rows')
    total=gcount.sum(axis=0)
    pos=gpos.sum(axis=0)
    denominator=gcount.sum(axis=1)
    base=(total+4)/(total.sum()+4*len(ids))
    exposure=(gcount+250*base)/(denominator[:,None]+250)
    row_tot=gpos.sum(axis=1)
    observed=(pos+6)/(pos.sum()+6*len(ids))
    conditional=(gpos+350*observed)/(row_tot[:,None]+350)
    rates=(gpos+20*(pos+8)/(total+20))/(gcount+20)
    return gcount,gpos,np.log(conditional/observed),np.log(exposure/base),rates

CONFIGS=[(a,b,c) for a in (0.,.30,.65,1.) for b in (0.,.35,.8) for c in (0.,.2)]
def setup(movies,learn,k):
    ids=np.array([m['id'] for m in movies])
    mat=np.array([[g in m['tags'] for g in GENRES] for m in movies],dtype=bool)
    n=np.array([m['count'] for m in movies])
    full_pop=np.log1p(n)
    _,_,lift,exposure,rate=learn
    @lru_cache(maxsize=128)
    def lists(prefs,cfg):
        sel=[TAGID[g] for g in prefs]
        if not sel:
            matched=np.zeros(len(ids),dtype=bool)
            score=full_pop
        else:
            matched=mat[:,sel].any(1)
            alpha,beta,gamma=cfg
            score=(full_pop+alpha*lift[sel].mean(0)+beta*rate[sel].mean(0)
                   +gamma*(mat[:,sel].sum(1)-matched)+.10*alpha*exposure[sel].mean(0))
        base=np.lexsort((ids,-n,-score,-matched.astype('int8')))
        return base,[base[mat[base,tag]] for tag in sel]
    def ranks(prefs,cfg,seen):
        base,per=lists(prefs,cfg)
        selected=[]
        for j,tag in enumerate(prefs):
            if not seen and k==6 and cfg==(0.,0.,0.):
                pass
            if len(selected)==k: break
            if any(mat[i,TAGID[tag]] for i in selected): continue
            i=next((int(i) for i in per[j] if ids[i] not in seen),None)
            if i is not None: selected.append(i)
        for i in base:
            if len(selected)==k: break
            if i not in selected and ids[i] not in seen: selected.append(int(i))
        return ids[selected],mat[selected]
    return ranks

def prepare(hist,target,ids,catalog,display):
    seen=histmap(hist)
    target=target.loc[target.item_id.isin(ids)]
    eligible=set(target.user_id)
    if display:
        eligible-=set(hist.loc[hist.item_id.isin(ids),'user_id'])
        h=hist.loc[~hist.item_id.isin(ids)]
    else:
        h=hist
    p=proxy_preferences(h.loc[h.user_id.isin(eligible)],catalog)
    selected=target.loc[target.user_id.isin(p)&target.watch_ge_80]
    truth=selected.groupby('user_id').item_id.agg(set)
    rows=[]
    for u,relevant in truth.items():
        old=seen.get(u,set())
        novel=relevant-old
        if novel:
            prefs=tuple(g for g in GENRES if g in p[u])
            rows.append((int(u),prefs,old,novel))
    return rows

def evaluate(movies,learn,rows,configs,k):
    rr=setup(movies,learn,k)
    discounts=1/np.log2(np.arange(k)+2)
    result={}
    def values(cfg):
        store=[]
        cover=set()
        for _,prefs,seen,truth in sorted(rows,key=lambda r:r[1]):
            top,mat=rr(prefs,cfg,seen)
            cover.update(map(int,top))
            ishit=np.array([int(t in truth) for t in top])
            hit=int(ishit.sum())
            sel=[TAGID[g] for g in prefs]
            store.append((hit/len(truth),float(hit>0),float(np.dot(ishit,discounts[:len(top)])/discounts[:min(k,len(truth))].sum()),
                          mat[:,sel].any(1).mean(),mat[:,sel].any(0).mean(),hit,len(truth)))
        return np.asarray(store),len(cover)
    b,bc=values((0.,0.,0.))
    axis=('recall','hit','ndcg','tag_match','tag_coverage')
    for c in configs:
        v,cover=(b,bc) if not any(c) else values(c)
        m=dict(zip(axis,v[:,:5].mean(0).tolist()))
        m.update(catalog_coverage=cover/len(movies),positive_recall=v[:,5].sum()/v[:,6].sum())
        gain=dict(zip(axis,(v[:,:5]-b[:,:5]).mean(0).tolist()))
        result[c]=dict(metrics=m,gains=gain,values=v)
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    catalog=json.loads((DATA/'movies.json').read_text())
    demo=json.loads(re.search(r'<script type="application/json" id="dataset">(.*?)</script>',UI.read_text(),re.S)[1])['movies']
    train=pd.read_parquet(S/'train.parquet')
    vc=pd.read_parquet(S/'validation.parquet')
    vh=pd.read_parquet(S/'validation_history.parquet')
    assert train[DATE].max()<vc[DATE].min() and not set(train.user_id)&set(vc.user_id)
    counts=train.groupby('item_id').watch_ge_80.agg(['count','sum'])
    pop=counts['count'].to_dict()
    pops=counts['sum'].to_dict()
    big=full_ui['movies']
    assert {m['id'] for m in big}==set(pop)|({x['item_id'] for x in catalog}-set(pop))
    assert all(m['count']==pop.get(m['id'],0) for m in big)
    allmovies=(('full_ui_eight_tags',big,6,False),)
    summaries={}
    frozen={}
    params={}
    for name,movies,k,is_demo in allmovies:
        ids=[m['id'] for m in movies]
        learn=compute_probs(train,catalog,ids,ids,set(ids) if is_demo else set())
        params[name]=(movies,k,is_demo,ids,learn)
        rows=prepare(vh,vc,ids,catalog,is_demo)
        log(f'{name} validation {len(rows)} rows')
        # Use a fixed deterministic subset for config search on the large cohort only.
        if len(rows)>2500:
            rows=sorted(rows,key=lambda r:(r[0]*2654435761)%4294967296)[:2500]
        vals=evaluate(movies,learn,rows,CONFIGS,k)
        def key(cfg):
            g=vals[cfg]['gains']; m=vals[cfg]['metrics']
            ok=g['tag_coverage']>=-1e-9 and g['tag_match']>=-1e-9
            return (ok, int(g['recall']>0)+int(g['ndcg']>0)+int(g['hit']>0),
                    .55*g['ndcg']+.35*g['recall']+.10*g['hit'])
        c=max(CONFIGS,key=key)
        frozen[name]={'config':c,'k':k,'n_validation_users':len(rows),'validation':{str(k):{a:b for a,b in v.items() if a!='values'} for k,v in vals.items()}}
        np.savez_compressed(OUT/(name+'_tag_model.npz'),ids=np.asarray(ids),tag_counts=learn[0],tag_positives=learn[1],
                            lift=learn[2],exposure=learn[3],rate=learn[4],config=c)
        log(f'{name} selected {c}: {vals[c]["gains"]}')
    dump('ranking_frozen.json',frozen)
    test=pd.read_parquet(S/'test.parquet')
    th=pd.read_parquet(S/'test_history.parquet')
    universe=set(vh.user_id)|set(vc.user_id)
    source=pd.read_parquet(DATA/'watch_all.parquet',columns=['item_id','user_id',DATE,'watch_ge_80'])
    late=source.loc[(source[DATE]>=pd.Timestamp('2021-08-07').date()) & source.user_id.isin(universe)]
    assert vh[DATE].max() < vc[DATE].min() and th[DATE].max()<test[DATE].min()
    assert vc[DATE].max()<late[DATE].min()
    newh=pd.concat([vh,vc],ignore_index=True)
    del source
    for name,(movies,k,is_demo,ids,learn) in params.items():
        c=tuple(frozen[name]['config'])
        summary={}
        for cohort,history,target in (('original_test',th,test),('late_temporal_check',newh,late)):
            rows=prepare(history,target,ids,catalog,is_demo)
            for width in ([k] if is_demo else [6,10,20]):
                result=evaluate(movies,learn,rows,[(0.,0.,0.),c],width)
                delta=result[c]['values']-result[(0.,0.,0.)]['values']
                if len(delta)>1200:
                    ci=bootstrap(delta[:,:3],repetitions=1200)
                else:
                    ci=bootstrap(delta[:,:3])
                row=dict(users=len(rows),baseline=result[(0.,0.,0.)]['metrics'],
                         challenger=result[c]['metrics'],gains=result[c]['gains'],
                         paired_user_intervals=dict(zip(('recall','hit','ndcg'),ci)))
                if is_demo:
                    # Verify exact present rule and include the old pure-popularity comparator.
                    disc=1/np.log2(np.arange(width)+2)
                    popm=[]; original=[]
                    for _,pref,_,truth in rows:
                        for rule,container in [('popular',popm),('tag_coverage',original)]:
                            top=[m['id'] for m in rank(movies,pref,rule)[:width]]
                            h=np.array([i in truth for i in top])
                            container.append((h.sum()/len(truth), h.any(),
                                              np.dot(h,disc)/disc[:min(width,len(truth))].sum()))
                    assert np.allclose(np.asarray(original),result[(0.,0.,0.)]['values'][:,:3])
                    row['pure_popularity']=dict(zip(('recall','hit','ndcg'),np.mean(popm,axis=0).tolist()))
                summary[f'{cohort}@{width}']=row
                log(f'{name} {cohort}@{width} users={len(rows)} {result[c]["gains"]}')
        summaries[name]=summary
    dump('ranking_metrics.json',dict(protocol='Train-only tag-conditioned counts. Selection only on validation. Full catalog uses a scaled analogue of current tag-coverage + popularity; demo exactly matches current UI. Evaluation tags are proxies, not declared. Late check has unused outcome dates for validation-band users with observed prehistory. Observational retrieval, not online lift. Full catalog includes items with uncertain past availability.',
                                    cases=summaries,baseline_ui_sha256=hashlib.sha256(UI.read_bytes()).hexdigest()))
if __name__=='__main__': main()
