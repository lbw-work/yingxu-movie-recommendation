"""Conservative handoff: keep calibrated baseline for cold users and unseen items."""
from train_challenger import *
from models.logistic.features import watch_events
from prepare_watch_data import user_group

def scores(y,p,t):
    z=t if np.isscalar(t) else np.asarray(t)
    label=p>=z
    a=metrics(y,p,.5)
    a.update(accuracy=accuracy_score(y,label),precision=precision_score(y,label,zero_division=0),
        recall=recall_score(y,label,zero_division=0),f1=f1_score(y,label,zero_division=0),
        threshold=float(t) if np.isscalar(t) else 'per route')
    return a

def evaluate(y,b,p,warm,known,display,threshold):
    use=warm&known
    routed=np.where(use,p,b)
    t=np.where(use,threshold,.5)
    ans={}
    for n,m in [('overall',np.ones(len(y),bool)),('history_and_known',use),
                ('with_history',warm),('without_history',~warm),
                ('known_item',known),('new_item',~known),('display',display)]:
        if len(set(y[m]))<2: continue
        base=scores(y[m],b[m],.5)
        cand=scores(y[m],routed[m],t[m])
        same=scores(y[m],routed[m],.5)
        ans[n]=dict(baseline=base,challenger=cand,fixed_threshold=same,gains=gain(cand,base))
    assert np.array_equal(routed[~use],b[~use]) and np.all(t[~use]==.5)
    return dict(uses_challenger=int(use.sum()),uses_baseline=int((~use).sum()),slices=ans)

def main3():
    route={'rule':'Challenger only if frozen training data contain the film and profile contains any strictly prior watched event. Otherwise use byte-identical original baseline score and its original decision threshold.',
           'selection_disclosure':'Risk rule added after diagnosis of original cold and new-item slices. No threshold or model refit. Later train-band outcomes below were not used in train or earlier evaluations, but many user identities were seen in training.',
           'fresh_sample':'August 7–22 outcomes, original train-band users with (user_id * 2654435761 mod 2^32) mod 5 = 0.'}
    dump(OUT/'guardrail_frozen.json',route)
    pack=joblib.load(OUT/'classifier.joblib')
    f=pack['metadata']; assert SHA(BASE)==f['baseline_sha256']
    b=load_model(BASE,catalog_path=DATA/'movies.json')
    train=read_events(SPLIT/'train.parquet',b['catalog'])
    seen=set(train.item_id)
    display=set(pd.read_json(ROOT/'data/movies.json').item_id)
    out={}
    for name in ('original_test','late_temporal_check'):
        d=pd.read_parquet(OUT/(name+'_predictions.parquet'))
        out[name]=evaluate(d.observed_y.to_numpy(),d.baseline.to_numpy(),d.challenger.to_numpy(),
                          d.has_history.to_numpy(dtype=bool),d.item_id.isin(seen).to_numpy(),
                          d.item_id.isin(display).to_numpy(),f['threshold'])
    src=pd.read_parquet(DATA/'watch_all.parquet',columns=['user_id','item_id','last_watch_dt','watched_pct'])
    all_late=src.loc[src.last_watch_dt>=pd.Timestamp('2021-08-07').date()]
    candidates=pd.unique(all_late.user_id)
    candidates=candidates[(candidates.astype('int64')*2654435761%4294967296)%5==0]
    ids={int(u) for u in candidates if user_group(u)=='train'}
    assert not ids&set(pd.read_parquet(SPLIT/'test.parquet',columns=['user_id']).user_id)
    assert not ids&set(pd.read_parquet(SPLIT/'validation.parquet',columns=['user_id']).user_id)
    start=pd.Timestamp('2021-08-07').date()
    rows=src.loc[src.user_id.isin(ids)]
    h=watch_events(rows.loc[rows.last_watch_dt<start],b['catalog']).reset_index(drop=True)
    t=watch_events(rows.loc[rows.last_watch_dt>=start],b['catalog']).reset_index(drop=True)
    assert h.last_watch_dt.max()<t.last_watch_dt.min()
    base_features=make_features(t,b['catalog'],b['item_stats'],user_statistics(h))
    bp=predict_probabilities(b,base_features)
    idx=pack['item_index']; z=compact(t,idx)
    x=featurize(z,compact(h,idx),compact(train,idx),int(z.d.min()),pack['metadata_features'])
    pp=apply_cal(pack['calibrator'],(1-f['mix_baseline'])*probs(pack['estimator'],x)+f['mix_baseline']*bp)
    out['fresh_late_train_band']=evaluate(z.y.to_numpy(),bp,pp,base_features.has_history.to_numpy(dtype=bool),
                                       t.item_id.isin(seen).to_numpy(),t.item_id.isin(display).to_numpy(),f['threshold'])
    dump(OUT/'guardrail_metrics.json',dict(rule=route,cohorts=out))
    for key,r in out.items(): log(f"{key} {r['uses_challenger']}/{r['uses_challenger']+r['uses_baseline']} {r['slices']['overall']['gains']}")
if __name__=='__main__': main3()
