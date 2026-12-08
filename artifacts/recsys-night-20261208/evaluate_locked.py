"""Reload the already locked challenger and evaluate without fitting or selection."""
from train_challenger import *
from models.logistic.features import watch_events
from scipy.special import xlogy

def bss(u,y,b,p,t,n=1500):
    k,pdids=pd.factorize(u)
    N=len(pdids)
    def stats(s,t):
        z=s>=t; ll=-(xlogy(y,s)+xlogy(1-y,1-s))
        m=np.column_stack([np.ones(len(y)),y,z,np.logical_and(y,z),z==y,ll,(s-y)**2])
        return np.column_stack([np.bincount(k,weights=x,minlength=N) for x in m.T])
    a=stats(b,.5); c=stats(p,t)
    def calc(h):
        rows,pos,pre,tp,correct,ll,br=h.T
        return np.column_stack([correct/rows,tp/pos,tp/np.maximum(pre,1),2*tp/np.maximum(pos+pre,1),-ll/rows,-br/rows])
    rng=np.random.default_rng(20261208)
    vals=np.empty((n,6))
    for i in range(n):
        weight=np.bincount(rng.integers(0,N,N),minlength=N)
        vals[i]=calc((weight@c).reshape(1,-1))[0]-calc((weight@a).reshape(1,-1))[0]
    return dict(zip(('accuracy','recall','precision','f1','log_loss','brier'),np.quantile(vals,[.025,.975],axis=0).T.tolist()))

def main2():
    from time import perf_counter
    model=joblib.load(OUT/'classifier.joblib')
    freeze=model['metadata']
    assert SHA(BASE)==freeze['baseline_sha256'] and SHA(DATA/'movies.json')==freeze['catalog_sha256']
    est,cal,idx,meta=(model[k] for k in ('estimator','calibrator','item_index','metadata_features'))
    mix=freeze['mix_baseline']; t=freeze['threshold']
    base=load_model(BASE,catalog_path=DATA/'movies.json')
    train=read_events(SPLIT/'train.parquet',base['catalog'])
    tc=compact(train,idx)
    history_ids=set(train.item_id)
    display_ids=set(pd.read_json(ROOT/'data/movies.json').item_id)
    hold=read_events(SPLIT/'test.parquet',base['catalog'])
    heldhist=read_events(SPLIT/'test_history.parquet',base['catalog'])
    val=read_events(SPLIT/'validation.parquet',base['catalog'])
    valhist=read_events(SPLIT/'validation_history.parquet',base['catalog'])
    vu=set(val.user_id)|set(valhist.user_id)
    src=pd.read_parquet(DATA/'watch_all.parquet',columns=['user_id','item_id','last_watch_dt','watched_pct'])
    late=src.loc[(src.last_watch_dt>=pd.Timestamp('2021-08-07').date())&src.user_id.isin(vu)]
    late=watch_events(late,base['catalog']).reset_index(drop=True); del src
    rows={}
    for key,target,h in [('validation_selection',val,valhist),('original_test',hold,heldhist),
                         ('late_temporal_check',late,pd.concat([valhist,val],ignore_index=True))]:
        assert h.last_watch_dt.max()<target.last_watch_dt.min() and not set(target.user_id)&set(train.user_id)
        base_features=make_features(target,base['catalog'],base['item_stats'],user_statistics(h))
        b=predict_probabilities(base,base_features)
        tt=compact(target,idx)
        x=featurize(tt,compact(h,idx),tc,int(tt.d.min()),meta)
        tick=perf_counter(); p=apply_cal(cal,(1-mix)*probs(est,x)+mix*b)
        log(f'{key}: {len(x)} predictions, {perf_counter()-tick:.2f}s')
        assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
        subset=user_band(target.user_id)!=0 if key=='validation_selection' else np.ones(len(tt),dtype=bool)
        y=tt.y.to_numpy()[subset]; u=tt.u.to_numpy()[subset]
        b=b[subset]; p=p[subset]
        warm=base_features.has_history.to_numpy(dtype=bool)[subset]
        i=target.item_id.isin(history_ids).to_numpy()[subset]
        d=target.item_id.isin(display_ids).to_numpy()[subset]
        bv=by_slice(y,b,.5,warm,i,d)
        raw=by_slice(y,p,.5,warm,i,d)
        cv=by_slice(y,p,t,warm,i,d)
        rows[key]=dict(baseline=bv,challenger=cv,fixed_threshold=raw,
                       improvements={s:gain(cv[s],bv[s]) for s in bv},
                       n_users=len(set(u)),n_rows=len(y),
                       paired_users_ci=bss(u,y,b,p,t) if key!='validation_selection' else None)
        if key!='validation_selection':
            pd.DataFrame(dict(user_id=u,item_id=target.item_id.to_numpy()[subset],observed_y=y,
                            baseline=b,challenger=p,has_history=warm)).to_parquet(OUT/(key+'_predictions.parquet'),index=False)
        log(f"{key}: {rows[key]['improvements']['overall']}")
    if abs(rows['original_test']['baseline']['overall']['auc']-0.6784)>0.0001:
        raise ValueError('Baseline replay inconsistent with historic benchmark')
    dump(OUT/'classification_metrics.json',{'locked_model':freeze,'tests':rows,
        'training_feature_rows':1799639,'slices':'same classification histories, new item based on train presence',
        'signs':'positive gains mean improvement; Brier/log loss are subtracted in reverse'})
    assert SHA(BASE)==freeze['baseline_sha256']
if __name__=='__main__': main2()
