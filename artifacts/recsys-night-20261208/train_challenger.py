"""Frozen-baseline challenger for KION completion, with out-of-time features."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from models.logistic.predict import load_model, predict_probabilities
from models.logistic.features import make_features, user_statistics
from models.logistic.train import read_events

ROOT = Path.cwd()
DATA = ROOT/'artifacts/kion_all_films'
SPLIT = DATA/'splits'
BASE = ROOT/'artifacts/logistic-all-films-calibrated/model.joblib'
OUT = Path(sys.argv[1])
SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def log(message):
    print(message, flush=True)
def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def user_band(s):
    return ((s.to_numpy(dtype=np.int64)*2654435761)%4294967296)%3

def item_metadata(raw):
    genres=sorted({g for x in raw for g in x['kion_genres_en']})
    indicator=np.asarray([[g in x['kion_genres_en'] for g in genres] for x in raw],dtype='float32')
    tf=TfidfVectorizer(min_df=3,max_features=12000,ngram_range=(1,2),strip_accents='unicode',
                        dtype=np.float32,sublinear_tf=True)
    docs=tf.fit_transform([x.get('synopsis_kion_en') or '' for x in raw])
    reduce=TruncatedSVD(n_components=24,random_state=17,n_iter=5)
    vec=reduce.fit_transform(docs).astype('float32')
    vec/=np.maximum(1e-6,np.linalg.norm(vec,axis=1,keepdims=True))
    yr=np.asarray([x.get('release_year') or np.nan for x in raw], dtype='float32')
    return indicator,vec,yr,genres,tf,reduce

def featurize(target, user_hist, item_hist, cutoff, meta, *, neutral=False):
    tags,vec,yr=meta[:3]
    it=target.i.to_numpy()
    ybase=.4
    arr=[]
    static=[yr[it], tags[it].sum(1)]
    static.extend(tags[it].T)
    arr.extend(static)
    def tally(sr,w,n):
        return np.bincount(sr,weights=w,minlength=n).astype('float32')
    assert not len(user_hist) or user_hist.d.max()<cutoff
    assert not len(item_hist) or item_hist.d.max()<cutoff
    assert target.d.min()>=cutoff
    hid=item_hist.i.to_numpy()
    age=(cutoff-item_hist.d.to_numpy()).astype('float32')
    for decay in (None,28,7):
        w=np.ones(len(hid),dtype='float32') if decay is None else np.exp2(-age/decay)
        n=tally(hid,w,len(tags))
        a=tally(hid,w*item_hist.y.to_numpy(),len(tags))
        arr.extend([np.log1p(n[it]),(a[it]+8*ybase)/(n[it]+8),(a[it]+50*ybase)/(n[it]+50)])
    if neutral:
        user_hist=user_hist.iloc[:0]
    u,j=pd.factorize(target.u,sort=False)
    hu=j.get_indexer(user_hist.u)
    same=hu>=0
    h=user_hist.loc[same]
    hu=hu[same]
    hi=h.i.to_numpy()
    hy=h.y.to_numpy()
    hr=h.r.to_numpy()
    ha=(cutoff-h.d.to_numpy()).astype('float32')
    for decay in (None,21):
        w=np.ones(len(hi),dtype='float32') if decay is None else np.exp2(-ha/decay)
        count=tally(hu,w,len(j))
        complete=tally(hu,w*hy,len(j))
        ratios=tally(hu,w*hr,len(j))
        arr.extend([np.log1p(count[u]), (complete[u]+2)/(count[u]+5),
                    (ratios[u]+2)/(count[u]+5)])
        gcount=np.zeros((len(j),tags.shape[1]),dtype='float32')
        gpos=np.zeros_like(gcount)
        gposratio=np.zeros_like(gcount)
        for k in range(tags.shape[1]):
            wt=tags[hi,k]*w
            gcount[:,k]=tally(hu,wt,len(j))
            gpos[:,k]=tally(hu,wt*hy,len(j))
            gposratio[:,k]=tally(hu,wt*hr,len(j))
        def relation(tab):
            out=np.empty((3,len(it)),dtype='float32')
            for lo in range(0,len(it),32768):
                sl=slice(lo,lo+32768)
                active=tags[it[sl]]>0
                v=tab[u[sl]]
                out[0,sl]=np.sum(v*active,axis=1)/np.maximum(active.sum(1),1)
                out[1,sl]=np.max(v*active,axis=1)
                out[2,sl]=np.min(np.where(active,v,np.inf),axis=1)
            out[2,~np.isfinite(out[2])]=0
            return out
        arr.extend(relation(np.log1p(gcount)))
        arr.extend(relation((gpos+1.6)/(gcount+4)))
        arr.extend(relation((gposratio+1.6)/(gcount+4)))
        del gcount,gpos,gposratio
        for positive in (True,False):
            wt=w*(hy if positive else 1-hy)
            p=np.column_stack([tally(hu,wt*vec[hi,k],len(j)) for k in range(vec.shape[1])])
            p/=np.maximum(1e-6,np.linalg.norm(p,axis=1,keepdims=True))
            sim=np.empty(len(it),dtype='float32')
            for lo in range(0,len(it),32768):
                sl=slice(lo,lo+32768)
                sim[sl]=np.einsum('ij,ij->i',p[u[sl]],vec[it[sl]])
            arr.append(sim)
    return np.column_stack(arr).astype('float32',copy=False)

def compact(frame,idx):
    return pd.DataFrame({'u':frame.user_id.to_numpy(dtype='int32'),
                         'i':idx.get_indexer(frame.item_id).astype('int32'),
                         'd':frame.last_watch_dt.to_numpy(dtype='datetime64[D]').astype('int32'),
                         'y':frame.completed.to_numpy(dtype='int8'),
                         'r':frame.watch_ratio.to_numpy(dtype='float32')})
def probs(est,x):
    return est.predict_proba(x)[:,1]
def logits(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)
def calibrate(p,y): return LogisticRegression(C=10).fit(logits(p),y)
def apply_cal(est,p): return probs(est,logits(p))
def metrics(y,p,t=.5):
    pred=p>=t
    return dict(rows=len(y),positives=int(y.sum()),auc=roc_auc_score(y,p),pr_auc=average_precision_score(y,p),
                log_loss=log_loss(y,p,labels=[0,1]),brier=brier_score_loss(y,p),
                accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),
                threshold=t)
def gain(m,b):
    return {k:float((m[k]-b[k])*(-1 if k in ('log_loss','brier') else 1))
            for k in ('auc','pr_auc','log_loss','brier','accuracy','precision','recall','f1')}
def gain_pick(g):
    leading=('auc','pr_auc','log_loss','accuracy','recall','f1','brier','precision')
    return (sum(g[k]>0 for k in leading),sum(g[k] for k in leading)/len(leading))
def by_slice(y,p,t,warm,items,display):
    return {name:metrics(y[m],p[m],t) for name,m in
            [('overall',np.ones(len(y),dtype=bool)),('with_history',warm),
             ('without_history',~warm),('new_item',~items),('known_item',items),
             ('display',display),('display_without_history',display&~warm)]
            if np.unique(y[m]).size>1}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw=json.loads((DATA/'movies.json').read_text())
    idx=pd.Index([x['item_id'] for x in raw])
    bundle=load_model(BASE,catalog_path=DATA/'movies.json')
    meta=item_metadata(raw)
    train=read_events(SPLIT/'train.parquet',bundle['catalog'])
    train_c=compact(train,idx)
    start=int(train_c.d.min())
    xs,ys=[],[]
    for lo in range(start+21,int(train_c.d.max())+1,14):
        target=train_c.loc[train_c.d.between(lo,lo+13)]
        past=train_c.loc[train_c.d.lt(lo)]
        xs.append(featurize(target,past,past,lo,meta))
        ys.append(target.y.to_numpy())
        log(f'feature block {lo}: {len(target)}')
    x=np.concatenate(xs); y=np.concatenate(ys); del xs,ys
    log(f'train features: {x.shape}')
    known=set(train.item_id)
    display=set(pd.read_json(ROOT/'data/movies.json').item_id)
    def eval_data(s):
        t=read_events(SPLIT/f'{s}.parquet',bundle['catalog'])
        h=read_events(SPLIT/f'{s}_history.parquet',bundle['catalog'])
        bs=make_features(t,bundle['catalog'],bundle['item_stats'],user_statistics(h))
        tc,hc=compact(t,idx),compact(h,idx)
        xx=featurize(tc,hc,train_c,int(tc.d.min()),meta)
        return xx,tc.y.to_numpy(),predict_probabilities(bundle,bs),bs.has_history.to_numpy(dtype=bool),t.item_id.isin(known).to_numpy(),t.item_id.isin(display).to_numpy(),user_band(t.user_id)
    xv,yv,bv,wv,iv,dv,bands=eval_data('validation')
    fit=bands==0; choose=~fit
    baseline_val=metrics(yv[choose],bv[choose])
    logs={}
    top=None
    for name,opts in [('hgb_shallow',dict(max_leaf_nodes=15,l2_regularization=8,learning_rate=.12,max_iter=120)),
                      ('hgb_deep',dict(max_leaf_nodes=47,l2_regularization=10,learning_rate=.11,max_iter=135))]:
        est=HistGradientBoostingClassifier(**opts,max_bins=96,min_samples_leaf=120,
                                            early_stopping=False,random_state=17).fit(x,y)
        pv=probs(est,xv)
        trials=[]
        for mix in (0.,.2,.4,.6):
            combined=(1-mix)*pv+mix*bv
            cal=calibrate(combined[fit],yv[fit])
            cps=apply_cal(cal,combined)
            for t in (.5,.48,.46,.44,.42,.40):
                s=metrics(yv[choose],cps[choose],t)
                g=gain(s,baseline_val)
                key=gain_pick(g)
                trials.append(dict(mix_baseline=mix,threshold=t,metrics=s,gains=g))
                if top is None or key>top[0]:
                    top=(key,name,est,cal,mix,t)
        logs[name]=trials
        log(f'{name}: best currently {top[1]}, {top[0]}, mix {top[4]} threshold {top[5]}')
    del x,y
    _,name,est,cal,mix,t=top
    freeze=dict(model=name,mix_baseline=mix,threshold=t,baseline_sha256=SHA(BASE),
                catalog_sha256=SHA(DATA/'movies.json'),
                protocol='Train prior 14-day snapshots. Validation users band 0 for sigmoid calibration; bands 1/2 choose model, mixture and decision threshold. Original dated test is continuity only; late unused validation-user outcomes are a new temporal check, not newly held-out users. Neither is used for selection.')
    dump(OUT/'classifier_frozen.json',freeze)
    joblib.dump(dict(estimator=est,calibrator=cal,metadata=freeze,item_index=idx,metadata_features=meta),
                OUT/'classifier.joblib',compress=3)
    def verify(xx,yy,bb,ww,ii,dd):
        pp=apply_cal(cal,(1-mix)*probs(est,xx)+mix*bb)
        base=by_slice(yy,bb,.5,ww,ii,dd)
        close=by_slice(yy,pp,.5,ww,ii,dd)
        result=by_slice(yy,pp,t,ww,ii,dd)
        return dict(baseline=base,fixed_threshold=close,challenger=result,
                    improvements={k:gain(result[k],base[k]) for k in base})
    outputs={'locked_model':freeze,'training_rows':len(train_c),'n_validation_trials':sum(map(len,logs.values())),
             'validation_baseline':baseline_val,'validation_trials':logs}
    xt,yt,bt,wt,it,dt,_=eval_data('test')
    outputs['original_test']=verify(xt,yt,bt,wt,it,dt)
    log(f"original test: {outputs['original_test']['improvements']['overall']}")
    # Match the old test scoring date. Late outcomes for validation-band users
    # were outside every previous scored split and outside challenger selection.
    template=read_events(SPLIT/'validation_history.parquet',bundle['catalog'])
    vtarget=read_events(SPLIT/'validation.parquet',bundle['catalog'])
    vu=set(template.user_id)|set(vtarget.user_id)
    allframes=pd.read_parquet(DATA/'watch_all.parquet',columns=['user_id','item_id','last_watch_dt','watched_pct'])
    late=allframes.loc[(allframes.last_watch_dt>=pd.Timestamp('2021-08-07').date())&allframes.user_id.isin(vu)]
    from models.logistic.features import watch_events
    late=watch_events(late,bundle['catalog']).reset_index(drop=True)
    hp=pd.concat([template,vtarget],ignore_index=True)
    bs=make_features(late,bundle['catalog'],bundle['item_stats'],user_statistics(hp))
    tc=compact(late,idx)
    xx=featurize(tc,compact(hp,idx),train_c,int(tc.d.min()),meta)
    outputs['late_temporal_check']=verify(xx,tc.y.to_numpy(),predict_probabilities(bundle,bs),
                bs.has_history.to_numpy(dtype=bool),late.item_id.isin(known).to_numpy(),
                late.item_id.isin(display).to_numpy())
    log(f"late temporal: {outputs['late_temporal_check']['improvements']['overall']}")
    dump(OUT/'classification_metrics.json',outputs)
    assert SHA(BASE)==freeze['baseline_sha256']
if __name__=='__main__': main()
