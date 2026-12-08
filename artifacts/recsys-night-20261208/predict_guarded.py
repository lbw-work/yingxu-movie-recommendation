"""Score candidate movie IDs with the evaluated, baseline-preserving guardrail."""
import argparse
from train_challenger import *
from models.logistic.features import WATCH_COLUMNS, watch_events

def score_candidates(model, baseline, trained_events, items, history, as_of):
    date=pd.Timestamp(pd.Timestamp(as_of).date())
    if date<=trained_events.last_watch_dt.max():
        raise ValueError('as_of must be later than the frozen training cutoff.')
    ids=list(dict.fromkeys(int(x) for x in items))
    if not ids: return []
    idx=model['item_index']
    if (idx.get_indexer(ids)<0).any():
        raise ValueError('Candidate ID is not in the pinned KION catalog.')
    target=pd.DataFrame(dict(user_id=0,item_id=ids,last_watch_dt=date,completed=0,watch_ratio=0.))
    h=watch_events(pd.DataFrame.from_records(history,columns=WATCH_COLUMNS).assign(user_id=0), baseline['catalog'])
    h=h.loc[h.last_watch_dt.lt(date)]
    bf=make_features(target,baseline['catalog'],baseline['item_stats'],user_statistics(h))
    bp=predict_probabilities(baseline,bf)
    use=target.item_id.isin(set(trained_events.item_id)).to_numpy() & (not h.empty)
    p=bp.copy()
    f=model['metadata']
    if use.any():
        z=compact(target.loc[use],idx)
        x=featurize(z,compact(h,idx),compact(trained_events,idx),int(z.d.min()),model['metadata_features'])
        p[use]=apply_cal(model['calibrator'],(1-f['mix_baseline'])*probs(model['estimator'],x)+f['mix_baseline']*bp[use])
    return sorted([dict(item_id=i,completion_probability=float(q),decision_threshold=float(f['threshold'] if a else .5),
                        source='challenger' if a else 'baseline')
                   for i,q,a in zip(ids,p,use)],key=lambda r:(-r['completion_probability'],r['item_id']))

def cli():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    ap.add_argument('--items',type=int,nargs='+',required=True)
    ap.add_argument('--history',type=Path)
    ap.add_argument('--as-of',default='2021-08-07')
    a=ap.parse_args()
    m=joblib.load(a.output/'classifier.joblib')
    assert SHA(BASE)==m['metadata']['baseline_sha256'] and SHA(DATA/'movies.json')==m['metadata']['catalog_sha256']
    b=load_model(BASE,catalog_path=DATA/'movies.json')
    train=read_events(SPLIT/'train.parquet',b['catalog'])
    h=json.loads(a.history.read_text()) if a.history else ()
    print(json.dumps(score_candidates(m,b,train,a.items,h,a.as_of),ensure_ascii=False,indent=2))
if __name__=='__main__': cli()
