"""Fit the limited ridge and replacement main-board XGBoost models from versioned inputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,brier_score_loss
from xgboost import XGBRegressor

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'reproduce/inputs'
OUT=ROOT/'reproduce/generated'
OUT.mkdir(exist_ok=True)
features=['O','D','volume','team_strength','boxO','boxD','usage','efg','three_rate','ft_rate','shots40']
def read(name):
    return pd.concat([pd.read_csv(p,float_precision='round_trip') for p in sorted(DATA.glob(name+'-*.csv'))],ignore_index=True)
def score(mu,errors,cutoff):
    return (mu[:,None]+np.asarray(errors)>np.asarray(cutoff).reshape(-1,1)).mean(axis=1)
def ridge_fit(d):
    return make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(d[features],d[['O_next','D_next']])
def boost_fit(d):
    model=XGBRegressor(n_estimators=100,max_depth=2,learning_rate=.04,reg_lambda=10,
                       objective='reg:squarederror',tree_method='hist',random_state=42,n_jobs=1)
    return model.fit(d[features],d.actual)
scout=read('scouting')
ref=read('reference').sum(axis=1).quantile([.5,.9]).values
d=read('limited_history')
assert d[features].notna().all().all() and scout[features].notna().all().all()
errors=[]
for y in sorted(d.loc[d.transfer,'year'].unique())[1:]:
    t=d[(d.year==y)&d.transfer]
    mu=ridge_fit(d[d.year<y]).predict(t[features]).sum(1)
    errors.extend(t.O_next+t.D_next-mu)
assert len(errors)==915
model=ridge_fit(d); t=scout[scout.board=='limited']
p=model.predict(t[features]);mu=p.sum(1)
pd.DataFrame(dict(box_id=t.id,projO=p[:,0],projD=p[:,1],p0=100*score(mu,errors,ref[0]),p1=100*score(mu,errors,ref[1]))).round(6).to_csv(ROOT/'coverage/ridge_replay.csv',index=False)
scale,ridge=model.steps[0][1],model.steps[1][1]
(OUT/'ridge.json').write_text(json.dumps(dict(features=features,mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),coef=ridge.coef_.tolist(),intercept=ridge.intercept_.tolist(),errors=list(errors),thresholds=ref.tolist())))
h=read('transfer_history').dropna(subset=features+['actual'])
audit=pd.read_csv(ROOT/'coverage/historical/cases.csv').query('verified')
errors=[];folds=[]
for y in sorted(h.year_post.unique())[1:]:
    t=h[h.year_post==y].copy()
    t['mu']=boost_fit(h[h.year_post<y]).predict(t[features]).astype(float)
    if errors:
        t['median_p']=score(t.mu.to_numpy(),errors,t.median_threshold)
        t['impact_p']=score(t.mu.to_numpy(),errors,t.star_threshold)
        folds.append(t)
    acc=t[t.isacc]
    errors.extend(acc.actual-acc.mu)
v=pd.concat(folds).query('id != 0').merge(audit[['box_id','year_post','above','star']],left_on=['id','year_post'],right_on=['box_id','year_post'],validate='one_to_one')
v[['id','year_post','mu','actual','median_p','impact_p','above','star']].to_csv(OUT/'boost_backtest.csv',index=False)
print('Replacement XGBoost: n, Spearman, above and impact AUC, above and impact Brier',len(v),v.mu.corr(v.actual,method='spearman'),roc_auc_score(v.above,v.median_p),roc_auc_score(v.star,v.impact_p),brier_score_loss(v.above,v.median_p),brier_score_loss(v.star,v.impact_p))
model=boost_fit(h);model.save_model(OUT/'boost.json')
(OUT/'boost_probability.json').write_text(json.dumps(dict(errors=list(errors),thresholds=ref.tolist(),features=features)))
t=scout[scout.board=='main'];mu=model.predict(t[features]).astype(float)
pd.DataFrame(dict(box_id=t.id,mu=mu,median_p=score(mu,errors,ref[0]),impact_p=score(mu,errors,ref[1]))).to_csv(OUT/'boost_scouting.csv',index=False)
