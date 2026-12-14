"""Predict nested destination-season outcomes with earlier-season training only."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import json

ROOT = Path(__file__).resolve().parent
BOX = ['prior_mpg','boxO','boxD','usage','efg','three_rate','ft_rate','shots40']
FULL = BOX + ['O','D','volume','team_strength']
TARGETS = ['rotation','impact','all_conference_level']


def forecast(train, test, save=False):
    estimates = test.copy()
    probability = np.ones(len(test))
    for i, target in enumerate(TARGETS):
        eligible = train.dropna(subset=[target])
        if i:
            eligible = eligible[eligible[TARGETS[i-1]] == 1]
        # A missing post-transfer RAPM excluded players from the old archive.
        # Use the independently recovered pre-transfer box table for the first gate.
        features = FULL if i else BOX
        model = XGBClassifier(n_estimators=65, max_depth=2, learning_rate=.04,
                              reg_lambda=8, min_child_weight=4, random_state=42,
                              n_jobs=1, tree_method='hist')
        if i==0:
            features = ['prior_mpg','boxO','boxD','usage','shots40']
            model = make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=1000))
        model.fit(eligible[features], eligible[target].astype(int))
        probability *= model.predict_proba(test[features])[:,1]
        estimates[target+'_p'] = probability.copy()
        if save and i==0:
            scale, fit = model.steps[0][1], model.steps[1][1]
            (ROOT/'rotation.json').write_text(json.dumps(dict(features=features,mean=scale.mean_.tolist(),
                scale=scale.scale_.tolist(),coef=fit.coef_[0].tolist(),intercept=fit.intercept_[0])))
        elif save:
            model.save_model(ROOT/(target+'.json'))
    probs = estimates[[t+'_p' for t in TARGETS]].to_numpy()
    assert np.isfinite(probs).all() and (np.diff(probs,axis=1)<=0).all()
    return estimates


labels = pd.read_csv(ROOT/'transfer_labels.csv')
prior = pd.read_csv(ROOT/'prior.csv')
data = labels.merge(prior,on=['season','id','from_school'],validate='one_to_one',how='left')
minutes = pd.read_csv(ROOT/'minutes.csv')
minutes['prior_mpg'] = minutes.prior_minutes/minutes.team_games
data = data.merge(minutes,on=['season','id'],validate='one_to_one',how='left')
assert data.prior_mpg.notna().all()
assert data[['boxO' ,'boxD','usage']].notna().all().all()
assert (data.loc[data.minutes.eq(0),TARGETS]==0).all().all()
folds = []
for season in sorted(data.season.unique())[1:]:
    train = data[data.season<season]
    test = data[data.season==season]
    result = forecast(train,test)
    for target in TARGETS:
        result[target+'_base'] = train[target].mean()
    folds.append(result)
held = pd.concat(folds)
held['exposure'] = np.select([held.volume.isna(),np.expm1(held.volume.fillna(0)).round()<1500],
                             ['unclassified','under_1500'],default='1500_plus')
columns = ['season','id','player','school','acc','exposure']+TARGETS+[t+'_p' for t in TARGETS]
held[columns].to_csv(ROOT/'backtest.csv',index=False,float_format='%.8g')
metrics = []
for group, sample in [('P4',held),('ACC',held[held.acc]),*held.groupby('season'),*held.groupby('exposure')]:
    for target in TARGETS:
        q = sample.dropna(subset=[target])
        y, p = q[target],q[target+'_p']
        auc = roc_auc_score(y,p) if y.nunique()==2 else np.nan
        metrics.append([group,target,len(q),y.sum(),p.mean(),y.mean(),auc,brier_score_loss(y,p),
                        brier_score_loss(y,q[target+'_base'])])
stats = pd.DataFrame(metrics,columns=['sample','target','n','hits','forecast','observed','auc','brier','base_brier'])
print(stats.round(3).to_string(index=False))
stats.to_csv(ROOT/'validation.csv',index=False,float_format='%.8g')
scout = pd.concat(pd.read_csv(f) for f in sorted((ROOT.parent/'reproduce/inputs').glob('scouting-*.csv')))
scout = scout.merge(minutes.query('season==2027'),on='id',how='left',validate='one_to_one')
assert scout.id.is_unique and scout[FULL].notna().all().all()
forecast(data,scout,save=True)[['board','id']+[t+'_p' for t in TARGETS]].to_csv(
    ROOT/'forecasts.csv',index=False,float_format='%.9g')
