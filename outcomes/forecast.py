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
TARGETS = ['rotation','impact']


def forecast(train, test, config, save=False):
    estimates = test.copy()
    probability = np.ones(len(test))
    for i, target in enumerate(TARGETS):
        eligible = train.dropna(subset=[target])
        if i:
            eligible = eligible[eligible[TARGETS[i-1]] == 1]
        # A missing post-transfer RAPM excluded players from the old archive.
        # Use the independently recovered pre-transfer box table for the first gate.
        features = config[min(i,len(config)-1)]
        model = XGBClassifier(n_estimators=65, max_depth=2, learning_rate=.04,
                              reg_lambda=8, min_child_weight=4, random_state=42,
                              n_jobs=1, tree_method='hist')
        if i==0:
            eligible = eligible.dropna(subset=features)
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
# Fit one expanding-window Division I skills regression per forecast vintage.
# Each matrix contains sums of products for [1, standardized-later X, next RAPM].
def attach(frame):
    source = pd.read_csv(ROOT/'sources.csv.gz')
    moments = json.loads((ROOT/'skill_moments.json').read_text())
    names = moments['features']
    weights = []
    for year in sorted(source.year.unique()):
        matrix = sum(np.array(m) for y,m in moments['years'].items() if int(y)<=year)
        n = matrix[0,0]
        mean = matrix[0,1:]/n
        cov = matrix[1:,1:] - n*np.outer(mean,mean)
        scale = np.sqrt(cov.diagonal()[:-1]/n)
        beta = np.linalg.solve(cov[:-1,:-1]+100*np.diag(scale**2),cov[:-1,-1])
        intercept = mean[-1]-beta@mean[:-1]
        mask = source.year.eq(year)
        source.loc[mask,'d1'] = source.loc[mask,names]@beta+intercept
        weights.append([year,int(n),intercept,*beta])
    pd.DataFrame(weights,columns=['through','pairs','intercept',*names]).to_csv(
        ROOT/'skill_fit.csv',index=False,float_format='%.10g')
    source['season'] = source.year+1
    source['external_volume'] = np.log1p(source.off_poss+source.def_poss)
    source = pd.get_dummies(source,columns=['class_year'],dtype=int)
    return frame.merge(source,on=['season','id'],how='left',validate='one_to_one')

data = attach(data)
rotation = ['prior_mpg','boxO','boxD','usage','shots40']
external = BOX + ['orapm','drapm','external_volume','context']
configs = {
    'legacy_inputs': (rotation,FULL),
    'external': (rotation,external),
    'no_RAPM': (rotation,BOX+['context']),
}
for name,extra in {
    'height':['height'],
    'class':['class_year_Fr','class_year_So','class_year_Jr'],
    'role':['availability','trend','history_minutes'],
    'skills':['d1'],
    'height_skills':['height','d1'],
    'richer':['height','d1','availability','trend','history_minutes'],
    'box_details':['height','orb','drb','ast','tov','blk','stl','foul','ftm','fta'],
}.items():
    configs[name] = (rotation+extra,external+extra)

def validate(config, data=data):
    folds = []
    for season in sorted(data.season.unique())[1:]:
        train = data[data.season<season]
        test = data[data.season==season]
        result = forecast(train,test,config)
        for target in TARGETS:
            result[target+'_base'] = train[target].mean()
        folds.append(result)
    held = pd.concat(folds)
    minimum = held[['off_poss','def_poss']].min(axis=1)
    held['exposure'] = np.select([minimum.isna(),minimum<250,minimum<750],
                                 ['unclassified','under_250','limited'],default='main')
    metrics = []
    for group, sample in [('P4',held),('ACC',held[held.acc]),*held.groupby('season'),*held.groupby('exposure')]:
        for target in TARGETS:
            q = sample.dropna(subset=[target])
            y, p = q[target],q[target+'_p']
            auc = roc_auc_score(y,p) if y.nunique()==2 else np.nan
            metrics.append([group,target,len(q),y.sum(),p.mean(),y.mean(),auc,brier_score_loss(y,p),
                            brier_score_loss(y,q[target+'_base'])])
    return held,pd.DataFrame(metrics,columns=['sample','target','n','hits','forecast','observed','auc','brier','base_brier'])

# Keep every other predictor and its column order fixed for the rating swap.
fixed_rotation = configs['richer'][0]
external_impact = configs['height'][1]
original_impact = [{'orapm':'O','drapm':'D'}.get(k,k) for k in external_impact]
configs['external_pair'] = (fixed_rotation,external_impact)
configs['without_pair'] = (fixed_rotation,[k for k in external_impact if k not in ['orapm','drapm']])
configs['original_pair'] = (fixed_rotation,original_impact)
runs = {key:validate(config) for key,config in configs.items()}
complete = data.dropna(subset=['O','D','orapm','drapm'])
for key in ['original_pair','external_pair','without_pair']:
    runs[key+'_complete'] = validate(configs[key],complete)
comparison = pd.concat([stats.assign(model=name) for name,(_,stats) in runs.items()])
comparison.to_csv(ROOT/'comparison.csv',index=False,float_format='%.8g')
for group in ['P4','ACC','limited']:
    print(group)
    print(comparison[comparison['sample']==group].pivot(index='model',columns='target',values=['auc','brier']).round(5).to_string())

held,stats = runs['original_pair']
preds = [t+'_p' for t in TARGETS]
columns = ['season','id','player','school','acc','exposure']+TARGETS+preds
held[columns].to_csv(ROOT/'backtest.csv',index=False,float_format='%.8g')
stats.to_csv(ROOT/'validation.csv',index=False,float_format='%.8g')
calibration = []
for group,sample in [('P4',held),('ACC',held[held.acc]),('limited',held[held.exposure=='limited'])]:
    for t in TARGETS:
        part = sample.dropna(subset=[t]).sort_values(t+'_p')
        bins = pd.qcut(part[t+'_p'].rank(method='average'),10,labels=False,duplicates='drop')
        for k,rows in part.groupby(bins):
            calibration.append([group,t,k+1,len(rows),rows[t+'_p'].mean(),rows[t].mean()])
pd.DataFrame(calibration,columns=['sample','target','decile','n','forecast','observed']).to_csv(
    ROOT/'calibration.csv',index=False,float_format='%.8g')
scout = pd.concat(pd.read_csv(f) for f in sorted((ROOT.parent/'reproduce/inputs').glob('scouting-*.csv')))
scout = attach(scout.merge(minutes.query('season==2027'),on='id',how='left',validate='one_to_one'))
assert scout.id.is_unique and scout[list(set().union(*configs['original_pair']))].notna().all().all()
forecast(data,scout,configs['original_pair'],save=True)[['board','id']+preds].to_csv(
    ROOT/'forecasts.csv',index=False,float_format='%.9g')

# Separate retrospective checks. Do not feed earlier vintages into deployment.
early = pd.read_csv(ROOT/'earlier.csv.gz')
assert early[['season','id']].duplicated().sum()==0
extra = []
for year in [2023,2024]:
    for key in ['external_pair','original_pair']:
        if key=='original_pair' and year==2023:
            continue  # no recovered original O,D for the 2021-22 training class
        train = early[early.season<year]
        if key=='original_pair':
            train=train[train.season==2023]
        test = early[early.season==year].dropna(subset=fixed_rotation)
        keep = ['season','id','acc']+TARGETS+preds
        extra.append(forecast(train,test,configs[key])[keep].assign(model=key,first_train=train.season.min()))
        if key=='external_pair' and year==2024:
            extra.append(forecast(train[train.season==2023],test,configs[key])[keep].assign(model=key,first_train=2023))
for key in ['external_pair','original_pair']:
    extra.append(runs[key][0][keep].assign(model=key,first_train=2024))
history = pd.concat(extra,ignore_index=True)
history.to_csv(ROOT/'historical_check.csv',index=False,float_format='%.8g')
summary = []
for (year,key,first),sample in history.groupby(['season','model','first_train']):
    for target in TARGETS:
        q = sample.dropna(subset=[target])
        y,p = q[target],q[target+'_p']
        summary.append([year,key,first,target,len(y),y.sum(),p.mean(),y.mean(),
                        roc_auc_score(y,p),brier_score_loss(y,p)])
pd.DataFrame(summary,columns=['season','model','first_train','target','n','hits','forecast','observed','auc','brier']).to_csv(
    ROOT/'historical_metrics.csv',index=False,float_format='%.8g')
