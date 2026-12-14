"""Optional upstream reconstruction. Supply Bart Torvik YYYY_all_advgames.json.gz files."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
RATES = ['efg','three_rate','ft_rate','shots40','boxO','boxD','usage']

def adjusted(path):
    with gzip.open(path) as source:
        d = pd.DataFrame(json.load(source))
    d = d[d[8]>0].reset_index(drop=True)
    teams = pd.Index(pd.unique(pd.concat([d[47],d[5]])))
    n = len(teams)
    own, opponent = teams.get_indexer(d[47]),teams.get_indexer(d[5])
    design = csr_matrix((np.ones(2*len(d)),(np.arange(len(d)).repeat(2),
                         np.c_[own,n+opponent].ravel())),shape=(len(d),2*n))
    fold = pd.util.hash_pandas_object(d[0].astype(str)+'|'+d[6],index=False).to_numpy()%5
    shots, minutes = d[24]+d[26], d[8]
    inputs = [(d[23]+1.5*d[25],shots),(d[26],shots),(d[28],shots),(40*shots,minutes)]
    inputs.extend((d[i]*minutes,minutes) for i in [30,31,10])
    result = {}
    for name,(num,den) in zip(RATES,inputs):
        den = np.asarray(den,float)
        values = np.divide(num.to_numpy(float),den,out=np.zeros(len(d)),where=den>0)
        corrected = values.copy()
        for k in range(5):
            train = (fold!=k)&(den>0)
            test = fold==k
            model = Ridge(alpha=10,solver='lsqr',tol=1e-7)
            model.fit(design[train],values[train],sample_weight=den[train]/den[train].mean())
            effect = model.coef_[n:]
            corrected[test] -= effect[opponent[test]]-np.average(effect[opponent[train]],weights=den[train])
        result[name] = pd.Series(corrected*den).groupby(d[51]).sum()/pd.Series(den).groupby(d[51]).sum().replace(0,np.nan)
    result['from_school'] = d.groupby(51)[47].first().where(d.groupby(51)[47].nunique()==1)
    return pd.DataFrame(result).rename_axis('id').reset_index()

labels = pd.read_csv(ROOT/'outcomes/transfer_labels.csv')
history = pd.concat(pd.read_csv(p) for p in sorted((ROOT/'reproduce/inputs').glob('transfer_history-*.csv')))
rows = []
for season in [2024,2025,2026]:
    box = adjusted(Path(sys.argv[1])/f'adv{season-1}.gz')
    prior = labels[labels.season==season][['id','season','from_school']].merge(box,on=['id','from_school'],validate='one_to_one')
    archive = history[history.year_post==season].dropna(subset=RATES)
    # Anonymous historical rows must match all seven pre-transfer adjusted stats uniquely.
    for _,p in prior.iterrows():
        matched = archive[(archive[RATES].sub(p[RATES].astype(float)).abs()<1e-6).all(axis=1)]
        rec = p.to_dict()
        if len(matched)==1 and matched.iloc[0].id in (0,p.id):
            rec.update(matched.iloc[0][['O','D','volume','team_strength']].to_dict())
        rows.append(rec)
features = pd.DataFrame(rows)
print(features.groupby('season').count())
features.to_csv(ROOT/'outcomes/prior.csv',index=False,float_format='%.10g')
