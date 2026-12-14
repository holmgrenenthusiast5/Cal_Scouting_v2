"""Compare frozen v2 predictions with v3 on the same new outcomes."""
import io
from pathlib import Path
import subprocess
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

root = Path(__file__).resolve().parent
old = subprocess.check_output(['git','show','693700c9a26e648d4bc9924e34690f13bb3f8680:outcomes/backtest.csv'],cwd=root)
prior = pd.read_csv(io.BytesIO(old))
current = pd.read_csv(root/'backtest.csv')
pairs = current.merge(prior,on=['season','id'],validate='one_to_one',suffixes=('','_old'))
assert len(pairs)==len(current)==len(prior)
assert (pairs.rotation==pairs.rotation_old).all()
assert pairs.impact.equals(pairs.impact_old)
assert pairs.rotation_p.equals(pairs.rotation_p_old)
rows = []
for label,group in [('P4',pairs),('ACC',pairs[pairs.acc]),('limited',pairs[pairs.exposure=='limited'])]:
    for t in ['rotation','impact']:
        subset = group.dropna(subset=[t])
        y = subset[t]
        row = [label,t,len(y),int(y.sum())]
        for suffix in ['_p_old','_p']:
            p = subset[t+suffix]
            row.extend([p.mean(),roc_auc_score(y,p),brier_score_loss(y,p)])
        rows.append(row)
pd.DataFrame(rows,columns=['sample','target','n','hits','old_mean','old_auc','old_brier',
                           'new_mean','new_auc','new_brier']).to_csv(root/'release_comparison.csv',index=False,float_format='%.8g')

# Preserve the paired predictions and within-school dependence in each draw.
from scipy.stats import rankdata
import numpy as np
def auc(y,p):
    positives=y.sum()
    return (rankdata(p)[y==1].sum()-positives*(positives+1)/2)/(positives*(len(y)-positives))
q=pairs.dropna(subset=['impact'])
schools=list(q.groupby('school',sort=True).indices.values())
rng=np.random.default_rng(42)
y=q.impact.to_numpy()
new=q.impact_p.to_numpy()
old=q.impact_p_old.to_numpy()
diff=[]
for _ in range(2000):
    idx=np.concatenate([schools[i] for i in rng.integers(len(schools),size=len(schools))])
    diff.append(auc(y[idx],new[idx])-auc(y[idx],old[idx]))
pd.DataFrame([[len(q),len(schools),len(diff),auc(y,new)-auc(y,old),*np.quantile(diff,[.025,.975])]],
    columns=['transfers','schools','draws','auc_change','lower95','upper95']).to_csv(
    root/'rapm_interval.csv',index=False,float_format='%.8g')
