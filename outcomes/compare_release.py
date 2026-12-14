"""Compare frozen v1 predictions with v2 on the same new outcomes."""
import io
from pathlib import Path
import subprocess
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

root = Path(__file__).resolve().parent
old = subprocess.check_output(['git','show','4da2cf4186429e5506bd96920c8f77dcd86ebb5e:outcomes/backtest.csv'],cwd=root)
prior = pd.read_csv(io.BytesIO(old))
current = pd.read_csv(root/'backtest.csv')
pairs = current.merge(prior,on=['season','id'],validate='one_to_one',suffixes=('','_old'))
assert len(pairs)==len(current)==len(prior)
rows = []
for label,group in [('P4',pairs),('ACC',pairs[pairs.acc]),('limited',pairs[pairs.exposure=='limited'])]:
    for t in ['rotation','impact','all_conference_level']:
        subset = group.dropna(subset=[t])
        y = subset[t]
        row = [label,t,len(y),int(y.sum())]
        for suffix in ['_p_old','_p']:
            p = subset[t+suffix]
            row.extend([p.mean(),roc_auc_score(y,p),brier_score_loss(y,p)])
        rows.append(row)
pd.DataFrame(rows,columns=['sample','target','n','hits','old_mean','old_auc','old_brier',
                           'new_mean','new_auc','new_brier']).to_csv(root/'release_comparison.csv',index=False,float_format='%.8g')
