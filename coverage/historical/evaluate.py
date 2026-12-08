"""Recalculate reported metrics directly from the frozen player-level cases."""
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
out=Path(__file__).resolve().parent
v=pd.read_csv(out/'cases.csv')
def ranked(d):
    return d.sort_values(['year_post','xgb_all_acc_probability','player_pre'],ascending=[True,False,True]).groupby('year_post').head(10).index
v['original_top10']=v.index.isin(ranked(v))
rows=[]
for group,d in [('original',v),('verified',v[v.verified])]:
    top=ranked(d)
    for year,q in [('pooled',d),*d.groupby('year_post')]:
        t=q.loc[q.index.intersection(top)];o=q.drop(t.index)
        rows.append(dict(sample=group,year=year,n=len(q),rank_correlation=q.common_xgb.corr(q.actual,method='spearman'),
            above_auc=roc_auc_score(q.above,q.xgb_above_probability),impact_auc=roc_auc_score(q.star,q.xgb_all_acc_probability),
            above_brier=brier_score_loss(q.above,q.xgb_above_probability),impact_brier=brier_score_loss(q.star,q.xgb_all_acc_probability),
            top_n=len(t),top_above=t.above.sum(),top_impact=t.star.sum(),other_n=len(o),other_above=o.above.sum(),other_impact=o.star.sum()))
pd.DataFrame(rows).to_csv(out/'results.csv',index=False,float_format='%.6f')
print(pd.DataFrame(rows).to_string(index=False))
print('Original picks surviving:',v[v.verified&v.original_top10][['above','star']].agg(['sum','count']))
bounds=[]
for group,d in [('original',v),('verified',v[v.verified])]:
    for year,g in d.groupby('year_post'):
        cutoff=g.xgb_all_acc_probability.nlargest(10).min()
        auto=g[g.xgb_all_acc_probability>cutoff];tied=g[g.xgb_all_acc_probability==cutoff]
        k=10-len(auto)
        for label in ['above','star']:
            lo=int(auto[label].sum()+max(0,k-(~tied[label]).sum()))
            hi=int(auto[label].sum()+min(k,tied[label].sum()))
            bounds.append([group,year,label,len(tied),k,lo,hi])
b=pd.DataFrame(bounds,columns=['sample','year','label','tied','slots','minimum','maximum'])
b.to_csv(out/'tie_sensitivity.csv',index=False)
print(b.groupby(['sample','label'])[['minimum','maximum']].sum())
