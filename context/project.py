"""Fit transfers only, validate on later ACC arrivals and project the two boards."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
rel=pd.read_csv(ROOT/'reliability.csv')
metrics=rel.metric.unique()
s=pd.read_csv(Path(sys.argv[1])/'season.csv.gz')
assert not s.duplicated(['year','id']).any()
members=pd.read_csv(ROOT.parent/'outcomes/player_seasons.csv').query('acc')
board=pd.read_csv(ROOT.parent/'coverage/verified_ids.csv').query('inputs_complete')
def acc(year):
    return set(members[members.season.eq(min(max(year,2024),2026))].school)
def prepare():
    pairs=[]; candidates=[]
    labels=pd.read_csv(ROOT.parent/"outcomes/transfer_labels.csv")
    for year in sorted(s.year.unique()):
        a=s[s.year==year].copy()
        schools=a.drop_duplicates('team').set_index('team')
        assert acc(year+1)<=set(schools.index)
        a['season']=year+1
        for col in ['strength','pace']:
            a['acc_'+col]=schools.loc[sorted(acc(year+1)),col].mean()
        for key in metrics:
            k=rel.loc[(rel.year<=year)&(rel.metric==key),'k'].median()
            n=a[key+'_n']
            a[key+'_weight']=n/(n+k)
            for suffix,tag in [('', '_stable'),('_raw','_unadjusted')]:
                x=a[key+suffix]
                center=(n*x).sum()/n.sum()
                a[key+tag]=center+(x-center)*a[key+'_weight']
        a['log_min']=np.log1p(a.minutes)
        a['junior_or_older']=a.grade.isin(['Jr','Sr']).astype(float)
        if year in [2023,2024,2025]:
            pool=labels.loc[labels.season==year+1,['id','from_school']].merge(a,on='id',validate='one_to_one')
            assert (pool.from_school==pool.team).all()
            candidates.append(pool)
        if year==2026:
            current=board[['board','player','box_id']].merge(a,left_on='box_id',right_on='id',validate='one_to_one')
            assert len(current)==len(board)
            continue
        b=s[s.year==year+1].set_index('id').add_prefix('next_')
        t=a.join(b,on='id',how='inner',validate='one_to_one')
        t=t[(t.team!=t.next_team)&(t.minutes>=100)&(t.next_minutes>=100)&
            ((t.height-t.next_height).abs()<=3)].copy()
        t['acc']=t.next_team.isin(acc(year+1))
        for col in ['strength','pace']:
            t['destination_'+col]=t.next_team.map(schools[col])
        pairs.append(t)
    return pd.concat(pairs,ignore_index=True),current,pd.concat(candidates,ignore_index=True)
moves,scout,candidates=prepare()
transfer_features=candidates[["season","id"]].copy()

def features(df,key,reference,adjust=True):
    tag='_stable' if adjust else '_unadjusted'
    base=['height','junior_or_older','log_min','strength','pace']
    f=df[base].copy()
    for c in dict.fromkeys([key,'usage','three_share','assists','oreb']):
        f[c]=df[c+tag]
    for col in ['strength','pace']:
        f['dest_'+col]=df[reference+'_'+col]
    gap=f.dest_strength-f.strength
    f['role_change']=gap*(f.usage-20)
    f['skill_change']=gap*f[key]
    return f

def estimate(train,test,key,kind,vintage):
    if kind=='single':
        x=train[[key+'_raw']]
        z=test[[key+'_raw']]
    else:
        x=features(train,key,'destination',kind!='no_adjustment')
        z=features(test,key,'acc',kind!='no_adjustment')
        if kind=='no_destination':
            drop=['dest_strength','dest_pace','role_change','skill_change']
            x,z=x.drop(columns=drop),z.drop(columns=drop)
    scaler=StandardScaler().fit(x)
    n=train['next_'+key+'_n']
    k=rel.loc[(rel.year<vintage)&(rel.metric==key),'k'].median()
    w=n/(n+k)
    model=Ridge(alpha=60).fit(scaler.transform(x),train['next_'+key+'_raw'],sample_weight=w/w.mean())
    pred=model.predict(scaler.transform(z))
    return np.clip(pred,0,150 if key=='efg' else 100)

tests=[]; fits=[]; results=scout[['board','player','team','id']].copy()
for key in metrics:
    minimum=rel[rel.metric==key].min_each.iloc[0]
    valid=moves.dropna(subset=[key,'next_'+key+'_raw','destination_strength','destination_pace','usage','three_share','assists','oreb'])
    valid=valid[valid['next_'+key+'_n']>=minimum]
    for year in range(2023,2028):
        tr=valid[valid.season<year]
        test=valid[valid.acc & valid.season.eq(year)] if year<2027 else scout[scout[key].notna()]
        if year in [2024,2025,2026]:
            people=candidates[candidates.season==year].dropna(subset=[key,'height','usage','three_share','assists','oreb'])
            transfer_features.loc[people.index,'acc_'+key]=estimate(tr,people,key,'full',year)
        if not len(test):continue
        projected=estimate(tr,test,key,'full',year)
        fits.append([key,year,len(tr),len(test)])
        if year==2027:
            for suffix in ['_n','_raw','','_weight']:
                results[key+(suffix or '_adjusted')]=scout[key+suffix]
            results.loc[test.index,key+'_ACC']=projected
            continue
        q=test[['id','season','next_team']].copy()
        q['metric']=key
        q['actual']=test['next_'+key+'_raw']
        q['carry']=test[key+'_raw']
        q['adjusted']=test[key]
        for variant in ['single','no_adjustment','no_destination']:
            q[variant]=estimate(tr,test,key,variant,year)
        q['projected']=projected
        tests.append(q)
transfer_features.to_csv(ROOT/'transfer_features.csv',index=False,float_format='%.8g')
tests=pd.concat(tests,ignore_index=True)
tests.to_csv(ROOT/'backtest.csv',index=False,float_format='%.6f')
pd.DataFrame(fits,columns=['metric','year','train','scored']).to_csv(ROOT/'counts.csv',index=False)
results.to_csv(ROOT/'board.csv',index=False,float_format='%.4f')
stats=[]
for yr,part in [('pooled',tests),*tests.groupby('season')]:
    for key,q in part.groupby('metric'):
        row=dict(year=yr,metric=key,n=len(q),actual=q.actual.mean(),forecast=q.projected.mean())
        for v in ['carry','adjusted','single','no_adjustment','no_destination','projected']:
            row[v+'_mae']=(q[v]-q.actual).abs().mean()
        row['bias']=row['forecast']-row['actual']
        row['rho']=spearmanr(q.actual,q.projected).statistic
        row['mae_reduction']=100*(1-row['projected_mae']/row['carry_mae'])
        stats.append(row)
summary=pd.DataFrame(stats)
summary.to_csv(ROOT/'metrics.csv',index=False,float_format='%.6f')
print(summary.head(10).round(3).to_string(index=False))
print('People',tests.groupby('season').id.nunique().to_dict())
print(rel.groupby('metric').median(numeric_only=True).round(3))

# A compact staff view. Blank metrics have no prior opportunities.
view=results[['board','player','team']].copy()
for key,name in zip(metrics,['eFG %','2P %','3P %','FT %','3PA share %','Usage %','Turnover %','Assists per 100','Steals per 100','Offensive rebound %']):
    view[name+' observed']=results[key+'_raw']
    view[name+' average ACC']=results[key+'_ACC']
view.to_csv(ROOT/'players.csv',index=False,float_format='%.1f')
