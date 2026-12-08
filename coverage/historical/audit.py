"""From the archived extract root: python /path/to/coverage/historical/audit.py"""
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

OUT=Path(__file__).resolve().parent
v=pd.read_csv(OUT.parents[1]/'validation.csv')
moves=pd.read_csv('star_model/transfer_features.csv').query('isacc')
keys=['year_post','player_pre']
v=v.merge(moves,on=keys,how='left',validate='one_to_one',suffixes=('','_source'))
assert len(v)==202 and v.id.notna().all()
assert (v.year_post==v.year_pre+1).all() and (v.school_pre!=v.school_post).all()
assert not v.duplicated(["year_post","id"]).any()
assert np.allclose(v.actual,v.actual_source) and (v.team_pre!=v.team_post).all()
assert np.allclose(v.actual,v.O_post+v.D_post)
assert (v.above==(v.actual>v.median_threshold)).all() and (v.star==(v.actual>v.star_threshold)).all()
checks=[]
for year in range(int(v.year_pre.min()),int(v.year_post.max())+1):
    labels=pd.read_csv(f'hist/split{year}.csv').set_index(['school','name'])
    box=pd.DataFrame(json.load(gzip.open(f'hist/adv{year}.gz')))[[0,47,51,8]]
    frames={team:g.pivot_table(index=0,columns=51,values=8,aggfunc='sum') for team,g in box.groupby(47)}
    chunks=[]; ids=[]
    for side in ['home','away']:
        slots=[f'{side}_{i}' for i in range(1,6)]
        ds=pq.read_table(f'hist/{year}.parquet',columns=['contest_id','game_date',side,*slots,*[c+'_player_id' for c in slots]]).to_pandas()
        ds['date']=pd.to_datetime(ds.game_date,format='mixed').dt.strftime('%Y%m%d')
        ds['minutes']=40/ds.groupby('contest_id').contest_id.transform('size')
        for c in slots:
            chunks.append(ds.groupby([side,c,'date']).minutes.sum().rename_axis(['school','name','date']))
            ids.append(ds[[side,c,c+'_player_id']].drop_duplicates().set_axis(['school','name','ncaa'],axis=1))
    minutes=pd.concat(chunks).groupby(level=[0,1,2]).sum()
    ids=pd.concat(ids).dropna().drop_duplicates()
    ids=ids[~ids.duplicated(['school','name'],False)&~ids.ncaa.duplicated(False)].set_index(['school','name'])
    for leg in ['pre','post']:
        for i,row in v[v['year_'+leg]==year].iterrows():
            k=(row['school_'+leg],row['name_'+leg])
            assert np.allclose(labels.loc[k,['O','D']].astype(float),row[['O_'+leg,'D_'+leg]].astype(float))
            f=frames[row['team_'+leg]]
            target=minutes.loc[k]
            # Include missed games on shared school game dates.
            dates=f.index.intersection(minutes.loc[k[0]].index.get_level_values('date').unique())
            t=target.reindex(dates).fillna(0); f=f.loc[dates].fillna(0)
            err=f.sub(t,axis=0).abs().mean().sort_values()
            ncaa=ids.loc[k,'ncaa'] if k in ids.index else None
            games=int((t>0).sum()); gap=err.iloc[1]-err.iloc[0]
            ok=bool(ncaa and games>=8 and err.index[0]==row.id and err.iloc[0]<=3 and gap>=1)
            checks.append([i,leg,year,*k,row.id,ncaa,err.index[0],len(dates),games,err.iloc[0],gap,ok])
e=pd.DataFrame(checks,columns=['row','leg','season','school','lineup_label','box_id','ncaa_id','nearest_box_id','shared_dates','appearances','minute_mae','next_best_gap','verified'])
e.to_csv(OUT/'evidence.csv',index=False)
v['pre_verified']=e.query('leg=="pre"').set_index('row').verified
v['post_verified']=e.query('leg=="post"').set_index('row').verified
v['verified']=v.pre_verified&v.post_verified
v['box_id']=v.id
v[[*keys,'box_id','school_pre','school_post','pre_verified','post_verified','verified','actual','above','star','common_xgb','xgb_above_probability','xgb_all_acc_probability']].to_csv(OUT/'cases.csv',index=False)
