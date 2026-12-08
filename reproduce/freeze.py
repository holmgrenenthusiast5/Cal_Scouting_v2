"""Prepare versioned input matrices from the archived project extracts (optional)."""
from pathlib import Path
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent/'inputs'
ids=pd.read_csv(out.parents[1]/'coverage/verified_ids.csv')
season=pd.read_csv('star_model/season_features.csv').dropna(subset=['O','D'])
adjusted=pd.read_csv('opponent_update/adjusted.csv')
rates=['boxO','boxD','usage','efg','three_rate','ft_rate','shots40']
features=['O','D','volume','team_strength']+rates
season=season.drop(columns=rates).merge(adjusted[['year','id']+rates],on=['year','id'],validate='one_to_one')
def save(d,name):
    if name=='limited_history':
        d=d.drop(columns='id')
    if name=='transfer_history':
        audited=pd.read_csv(out.parents[1]/'coverage/historical/cases.csv')
        valid=set(zip(audited.box_id,audited.year_post))
        d=d.copy()
        d['id']=[i if (i,y) in valid else 0 for i,y in zip(d.id,d.year_post)]
    # Consecutive blocks preserve fitting order and keep each plain-text file inspectable.
    for i in range(0,len(d),500):
        d.iloc[i:i+500].to_csv(out/f'{name}-{i:05d}.csv',index=False)
latest=ids.merge(season.query('year==2026'),left_on='box_id',right_on='id',validate='one_to_one')
save(latest[['board','id']+features],'scouting')
season['poss']=np.expm1(season.volume).round()
later=season[['id','year','O','D','poss','school']].copy()
later.year-=1
d=season.merge(later,on=['id','year'],suffixes=('','_next')).query('500<=poss<1500 and poss_next>=1000').copy()
d['transfer']=d.school!=d.school_next
save(d[['id','year','transfer','O_next','D_next']+features],'limited_history')
moves=pd.read_csv('star_model/transfer_features.csv').query('year_post>=2023 or year_post==2021')
history=moves.merge(season[['id','year']+features],left_on=['id','year_pre'],right_on=['id','year'],validate='many_to_one',suffixes=('_prior',''))
save(history[['id','year_post','actual','isacc','median_threshold','star_threshold']+features],'transfer_history')
acc=pd.read_csv('hist/ACC2026.csv'); ref=pd.read_csv('hist/split2026.csv')
ref=ref[ref.school.isin(acc.school)&(ref.volume>0)]
save(ref[['O','D']],'reference')
