"""Audit legacy board exports and evaluate skills with zero attempts. Run from repo root."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

out=Path('coverage')
roles=pd.read_csv('skill_score/results/legacy_scores.csv')
verified=pd.read_csv(out/'verified_ids.csv')
skill=pd.read_csv('skill_score/results/contributions.csv').set_index('id')
forecasts=pd.read_csv('outcomes/forecasts.csv').set_index(['board','id'],verify_integrity=True)
cols=['In the Rotation (%)','Impact Player (%)']
published={}
external=pd.read_csv('outcomes/sources.csv.gz').query('year==2026').set_index('id',verify_integrity=True)
ratings=pd.concat(pd.read_csv(f) for f in sorted(Path('reproduce/inputs').glob('scouting-*.csv'))).set_index('id',verify_integrity=True)
ratings=ratings.rename(columns={'O':'orapm','D':'drapm'}).join(external[['player_id','off_poss','def_poss']])
summaries=[]
for board,file,key in [('main','scouting-board.csv','Player'),('limited','limited-projections.csv','name')]:
    data=pd.read_csv(file)
    # Use the verified crosswalk to attach model inputs by persistent box ID.
    roles_board=roles.query('board==@board').set_index('published_name')
    assert set(data[key])==set(roles_board.index)
    data=data.drop(columns=[c for c in data if '(%)' in c or c.startswith('Projected')])
    data[cols]=np.nan
    if board=='main':
        trips=pd.read_csv('possession-screen.csv').query("retained")[['Player','offensive_possessions','defensive_possessions']]
        data=data.merge(trips,on='Player',how='left',validate='one_to_one')
        assert data[['offensive_possessions','defensive_possessions']].ge(750).all().all()
    else:
        measurements=json.JSONDecoder().raw_decode(Path('index.html').read_text().split('const data=',1)[1])[0]
        measured=pd.DataFrame([[p[0],p[5],p[6],p[9]] for p in measurements],columns=['name','ORAPM','DRAPM','Total RAPM'])
        data=data.merge(measured,on='name',validate='one_to_one')
        assert len(data)==len(roles_board)
        assert data[['off_possessions','def_possessions']].min(axis=1).between(250,749).all()
    data['Score status']='Insufficient data: source ID linkage unverified'
    links=verified.query('board==@board and inputs_complete').set_index('player')
    ids=data[key].map(links.box_id)
    stats=ratings.reindex(ids).set_axis(data.index)
    assert stats.player_id.equals(data[key].map(links.ncaa_id)) or stats.player_id.fillna(-1).eq(data[key].map(links.ncaa_id).fillna(-1)).all()
    assert stats.orapm.notna().equals(ids.notna())
    raw=stats.orapm+stats.drapm
    percentile=((raw.rank(method='average')-1)*100/(raw.count()-1)).round(2)
    if board=='main':
        data['Revised ORAPM']=stats.orapm.round(2)
        data['Revised DRAPM']=stats.drapm.round(2)
        data['Revised RAPM']=raw.round(2)
        data['Difference']=(data['Revised RAPM']-data['Initial RAPM']).round(2)
        data['Revised percentile on board']=percentile
    else:
        data['ORAPM']=stats.orapm.round(2)
        data['DRAPM']=stats.drapm.round(2)
        data['Total RAPM']=raw.round(2)
        data['Board percentile']=percentile
    data['SportsDataverse offensive possessions']=stats.off_poss
    data['SportsDataverse defensive possessions']=stats.def_poss
    mapped=data[key].map(links.halo_id)
    scores=mapped.map(skill.score)
    ranks=scores.rank(method='average')
    data['Skill Score percentile']=(1+98*(ranks-1)/(scores.count()-1)).round()
    published[board]={}
    for i,name in data[key].items():
        if name not in links.index:continue
        link=links.loc[name]
        box=int(link.box_id)
        prediction=forecasts.loc[(board,box),['rotation_p','impact_p']]
        data.loc[i,cols]=(prediction*100).round(2).values
        data.loc[i,'Score status']='Identity checked'
        vals=data.loc[i,cols+['Skill Score percentile']].tolist()
        vals.extend([round(stats.orapm[i],2),round(stats.drapm[i],2),round(raw[i],2),percentile[i]])
        published[board][name]=[None if pd.isna(v) else float(v) for v in vals]
    data['Skill model position']=mapped.map(skill.role)
    data['Skill Score status']=np.where(scores.notna(),'Rebuilt position model','Insufficient data')
    data.rename(columns=lambda c:c.replace('Revised','Model').replace('Initial','Halo'),inplace=True)
    data.to_csv(out/(board+'.csv'),index=False)
    summary=pd.DataFrame({'position':data[key].map(roles_board.position),'verified':data[key].isin(links.index),'forecasts':data[cols[0]].notna(),'skills':scores.notna()})
    group=summary.groupby('position').agg(players=('position','size'),verified=('verified','sum'),forecasts=('forecasts','sum'),skills=('skills','sum'))
    summaries.append(group.assign(board=board))
pd.concat(summaries).to_csv(out/'counts.csv')
(out/'scores.js').write_text('const releasedScores='+json.dumps(published,allow_nan=False,separators=(',',':'))+';')
raw=pd.read_csv('skill_score/inputs.csv.gz')
skills=['FT','2P','3P','AST','TOV','STL','BLK','OREB','DREB']
s=raw.groupby('id').sum(numeric_only=True)
x=pd.DataFrame({k:s[k]/s[k+'_den'].replace(0,np.nan) for k in skills})
meta=raw.drop_duplicates('id').set_index('id').loc[x.index]
rows=[]
for train,test in GroupKFold(5).split(x,groups=meta.team):
    cutoff=meta.iloc[train].net_rapm.quantile(.75)
    for i in test:
        if not x.iloc[i].isna().any(): continue
        cols=x.columns[x.iloc[i].notna()]
        tr=meta.iloc[train]
        ids=x.loc[tr.index[tr.role==meta.iloc[i].role],cols].dropna().index
        labels=meta.loc[ids,'net_rapm']>cutoff
        if labels.nunique()<2: continue
        model=make_pipeline(StandardScaler(),LogisticRegression()).fit(x.loc[ids,cols],labels)
        rows.append([x.index[i],','.join(x.columns[x.iloc[i].isna()]),meta.iloc[i].role,meta.iloc[i].net_rapm>cutoff,model.predict_proba(x.iloc[[i]][cols])[0,1]])
r=pd.DataFrame(rows,columns=['id','zero_attempt_skill','position','above_quarter','score'])
r.to_csv(out/'optional_holdout.csv',index=False)
for k,g in r.groupby('zero_attempt_skill'):
    print(k,len(g),g.above_quarter.sum(),roc_auc_score(g.above_quarter,g.score) if g.above_quarter.nunique()==2 else None)
