"""From the project extract directory, export observed P4 player seasons and roster-only candidates."""
import gzip,json
from pathlib import Path
import pandas as pd
OUT=Path(__file__).resolve().parent
def teams(s): return set(s.split('|'))
b10=teams('Illinois|Indiana|Iowa|Maryland|Michigan|Michigan St.|Minnesota|Nebraska|Northwestern|Ohio St.|Penn St.|Purdue|Rutgers|Wisconsin')
b12=teams('Baylor|BYU|Cincinnati|Houston|Iowa St.|Kansas|Kansas St.|Oklahoma|Oklahoma St.|TCU|Texas|Texas Tech|UCF|West Virginia')
sec=teams('Alabama|Arkansas|Auburn|Florida|Georgia|Kentucky|LSU|Mississippi|Mississippi St.|Missouri|South Carolina|Tennessee|Texas A&M|Vanderbilt')
expansion=teams('Oregon|UCLA|USC|Washington|Arizona|Arizona St.|Colorado|Utah')
def minutes(y):
    g=pd.DataFrame(json.load(gzip.open(f'hist/adv{y}.gz')))[[0,6,47,48,51,8]]
    g.columns=['date','game','school','player','id','minutes']
    assert not g.duplicated(['date','game','school','id']).any()
    # Sum of both teams' box minutes gives the game length, including overtime.
    game=g.groupby(['date','game','school']).minutes.sum().reset_index()
    game['duration']=40+5*((game.minutes/5-40)/5).round().clip(lower=0)
    clock=game.groupby('school').duration.sum()
    p=g.groupby(['school','id']).agg(minutes=('minutes','sum'),player=('player','first')).reset_index()
    p['available']=p.school.map(clock)
    return p
def roster(y):return {k:(v[1],v[2]) for k,v in json.load(open(f'hist/r{y}.json')).items()}
s=pd.read_csv('star_model/season_features.csv')
rows=[];unknown=[]
previous=minutes(2023)
for y in [2024,2025,2026]:
    current=minutes(y)
    acc=set(s.loc[(s.year==y)&s.isacc,'source_team'])
    p4=acc|b10|b12|sec|(expansion if y>=2025 else set())
    assert p4<=set(current.school),p4-set(current.school)
    prev=previous.drop_duplicates('id',keep=False).set_index('id')
    p=current[current.school.isin(p4)].copy()
    p['from_school']=p.id.map(prev.school)
    p['transfer']=p.from_school.notna()&p.school.ne(p.from_school)
    p['acc']=p.school.isin(acc)
    rat=s[s.year==y][['id','source_team','O','D']].rename(columns={'source_team':'school'})
    p=p.merge(rat,on=['id','school'],how='left',validate='one_to_one')
    p['rapm']=p.O+p.D;p['season']=y
    rows.append(p)
    old,new=roster(y-1),roster(y)
    for rid,(name,team) in new.items():
        if team not in p4 or rid not in old or old[rid][1]==team:continue
        if not ((p.school==team)&(p.player==name)).any():
            unknown.append([y,rid,name,old[rid][1],team])
    previous=current
d=pd.concat(rows,ignore_index=True)
zero=pd.read_csv(OUT/'confirmed_zero.csv')
for r in zero.itertuples():
    prev=minutes(r.season-1)
    match=prev[(prev.school==r.from_school)&(prev.player==r.player)]
    assert len(match)==1
    ident=match.iloc[0].id
    assert not ((d.season==r.season)&(d.id==ident)).any()
    team=d[(d.season==r.season)&(d.school==r.school)].iloc[0]
    d.loc[len(d)]=dict(season=r.season,school=r.school,id=ident,player=r.player,minutes=0,available=team.available,acc=team.acc,transfer=True,from_school=r.from_school)
d[['season','id','player','school','from_school','acc','transfer','minutes','available','rapm']].to_csv(OUT/'player_seasons.csv',index=False)
u=pd.DataFrame(unknown,columns=['season','roster_id','player','from_school','school'])
key=['season','player','from_school','school']
u.merge(zero[key],on=key,how='left',indicator=True).query('_merge=="left_only"').drop(columns='_merge').to_csv(OUT/'roster_review.csv',index=False)
