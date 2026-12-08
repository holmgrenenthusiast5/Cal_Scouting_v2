"""Run from the archived extract root, with this module in the scouting repository."""
from pathlib import Path
import json,gzip,re,unicodedata
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
out=Path(__file__).resolve().parent
def canon(s):
    return re.sub('(junior|jr|iii|ii|iv)$','',re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower()))
def unique_nearest(target,frame):
    # Compare everyone on the team over the same dates, treating missed games as zero.
    dates=target.index.intersection(frame.index)
    t=target.loc[dates].fillna(0)
    candidates=frame.loc[dates].fillna(0)
    errors=candidates.sub(t,axis=0).abs().mean().sort_values()
    if len(errors)<2 or (t>0).sum()<8:return None
    return errors.index[0],errors.iloc[0],errors.iloc[1]-errors.iloc[0],int((t>0).sum())
if __name__=='__main__':
    season=pd.read_csv('star_model/season_features.csv').query('year==2026')
    log=pd.DataFrame(json.load(gzip.open('hist/adv2026.gz')))
    log=log[[0,47,51,8]].set_axis(['date','team','id','minutes'],axis=1)
    frames={k:g.pivot_table(index='date',columns='id',values='minutes',aggfunc='sum') for k,g in log.groupby('team')}
    games={g['game']:g for g in json.load(open('work/games.json'))}
    teams={int(g['id']):g['name'] for g in json.load(open('work/teams.json'))}
    rows=[]
    for p in Path('work/raw').glob('*.gz'):
        for g in json.load(gzip.open(p)):
            m=games[g['game']]
            for a in g['data']['players']:
                if a.get('playerId') and a.get('boxSeconds') is not None:
                    rows.append([m['date'][:10].replace('-',''),teams[m['ht' if a['side']=='home' else 'at']],a['playerId'],a['boxSeconds']/60])
    halo=pd.DataFrame(rows,columns=['date','team','id','minutes'])
    halos={k:g.pivot_table(index='date',columns='id',values='minutes',aggfunc='sum') for k,g in halo.groupby('team')}
    line=[]; ids=[]
    for side in ['home','away']:
        slots=[f'{side}_{i}' for i in range(1,6)]
        d=pq.read_table('hist/2026.parquet',columns=['game_date',side,'contest_id',*slots,*[c+'_player_id' for c in slots]]).to_pandas()
        # Normalize on-court rows by game length; approximate minutes suffice for independent corroboration.
        d['exposure']=40/d.groupby('contest_id').contest_id.transform('size')
        d['date']=pd.to_datetime(d.game_date).dt.strftime('%Y%m%d')
        for c in slots:
            line.append(d.groupby([side,c,'date']).exposure.sum().rename_axis(['school','name','date']))
            ids.append(d[[side,c,c+'_player_id']].drop_duplicates().set_axis(['school','name','ncaa'],axis=1))
    line=pd.concat(line).groupby(level=[0,1,2]).sum()
    ids=pd.concat(ids).dropna().drop_duplicates()
    ids=ids[~ids.duplicated(['school','name'],False)&~ids.ncaa.duplicated(False)]
    schools={k:g.droplevel(0).unstack(0) for k,g in line.groupby(level=0)}
    adjusted=pd.read_csv('opponent_update/adjusted.csv').query('year==2026').set_index('id')
    result=[]
    for board in ['main','limited']:
        data=pd.read_csv(out/(board+'.csv'))
        old=pd.read_csv('opponent_update/low-possession-board.csv').set_index('name')
        for _,p in data.iterrows():
            name=p.iloc[0];school=p.iloc[1] if board=='main' else old.loc[name,'school']
            o,d=(p['Revised ORAPM'],p['Revised DRAPM']) if board=='main' else (p.ORAPM,p.DRAPM)
            matches=season[(abs(season.O-o)<.0051)&(abs(season.D-d)<.0051)]
            matches=matches[matches.player.map(canon).eq(canon(name))|matches.name.map(canon).eq(canon(name))]
            if len(matches)!=1:continue
            q=matches.iloc[0]; ni=ids[(ids.school==q.school)&(ids.name==q['name'])]
            if len(ni)!=1 or school not in halos:continue
            f=frames[q.source_team];f.index=f.index.astype(str)
            source=schools[q.school][q['name']];match=unique_nearest(source,f)
            if not match or match[0]!=q.id or match[1]>3 or match[2]<1:continue
            # Halo game timestamps are UTC, sometimes on the day after the provider's game date.
            hframe=halos[school].copy()
            hdates=pd.to_datetime(hframe.index,format='%Y%m%d')
            aligned={}
            for date in f.index:
                offset=(hdates-pd.Timestamp(date)).days
                keys=hframe.index[(offset>=0)&(offset<=1)]
                if len(keys)==1:aligned[date]=keys[0]
            align=pd.Series(aligned,dtype=str)
            align=align[~align.duplicated(False)]
            hframe=hframe.reindex(align.values).set_axis(align.index)
            h=unique_nearest(f[q.id],hframe)
            if not h or h[1]>1.5 or h[2]<1:continue
            ident,err,gap,n=h
            complete=adjusted.loc[q.id].notna().all() and pd.notna(q[['O','D','volume','team_strength']]).all()
            result.append([board,name,school,ni.iloc[0].ncaa,int(q.id),int(ident),match[3],match[1],match[2],n,err,gap,bool(complete)])
    evidence=pd.DataFrame(result,columns=['board','player','school','ncaa_id','box_id','halo_id','lineup_games','lineup_mae','lineup_margin','box_games','box_mae','box_margin','inputs_complete'])
    for k in ['ncaa_id','box_id','halo_id']:
        assert evidence[k].is_unique
    evidence.to_csv(out/'verified_ids.csv',index=False,float_format='%.4f')
    print(evidence.groupby('board').size())
