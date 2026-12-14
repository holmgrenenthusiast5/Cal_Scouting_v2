"""Optional rebuild of the source snapshot. See README for file names."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
source = Path(sys.argv[1])
players = pd.read_csv(root/'player_seasons.csv')
live = pd.read_csv(root.parent/'coverage/verified_ids.csv').query('inputs_complete')
audit = pd.read_csv(root.parent/'coverage/historical/evidence.csv').query('verified')
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge

# Estimate opponent effects out of fold by game, then aggregate adjusted rates.
def skills(g):
    g = g.reset_index(drop=True)
    teams = pd.Index(pd.unique(pd.concat([g.school,g[5]])))
    n = len(teams)
    own, opp = teams.get_indexer(g.school), teams.get_indexer(g[5])
    X = csr_matrix((np.ones(2*len(g)),(np.arange(len(g)).repeat(2),
                   np.c_[own,n+opp].ravel())),shape=(len(g),2*n))
    pair = np.sort(g[['school',5]].to_numpy(),axis=1)
    fold = pd.util.hash_pandas_object(pd.DataFrame(pair).assign(date=g.date),index=False).to_numpy()%5
    minutes = g.minutes
    rates = g[[34,35,36,37,38,39,42,'ftm','fta','fgm','fga','tpm','tpa']].mul(40).div(minutes,axis=0)
    rates.columns = 'orb drb ast tov stl blk foul ftm fta fgm fga tpm tpa'.split()
    rates[['bo','bd','use']] = g[[30,31,10]]
    y = rates.to_numpy(dtype=float)
    adjusted = y.copy()
    for k in range(5):
        train = fold!=k
        weights = minutes[train].to_numpy()
        model = Ridge(alpha=10,solver='lsqr',tol=1e-7).fit(X[train],y[train],sample_weight=weights/weights.mean())
        eff = model.coef_[:,n:].T
        adjusted[~train] -= eff[opp[~train]]-np.average(eff[opp[train]],axis=0,weights=weights)
    result = pd.DataFrame(adjusted,columns=rates.columns).mul(minutes,axis=0).groupby(g.id).sum()
    total = minutes.groupby(g.id).sum()
    return result.div(total,axis=0).assign(log_minutes=np.log1p(total))

snapshots = []
moments = {}
previous = None
logs = []
for year in range(2022, 2027):
    with gzip.open(source/f'adv{year}.gz') as f:
        g = pd.DataFrame(json.load(f)).sort_values(0,kind='stable')
    g = g[g[8]>0].copy()
    g['date'] = g[0].astype(str)
    g['fgm'],g['fga'] = g[23]+g[25],g[24]+g[26]
    g = g.rename(columns={51:'id',47:'school',8:'minutes',25:'tpm',26:'tpa',27:'ftm',28:'fta'})
    current = skills(g)
    counts_by_id = g.groupby('id').minutes.sum()
    logs.append(counts_by_id)
    if year==2022:
        previous = current
        continue
    keys = ['date' ,'fgm','fga','tpm','tpa','ftm','fta']
    b = pd.read_csv(source/f'player_box{year}.gz',usecols=['game_date','team','player_id','mins',*keys[1:]]).dropna(subset=['player_id'])
    b['date'] = pd.to_datetime(b.game_date,format='mixed').dt.strftime('%Y%m%d')
    # First identify schools by repeated matching game lines across multiple players.
    match = g.loc[g.fga+g.fta>0,keys+['id','school','minutes']].merge(b,on=keys)
    match = match[(match.minutes-match.mins).abs()<=1.5]
    counts = match.groupby(['school','team']).size().reset_index(name='n').sort_values('n',ascending=False)
    schools = counts[counts.n>=35].drop_duplicates('school').drop_duplicates('team')
    votes = match.merge(schools[['school','team']]).groupby(['id','player_id']).date.nunique().reset_index(name='games')
    votes = votes.sort_values('games',ascending=False)
    votes['gap'] = votes.games-votes.groupby('id').games.shift(-1,fill_value=0)
    links = votes.drop_duplicates('id').query('games>=3 and gap>=2')
    links = links[~links.player_id.duplicated(False)].set_index('id')
    verified = audit.query('season==@year')[['box_id','ncaa_id']]
    if year==2026:
        verified = pd.concat([verified,live[['box_id','ncaa_id']]])
    verified = verified.drop_duplicates().set_index('box_id',verify_integrity=True).ncaa_id
    overlap = links.index.intersection(verified.index)
    assert links.loc[overlap,'player_id'].eq(verified.loc[overlap]).all()
    links = links.reindex(links.index.union(verified.index))
    links['player_id'] = verified.combine_first(links.player_id)
    links['audit'] = links.index.isin(verified.index)
    assert links.player_id.is_unique
    r = pd.read_csv(source/f'rr{year}.gz')
    assert r.estimand.eq('league').all() and r.season.eq(year).all()
    assert np.allclose(r.orapm+r.drapm,r.rapm_net)
    m = g.groupby('id')
    team_games = g.groupby('school')[6].nunique()
    traits = pd.DataFrame({'height':m[49].first(),'class_year':m[50].first(),
        'availability':m[6].nunique()/m.school.first().map(team_games),
        'trend':m.tail(10).groupby('id').minutes.mean()-m.minutes.mean()})
    # Sufficient statistics let a clean clone refit the rolling D-I regression.
    pool = previous.join(links.join(r.set_index('player_id'),on='player_id',rsuffix='_r').rapm_net).dropna()
    pool = pool[pool.log_minutes>=np.log1p(100)]
    matrix = np.column_stack([np.ones(len(pool)),pool.to_numpy()])
    moments[year] = (matrix.T @ matrix).round(8).tolist()
    previous = current
    ids = set(players.loc[players.season==year,'id']) | set(players.loc[players.transfer & players.season.eq(year+1),'id'])
    if year==2026:
        ids.update(live.box_id)
    out = traits.reindex(sorted(ids)).join(links).join(r.set_index('player_id')[['orapm','drapm','off_poss','def_poss']],on='player_id')
    out['year'] = year
    if year<2026:
        need = players.loc[players.transfer & players.season.eq(year+1),'id']
    else:
        need = live.box_id
    out = out.join(current.reindex(need))
    school = g.groupby('id').school.first()
    weighted = (current.bo + current.bd)*counts_by_id
    context = weighted.groupby(school).sum()/counts_by_id.groupby(school).sum()
    out['context'] = school.reindex(need).map(context)
    out['history_minutes'] = np.log1p(pd.concat(logs,axis=1).sum(axis=1).reindex(need))
    out['height_vs_team'] = (traits.height - school.map(traits.height.groupby(school).mean())).reindex(need)

    print(year,len(out),out.orapm.count(),out.height.count(),len(overlap),flush=True)
    snapshots.append(out.rename_axis('id').reset_index())
(root/'skill_moments.json').write_text(json.dumps(dict(features=list(previous),years=moments)))
pd.concat(snapshots).to_csv(root/'sources.csv.gz',compression={'method':'gzip','mtime':0},index=False,float_format='%.10g')
