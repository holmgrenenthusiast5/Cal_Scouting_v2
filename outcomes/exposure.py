"""Recover prior minutes independently of whether a player appeared at his destination."""
import gzip
import json
from pathlib import Path
import sys
import pandas as pd

root=Path(__file__).resolve().parent
players=pd.read_csv(root/'transfer_labels.csv')[['id','season']]
scouting=pd.concat(pd.read_csv(f) for f in (root.parent/'reproduce/inputs').glob('scouting-*.csv'))
players=pd.concat([players,scouting[['id']].assign(season=2027)])
parts=[]
for year,group in players.groupby('season'):
    with gzip.open(Path(sys.argv[1])/f'adv{year-1}.gz') as file:
        games=pd.DataFrame(json.load(file))
    minutes=games.groupby(51)[8].sum()
    team_games=games.groupby(47)[6].nunique()
    team=games.groupby(51)[47].first()
    parts.append(group.assign(prior_minutes=group.id.map(minutes),team_games=group.id.map(team).map(team_games)))
data=pd.concat(parts).sort_values(['season','id'])
assert not data.isna().any().any()
data.to_csv(root/'minutes.csv',index=False,float_format='%.6f')
