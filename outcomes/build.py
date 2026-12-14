"""Build destination-season labels independently of prediction and feature availability."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
d=pd.read_csv(ROOT/'player_seasons.csv')
assert not d.duplicated(['season','school','id']).any()
assert d.minutes.between(0,d.available).all()
ratings = pd.read_csv(ROOT/'sources.csv.gz')
ratings['rapm'] = ratings.orapm + ratings.drapm
d = d.drop(columns='rapm').merge(ratings[['id','year','rapm']].rename(columns={'year':'season'}),
                                 on=['season','id'],how='left',validate='one_to_one')
d['minute_share']=d.minutes/d.available
summaries=[]
for cutoff in [.30,.35,.40]:
    rotation=d.minute_share.ge(cutoff)
    for year,g in d[d.acc].groupby('season'):
        field=g.loc[rotation[g.index],'rapm']
        mid,high=field.quantile([.5,.9])
        summaries.append([year,cutoff,len(field),field.count(),mid,high])
        if cutoff==.35:
            year_mask=d.season.eq(year)
            for key,threshold in [('impact',mid),('all_conference_level',high)]:
                beat=d.rapm.gt(threshold) if key=='impact' else d.rapm.ge(threshold)
                d.loc[year_mask,key]=(rotation&beat)[year_mask].astype(int)
                d.loc[year_mask&rotation&d.rapm.isna(),key]=float('nan')
d['rotation']=(d.minute_share>=.35).astype(int)
t=d[d.transfer].copy()
assert (t.loc[t.rotation==0,['impact','all_conference_level']]==0).all().all()
assert t.loc[t.all_conference_level.eq(1),'impact'].eq(1).all()
t.to_csv(ROOT/'transfer_labels.csv',index=False,float_format='%.8g')
pd.DataFrame(summaries,columns=['season','rotation_share','rotation_players','rated_rotation_players','impact_median','all_conference_p90']).to_csv(ROOT/'cutoffs.csv',index=False,float_format='%.8g')
print(t.groupby('season')[['rotation','impact','all_conference_level']].agg(['count','sum']))
