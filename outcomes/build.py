"""Build destination-season labels independently of prediction and feature availability."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
d=pd.read_csv(ROOT/'player_seasons.csv')
assert not d.duplicated(['season','school','id']).any()
assert d.minutes.between(0,d.available).all()
# Prefer audited post-transfer RAPM wherever the stable box ID has been verified.
audit=pd.read_csv(ROOT.parent/'coverage/historical/cases.csv').query('verified')
audited=audit.set_index(['year_post','box_id']).actual
known=pd.Series(audited.reindex(pd.MultiIndex.from_frame(d[['season','id']])).to_numpy(),index=d.index)
overlap=known.notna()&d.rapm.notna()
assert (known[overlap]-d.loc[overlap,'rapm']).abs().max()<1e-6
d['rapm']=known.combine_first(d.rapm)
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
