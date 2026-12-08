exec(open('limited/model.py').read().split('low=pd.')[0])
q=s[['id','year','school']].copy();q.year-=1
z=d.merge(q,on=['id','year'],suffixes=('','_next')).query('school!=school_next')
e=[]
for y in sorted(z.year.unique())[1:]:
 t=z[z.year==y];mu=fit(d[d.year<y]).predict(t[features]).sum(1);e.extend(t.O_next+t.D_next-mu)
q=s[s.year==2026].copy();p=fit(d).predict(q[features]);q['projO']=p[:,0];q['projD']=p[:,1]
from fit import thresholds
print(len(e),thresholds(2026))
for i,c in enumerate(thresholds(2026)):q[f'p{i}']=100*(p.sum(1)[:,None]+e>c).mean(1)

from pathlib import Path
out=Path(__file__).resolve().parent
evidence=pd.read_csv(out/'verified_ids.csv')
limited=evidence[evidence.board=='limited'].merge(q[['id','projO','projD','p0','p1']],left_on='box_id',right_on='id',validate='one_to_one')
original=pd.read_csv(out.parent/'limited-projections.csv')
limited=limited.merge(original,left_on='player',right_on='name',validate='one_to_one')
assert (limited['projO']-limited['Projected offense']).abs().max() < .0051
assert (limited['projD']-limited['Projected defense']).abs().max() < .0051
limited[['box_id','projO','projD','p0','p1']].round(6).to_csv(out/'ridge_replay.csv',index=False)
scenarios=pd.read_csv('cal_fit/scenarios.csv')
main=evidence[evidence.board=='main'].merge(scenarios,left_on='player',right_on='Player',validate='one_to_one',suffixes=('','_scenario'))
assert (main.box_id==main.id).all()
audit=pd.read_csv('star_model/player_audit.csv')
main=main.merge(audit,on='Player',suffixes=('','_audit'),validate='one_to_one')
cols=['O_pre','D_pre','boxO_pre','boxD_pre','usage_pre','volume_pre','team_strength_pre','efg','three_rate','ft_rate','shots40','dest','games','minutes_sd','impact_sd','impact_p90','award_profile']
ok=main[[c+'_audit' if c+'_audit' in main else c for c in cols]].notna().all(axis=1)
main.loc[ok,['box_id','Player']].to_csv(out/'archived_inputs_checked.csv',index=False)
