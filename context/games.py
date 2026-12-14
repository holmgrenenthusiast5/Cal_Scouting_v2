"""Build game-adjusted player-season snapshots. Supply directory of advYYYY.gz files."""
from pathlib import Path
import gzip,json,sys
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
stats=['efg','two','three','ft','three_share','usage','turnover','assists','steals','oreb']
def prepare(year):
    with gzip.open(Path(sys.argv[1])/f'adv{year}.gz') as src:
        g=pd.DataFrame(json.load(src))[[0,5,6,8,23,24,25,26,27,28,34,36,37,38,46,47,49,50,51]]
    g.columns='date opp game minutes m2 a2 m3 a3 fm fa orb ast tov stl site team height grade id'.split()
    g=g.query('minutes>0').copy()
    assert g.groupby('id').team.nunique().max()==1
    g['key']=g.date.astype(str)+'|'+g[['opp','team']].min(axis=1)+'|'+g[['opp','team']].max(axis=1)
    g['fga']=g.a2+g.a3
    g['miss']=g.fga-g.m2-g.m3
    g['used']=g.fga+.44*g.fa+g.tov
    g['poss']=g.used-g.orb
    g['points']=2*g.m2+3*g.m3+g.fm
    sums=g.groupby(['key','team'])[['minutes','used','poss','miss']].transform('sum')
    share=5*g.minutes/sums.minutes
    # Blended estimate for the two teams, with one-sided fallback.
    g['team_poss']=sums.poss
    g['court']=share*g.groupby('key').team_poss.transform(lambda v:(v.min()+v.max())/2)
    g['team_used']=share*sums.used
    g['misses']=share*sums.miss
    g['venue']=g.site.map({'H':1.,'A':-1.,'N':0.})
    assert g.venue.notna().all()
    for name,num,den in zip(stats+['offense'],
        [g.m2+1.5*g.m3,g.m2,g.m3,g.fm,g.a3,g.used,g.tov,g.ast,g.stl,g.orb,g.points],
        [g.fga,g.a2,g.a3,g.fa,g.fga,g.team_used,g.used,g.court,g.court,g.misses,g.court/5]):
        g[name]=100*num
        g[name+'_n']=den
    return g

def adjust_usage(g):
    # Team usage sums to 100%. Estimate opponent effects on specific roles instead.
    team=pd.Index(sorted(set(g.team)|set(g.opp)))
    n=len(team)
    a,b=team.get_indexer(g.team),team.get_indexer(g.opp)
    folds=pd.util.hash_pandas_object(g.key,index=False).to_numpy()%5
    den=g.usage_n.to_numpy()
    rate=g.usage.to_numpy()/den
    corrected=rate.copy()
    for k in range(5):
        tr=folds!=k
        sums=g[tr].groupby('id')[['usage','usage_n']].sum()
        base=g.id.map(sums.usage/sums.usage_n).to_numpy()
        role=np.digitize(base,[16.,22.])
        X=csr_matrix((np.ones(2*len(g)),(np.arange(len(g)).repeat(2),
                     np.c_[role*n+a,3*n+role*n+b].ravel())),shape=(len(g),6*n))
        from scipy.sparse import hstack
        X=hstack([X,csr_matrix(np.eye(3)[role]*g.venue.to_numpy()[:,None])],format='csr')
        m=Ridge(alpha=30,solver='lsqr',tol=1e-7).fit(X[tr],(rate-base)[tr],sample_weight=den[tr]/den[tr].mean())
        offsets=m.coef_[3*n:6*n][role*n+b]
        for j in range(3):
            test=(~tr)&(role==j)&np.isfinite(base)
            train=tr&(role==j)
            corrected[test]-=offsets[test]-np.average(offsets[train],weights=den[train])+m.coef_[6*n+j]*g.venue.to_numpy()[test]
    return pd.Series(corrected*den,index=g.index).groupby(g.id).sum()/g.groupby('id').usage_n.sum()

def fit(g,full=False):
    # Weighted team-game sufficient statistics give the same coefficients as player rows.
    names=stats+(['offense'] if full else [])
    cols=[v for name in names for v in (name,name+'_n')]
    group=['key','team','opp','venue']
    d=g.groupby(group,as_index=False)[cols].sum()
    teams=pd.Index(sorted(set(d.team)|set(d.opp)))
    n=len(teams)
    own,opp=teams.get_indexer(d.team),teams.get_indexer(d.opp)
    X=csr_matrix((np.ones(2*len(d)),(np.arange(len(d)).repeat(2),
                    np.c_[own,n+opp].ravel())),shape=(len(d),2*n))
    from scipy.sparse import hstack
    X=hstack([X,csr_matrix(d[['venue']].values)],format='csr')
    fold=pd.util.hash_pandas_object(d.key,index=False).to_numpy()%5
    out=g.groupby('id').agg(team=('team','first'),minutes=('minutes','sum'),height=('height','first'),grade=('grade','first'))
    effects=pd.DataFrame(index=d.index)
    for name in names:
        if name=='usage':
            effects[name]=0.0
            continue
        den=d[name+'_n'].to_numpy()
        y=d[name].to_numpy()/np.where(den>0,den,1)
        for k in range(5):
            train=(fold!=k)&(den>0)
            test=fold==k
            w=den[train]/den[train].mean()
            m=Ridge(alpha=10,solver='lsqr',tol=1e-7).fit(X[train],y[train],sample_weight=w)
            offsets=m.coef_[n:2*n]
            effects.loc[test,name]=offsets[opp[test]]-np.average(offsets[opp[train]],weights=w)+m.coef_[-1]*d.venue[test]
    if full:
        # Prior-year opponent-adjusted offensive and defensive team context.
        d['adj']=d.offense-effects.offense*d.offense_n
        off=d.groupby('team').adj.sum()/d.groupby('team').offense_n.sum()
        allowed=d.offense-d.offense_n*(d.team.map(off)-off.mean())
        defense=allowed.groupby(d.opp).sum()/d.groupby('opp').offense_n.sum()
        out['strength']=out.team.map(off-defense)
        out['pace']=out.team.map(d.groupby('team').offense_n.mean())
    index=pd.MultiIndex.from_frame(d[['key','team']]).get_indexer(pd.MultiIndex.from_frame(g[['key','team']]))
    assert (index>=0).all()
    for name in stats:
        den=g[name+'_n']
        exposure=den.groupby(g.id).sum()
        out[name+'_n']=exposure
        out[name+'_raw']=g[name].groupby(g.id).sum()/exposure.replace(0,np.nan)
        correction=effects[name].to_numpy()[index]*den
        out[name]=(g[name]-correction).groupby(g.id).sum()/exposure.replace(0,np.nan)
    out["usage"]=adjust_usage(g)
    return out

rows=[]; reliability=[]
for year in range(2021,2027):
    g=prepare(year)
    season=fit(g,True)
    split=g.date.astype(str)<=str(year)+'0101'
    a,b=fit(g[split]),fit(g[~split])
    for name in stats:
        # Require meaningful exposure in each period, including actual attempts.
        cutoff=dict(efg=30,two=20,three=15,ft=10,three_share=30,usage=150,turnover=35,assists=150,steals=150,oreb=50)[name]
        valid=a.index[a[name+'_n']>=cutoff].intersection(b.index[b[name+'_n']>=cutoff])
        x,z=a.loc[valid,name],b.loc[valid,name]
        var=np.mean((x-z)**2/(1/a.loc[valid,name+'_n']+1/b.loc[valid,name+'_n']))
        k=var/max(1e-6,x.cov(z))
        reliability.append([year,name,cutoff,len(valid),spearmanr(a.loc[valid,name+'_raw'],b.loc[valid,name+'_raw']).statistic,
                            spearmanr(x,z).statistic,k])
    rows.append(season.assign(year=year))
    print(year,len(season),season.strength.count(),season.pace.median(),flush=True)
pd.concat(rows).reset_index().to_csv(Path(sys.argv[1])/'season.csv.gz',index=False,float_format='%.8g',compression={'method':'gzip','mtime':0})
pd.DataFrame(reliability,columns=['year','metric','min_each','players','raw_rho','adjusted_rho','k']).to_csv(ROOT/'reliability.csv',index=False,float_format='%.8g')
