"""Rebuild the explainable Skill Score study from the committed input snapshot."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from prepare import SKILLS, BASE


def rates(d):
    return pd.DataFrame({k:d[k]/d[k+"_den"].replace(0,np.nan) for k in SKILLS})


def percentile(reference, values):
    ordered = np.sort(reference)
    return (np.searchsorted(ordered,values,"left")+np.searchsorted(ordered,values,"right"))/(2*len(ordered))


def run():
    raw = pd.read_csv(BASE/"inputs.csv.gz")
    assert not raw.duplicated(["id","half"]).any()
    totals = raw.groupby("id")[[*SKILLS,*[k+"_den" for k in SKILLS]]].sum()
    x = rates(totals).dropna()
    meta = raw.drop_duplicates("id").set_index("id").loc[x.index]
    halves = {h:rates(d.set_index("id")) for h,d in raw.groupby("half")}
    weights, evaluations, contributions = [], [], []
    cv = GroupKFold(5)
    splits = list(cv.split(x,groups=meta.team)) + [(np.arange(len(x)),np.arange(len(x)))]
    for fold,(a,b) in enumerate(splits):
        train, test = meta.iloc[a], meta.iloc[b]
        cutoff = train.net_rapm.quantile(.75)
        for role,tr in train.groupby("role"):
            te = test[test.role==role]
            if te.empty:
                continue
            idx = tr.index
            # Reliability is estimated only on training players with attempts in both periods.
            early,late = (halves[h].reindex(idx) for h in ("early","late"))
            reliability = early.corrwith(late,method="spearman").fillna(0)
            # Fixed floor keeps noisy skills testable. Squared scale controls relative L2 penalty.
            scale = np.sqrt(reliability.clip(.05,1))
            train_p, test_p = [pd.DataFrame({k:percentile(x.loc[idx,k],x.loc[ids,k])-.5 for k in SKILLS},index=ids) for ids in (idx,te.index)]
            y = tr.net_rapm > cutoff
            model = LogisticRegression(C=1,solver="lbfgs",tol=1e-10,max_iter=1000).fit(train_p*scale,y)
            coef = model.coef_[0]*scale
            parts = test_p*coef
            pred = expit(model.intercept_[0]+parts.sum(axis=1))
            if fold < 5:
                evaluations.append(te[["name","team","role","net_rapm"]].assign(fold=fold,cutoff=cutoff,label=te.net_rapm>cutoff,score=pred,role_baseline=y.mean()))
            else:
                for k in SKILLS:
                    weights.append([role,k,reliability[k],int((early[k].notna()&late[k].notna()).sum()),coef[k],model.intercept_[0]])
                contributions.append(parts.join(te[["name","role"]]).assign(intercept=model.intercept_[0],score=pred))
    dest = BASE/"results"
    dest.mkdir(exist_ok=True)
    oof = pd.concat(evaluations).sort_index()
    assert oof.index.is_unique and set(oof.index)==set(x.index)
    oof.to_csv(dest/"heldout.csv",float_format="%.8g")
    pd.DataFrame(weights,columns=["position","skill","half_to_half_spearman","paired_players","log_odds_weight","intercept"]).to_csv(dest/"weights.csv",index=False,float_format="%.8g")
    pd.concat(contributions).sort_index().to_csv(dest/"contributions.csv",float_format="%.8g")
    for role,d in [("All",oof),*oof.groupby("role")]:
        print(role,len(d),round(roc_auc_score(d.label,d.score),3),round(roc_auc_score(d.label,d.role_baseline),3))
    print("Incomplete shooting denominators excluded:",len(totals)-len(x))


if __name__ == "__main__":
    run()
