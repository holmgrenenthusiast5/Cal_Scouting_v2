"""Rebuild and run the released training code in an isolated working copy."""
import shutil,runpy,tempfile
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as tmp:
    dest=Path(tmp)
    for name in ['outcomes','reproduce']:
        shutil.copytree(root.parent/name,dest/name)
    release=runpy.run_path(str(dest/'outcomes/forecast.py'))
    base=release['data']
    new=pd.read_csv(root/'transfer_features.csv')
    features=list(new.columns[2:])
    assert len(new)==len(base) and len(features)==10
    d=base.merge(new,on=['season','id'],validate='one_to_one')
    rot,imp=release['configs']['original_pair']
    outputs=[]
    for tag,extra in [('published',[]),('translated',features)]:
        h,stats=release['validate']((rot,imp+extra),d)
        if not extra:
            expected=pd.read_csv(root.parent/'outcomes/backtest.csv')
            assert np.allclose(expected.impact_p,h.impact_p)
        outputs.append(stats.query('target=="impact"').assign(model=tag))
    pd.concat(outputs).to_csv(root/'impact_test.csv',index=False,float_format='%.8g')
