from pathlib import Path
import numpy as np,pandas as pd,sqlite3
from sklearn.metrics import average_precision_score
d=pd.read_csv('local/predictions.csv.gz')
assert d.FOD_ID.nunique()==len(d)==217679
for m in ('base','lr','cat'):
    chosen=[]
    for year,g in d.groupby('year'):
        order=np.lexsort((g.FOD_ID.values,-g[m].values))
        top=g.index[order[:int(np.ceil(len(g)*.1))]]
        chosen.extend(top)
    mask=d.index.isin(chosen)
    assert np.array_equal(mask,d[m+'_hit'])
    f=d[mask].large.sum()
    s=pd.read_csv('results/scores.csv')
    r=s.query('model==@m and year=="all"').iloc[0]
    assert f==r.found and len(chosen)==21769
    assert np.isclose(r.recall,f/5595) and np.isclose(r.AP,average_precision_score(d.large,d[m]))
    print(m,f,len(chosen))
for k in ('history','known','season','year','STATE','kind'):
    z=pd.read_csv('results/'+k+'.csv')
    assert z.n.sum()==len(d) and z.large.sum()==5595 and z.found.sum()==f
print('Группы и рейтинги проверены')
