"""Независимая сверка с SQLite и контроль состава финальных выборок."""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

def audit():
    db=next(p/'FPA_FOD_20221014.sqlite' for p in map(Path,['.','data','../../этап1','../этап1']) if (p/'FPA_FOD_20221014.sqlite').is_file())
    con=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    t=pd.read_pickle('local/test.pkl')
    ids=pd.read_sql("SELECT FOD_ID, FIRE_SIZE, substr(DISCOVERY_DATE,-4) AS year FROM Fires WHERE substr(DISCOVERY_DATE,-4) BETWEEN '2018' AND '2020'",con)
    assert ids.FOD_ID.is_unique and t.FOD_ID.is_unique
    z=t.merge(ids,on='FOD_ID',suffixes=['','_raw'],validate='one_to_one')
    assert len(z)==len(t)==len(ids)==217679
    assert (z.FIRE_SIZE==z.FIRE_SIZE_raw).all() and (z.year==z.year_raw.astype(int)).all()
    assert z.large.sum()==5595 and z.large.eq(z.FIRE_SIZE.gt(100)).all()
    print('Проверено записей по FOD_ID, году и площади:',len(t))
    # Читаем все события только в ячейках случайно выбранных запросов.
    sample=t.sample(150,random_state=42)
    cells=set(sample.grid_cell)
    keep=[]
    for p in pd.read_sql('SELECT DISCOVERY_DATE,CONT_DATE,FIRE_SIZE,LATITUDE,LONGITUDE FROM Fires',con,chunksize=100000):
        p['grid_cell']=np.floor(2*p.LATITUDE).astype(int).astype(str)+':'+np.floor(2*p.LONGITUDE).astype(int).astype(str)
        keep.append(p[p.grid_cell.isin(cells)])
    h=pd.concat(keep)
    for k in ['DISCOVERY_DATE','CONT_DATE']:
        h[k]=pd.to_datetime(h[k],format='%m/%d/%Y',errors='coerce')
    for r in sample.itertuples():
        day=r.DISCOVERY_DATE
        past=h[(h.grid_cell==r.grid_cell)&h.DISCOVERY_DATE.between(day-pd.Timedelta(days=1825),day,inclusive='left')]
        known=past[(past.CONT_DATE>=past.DISCOVERY_DATE)&(past.CONT_DATE<day-pd.Timedelta(days=30))]
        assert (len(past),len(known),int(known.FIRE_SIZE.gt(100).sum()))==(r.prior_count_1825,r.prior_known_1825,r.prior_large_1825)
        assert np.isclose(known.FIRE_SIZE.gt(100).mean(),r.prior_share_1825,equal_nan=True)
    print('История совпала с прямым подсчётом для',len(sample),'событий')
    con.close()

if __name__=='__main__':audit()
