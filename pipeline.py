"""Финальный расчёт FPA-FOD. Запуск из корня проекта."""
import gc
import os
from catboost import CatBoostClassifier
from joblib import dump, load
from threadpoolctl import threadpool_limits
from sklearn.metrics import brier_score_loss, roc_auc_score
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


out = Path("results")
cache = Path("local")
out.mkdir(exist_ok=True)
cache.mkdir(exist_ok=True)
sh_windows = (365, 1095, 1825)
sh_cell_size = 0.5
sh_folds = [(2011, 2013), (2013, 2015), (2015, 2017)]
sh_train_start = pd.Timestamp('1997-01-01')
sh_lag_30 = 30
sh_lag_90 = 90
sh_strict_false = False
sh_strict_true = True
sh_missing_label_delay = 365
sh_train_label_lag = 30
sh_grid_all_settings = False

def sh_as_days(s):
    return s.to_numpy(dtype='datetime64[D]').astype('int64')

def sh_counts_in_intervals(query, starts, ends):
    """Количество закрытых интервалов [start, end], содержащих каждый query."""
    ok = starts <= ends
    return (np.searchsorted(np.sort(starts[ok]), query, side='right') -
            np.searchsorted(np.sort(ends[ok]), query, side='left'))

def sh_cell_history(days, cont, valid, large, window, lag):
    count = (np.searchsorted(days, days, side='left') -
             np.searchsorted(days, days-window, side='left'))
    starts = cont[valid] + lag + 1
    ends = days[valid] + window
    known = sh_counts_in_intervals(days, starts, ends)
    is_large = large[valid].astype(bool)
    big = sh_counts_in_intervals(days, starts[is_large], ends[is_large])
    assert np.all((big <= known) & (known <= count))
    return count, known, big

def sh_test_history():
    d = np.array([0, 0, 2, 4, 5, 7, 9])
    c = np.array([1, 10, 2, 4, 5, 7, 9])
    v = np.array([True, True, False, True, True, True, True])
    y = np.array([1, 1, 1, 0, 1, 0, 1])
    for w in [1, 5, 10]:
        for lag in [0, 2]:
            result = sh_cell_history(d, c, v, y, w, lag)
            brute = [[], [], []]
            for t in d:
                past = (d >= t-w) & (d < t)
                known = past & v & (c+lag < t)
                for arr, mask in zip(brute, [past, known, known & (y == 1)]):
                    arr.append(mask.sum())
            for actual, expected in zip(result, brute):
                np.testing.assert_array_equal(actual, expected)
    print('Проверки временных границ пройдены.')
sh_test_history()
def sh_add_history(frame, windows=sh_windows, lag=sh_lag_30):
    geo = frame.loc[frame.LATITUDE.notna() & frame.LONGITUDE.notna(),
                    ['LATITUDE','LONGITUDE','DISCOVERY_DATE','CONT_DATE','valid_cont','large']].copy()
    geo['lat_cell'] = np.floor(geo.LATITUDE / sh_cell_size).astype('int32')
    geo['lon_cell'] = np.floor(geo.LONGITUDE / sh_cell_size).astype('int32')
    geo = geo.sort_values(['lat_cell','lon_cell','DISCOVERY_DATE'])
    days = sh_as_days(geo.DISCOVERY_DATE)
    cont = sh_as_days(geo.CONT_DATE)
    valid = geo.valid_cont.to_numpy(bool)
    large = geo.large.to_numpy('int8')
    groups = geo.groupby(['lat_cell','lon_cell'], sort=False).indices.values()
    for w in windows:
        arrays = np.empty((3, len(geo)), dtype='int32')
        for idx in groups:
            arrays[:, idx] = sh_cell_history(days[idx], cont[idx], valid[idx], large[idx], w, lag)
        count, known, big = arrays
        share = np.divide(big, known, out=np.full(len(geo), np.nan, dtype='float32'), where=known>0)
        data = {f'prior_count_{w}': count, f'prior_known_{w}': known,
                f'prior_large_{w}': big, f'prior_share_{w}': share,
                f'log_count_{w}': np.log1p(count).astype('float32'),
                f'log_known_{w}': np.log1p(known).astype('float32'),
                f'no_history_{w}': (count == 0).astype('float32'),
                f'no_known_{w}': (known == 0).astype('float32')}
        for name, values in data.items():
            frame[name] = pd.Series(values, index=geo.index, dtype='float32').reindex(frame.index)
    frame['grid_cell'] = (geo.lat_cell.astype(str) + ':' + geo.lon_cell.astype(str)).reindex(frame.index).fillna('unknown')
    return frame


def sh_ranking(rows):
    annual = []
    for year, g in rows.groupby('year', sort=True):
        k = (len(g)+9)//10
        top = g.sort_values(['score','FOD_ID'], ascending=[False,True]).head(k)
        p = int(g.large.sum())
        annual.append(dict(year=year, n=len(g), positives=p, selected=k,
                           found=int(top.large.sum()), expected=p*k/len(g),
                           AP=average_precision_score(g.large,g.score) if p else np.nan))
    yearly = pd.DataFrame(annual).set_index('year')
    total = yearly[['n','positives','selected','found','expected']].sum().to_frame().T
    total['AP'] = average_precision_score(rows.large, rows.score) if rows.large.any() else np.nan
    total['ROC_AUC'] = roc_auc_score(rows.large, rows.score) if rows.large.nunique()==2 else np.nan
    total['Brier'] = brier_score_loss(rows.large, rows.score)
    for t in [yearly,total]:
        t['recall@top10%'] = t.found/t.positives.replace(0,np.nan)
        t['precision@top10%'] = t.found/t.selected
        t['random_recall'] = t.expected/t.positives.replace(0,np.nan)
        t['lift'] = t.found/t.expected.replace(0,np.nan)
        t['share'] = t.positives/t.n
        for col in ['n','positives','selected','found']: t[col] = t[col].astype(int)
    return yearly,total


def sh_split_masks(frame, end, last, strict):
    cutoff = pd.Timestamp(f'{end+1}-01-01')
    available = frame.valid_cont & (frame.CONT_DATE + pd.Timedelta(days=sh_train_label_lag) < cutoff)
    if not strict:
        available |= ~frame.valid_cont & (frame.DISCOVERY_DATE + pd.Timedelta(days=sh_missing_label_delay) < cutoff)
    train = frame.DISCOVERY_DATE.ge(sh_train_start) & frame.year.le(end) & available
    val = frame.year.between(end+1,last)
    return train,val

sh_season = ['sin_doy','cos_doy']
sh_coords = ['LATITUDE','LONGITUDE']
def sh_count_cols(windows): return [f'{p}_{w}' for w in windows for p in ['log_count','no_history']]
def sh_share_cols(windows): return [f'{p}_{w}' for w in windows for p in ['prior_share','log_known','no_known']]
def sh_hist_cols(windows): return sh_count_cols(windows)+sh_share_cols(windows)
def sh_make_model(num,cat,solver):
    prep = ColumnTransformer([
        ('category',make_pipeline(SimpleImputer(strategy='constant',fill_value='unknown'),OneHotEncoder(handle_unknown='ignore')),cat),
        ('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num)
    ],sparse_threshold=1.0)
    return Pipeline([('features',prep),('model',LogisticRegression(C=1,max_iter=200 if solver=='newton-cholesky' else 500,solver=solver))])

from sklearn.ensemble import IsolationForest

def state_deviations(train, valid):
    by_state = train.groupby('STATE', observed=True)[num]
    center = by_state.median()
    spread = by_state.quantile(.75) - by_state.quantile(.25)
    global_center = train[num].median()
    global_spread = train[num].quantile(.75) - train[num].quantile(.25)
    spread = spread.where(spread > 0).fillna(global_spread)

    def transform(frame):
        centers = center.reindex(frame.STATE).fillna(global_center).to_numpy()
        scales = spread.reindex(frame.STATE).fillna(global_spread).to_numpy()
        values = (frame[num].to_numpy() - centers) / scales
        return np.nan_to_num(values, nan=0).astype('float32')

    return transform(train), transform(valid)


def anomaly_scores(train_z, valid_z):
    yield 'Статистика', np.abs(train_z).max(axis=1), np.abs(valid_z).max(axis=1)
    forest = IsolationForest(n_estimators=64, max_samples=512, random_state=42, n_jobs=1)
    forest.fit(train_z)
    yield 'Isolation Forest', -forest.score_samples(train_z), -forest.score_samples(valid_z)


def sh_anomaly_flags(train_frame, valid_frame):
    train_z, valid_z = state_deviations(train_frame, valid_frame)
    for method, train_score, valid_score in anomaly_scores(train_z, valid_z):
        threshold = np.quantile(train_score, .99)
        yield method, train_score >= threshold, valid_score >= threshold, threshold


num = ['LATITUDE','LONGITUDE','sin_doy','cos_doy']
cats = ['STATE','grid_cell']
nums = sh_season + sh_coords + sh_hist_cols((1825,))
cols = cats + nums
params = dict(iterations=900, depth=9, learning_rate=.03, l2_leaf_reg=15,
              random_strength=1, random_seed=42, thread_count=2, loss_function='Logloss',
              eval_metric='AUC', allow_writing_files=False, verbose=50)

def prepare():
    filename = 'FPA_FOD_20221014.sqlite'
    db = next((p/filename for p in map(Path,['.','data','../../этап1','../этап1']) if (p/filename).is_file()),None)
    if db is None:
        raise FileNotFoundError('Положите SQLite в data/')
    con=sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True)
    pieces=[]
    for p in pd.read_sql('SELECT FOD_ID,STATE,DISCOVERY_DATE,CONT_DATE,LATITUDE,LONGITUDE,FIRE_SIZE FROM Fires',con,chunksize=100000):
        for col in ['DISCOVERY_DATE','CONT_DATE']:
            p[col]=pd.to_datetime(p[col],format='%m/%d/%Y',errors='coerce')
        p['STATE']=p.STATE.str.strip().astype(object)
        pieces.append(p)
    con.close()
    df=pd.concat(pieces,ignore_index=True)
    del pieces
    assert len(df)==2303566 and df.FOD_ID.is_unique and df.DISCOVERY_DATE.notna().all()
    assert df.FIRE_SIZE.gt(0).all() and df.STATE.notna().all()
    assert df.LATITUDE.between(-90,90).all() and df.LONGITUDE.between(-180,180).all()
    df['year']=df.DISCOVERY_DATE.dt.year
    df['large']=df.FIRE_SIZE.gt(100).astype('int8')
    df['valid_cont']=df.CONT_DATE.ge(df.DISCOVERY_DATE)
    phase=2*np.pi*(df.DISCOVERY_DATE.dt.dayofyear-1)/(365+df.DISCOVERY_DATE.dt.is_leap_year.astype(int))
    df['sin_doy'],df['cos_doy']=np.sin(phase),np.cos(phase)
    print('Загружено',len(df),flush=True)
    df=sh_add_history(df,windows=(1825,),lag=30)
    df['grid_cell']=df.grid_cell.astype(object)
    tr,te=sh_split_masks(df,2017,2020,False)
    assert not (tr&te).any() and df.loc[tr,'year'].max()<2018
    assert df.loc[te,'year'].min()==2018
    print('Train, test:',tr.sum(),te.sum(),flush=True)
    return df,tr,te

def fit():
    df,tr,te=prepare()
    train,test=df.loc[tr].copy(),df.loc[te].copy()
    test.to_pickle(cache/'test.pkl')
    train[cols].sample(10000,random_state=42).to_pickle(cache/'background.pkl')
    X=train[cols]
    cb=CatBoostClassifier(**params)
    cb.fit(X,train.large,cat_features=cats)
    cb.save_model(str(cache/'cat.cbm'))
    test['cat']=cb.predict_proba(test[cols],thread_count=2)[:,1]
    test.to_pickle(cache/'cat.pkl')
    del X,cb
    gc.collect()
    with threadpool_limits(limits=2):
        lr=sh_make_model(nums,cats,'lbfgs')
        lr.fit(train[cols],train.large)
        print('Итераций LR',lr[-1].n_iter_,flush=True)
        assert lr[-1].n_iter_.max()<500
        test['lr']=lr.predict_proba(test[cols])[:,1]
        dump(lr,cache/'lr.joblib')
        base=sh_make_model(num,['STATE'],'newton-cholesky')
        base_cols=['STATE']+num
        old=df.year.le(2017)
        base.fit(df.loc[old,base_cols],df.loc[old,'large'])
        test['base']=base.predict_proba(test[base_cols])[:,1]
    test.to_pickle(cache/'pred.pkl')
    for key,method in zip(['stat','forest'],sh_anomaly_flags(train,test)):
        name,_,flag,threshold=method
        print(name,threshold,flag.sum(),flush=True)
        test[key]=flag
    test.to_pickle(cache/'full.pkl')
    pd.DataFrame([{'train':int(tr.sum()),'baseline_train':int(old.sum()),'test':int(te.sum()),
                   'train_large':int(train.large.sum()),'train_start':train.DISCOVERY_DATE.min(),
                   'train_end':train.DISCOVERY_DATE.max(),'lr_iterations':int(lr[-1].n_iter_.max())}]).to_csv(out/'split.csv',index=False)

if __name__=='__main__':
    fit()
