"""Два способа объяснения на одних и тех же записях."""
from pipeline import pd,np,cache,out,cols,cats,nums,load,CatBoostClassifier,threadpool_limits
from catboost import Pool
from lime.lime_base import LimeBase
from scipy.special import expit
from sklearn.linear_model import Ridge

def linear_shap(lr,bg,x):
    # Для линейного логита SHAP_j = beta_j * (z_j - E[z_j]).
    # Суммируем столбцы одной one-hot категории, не уплотняя матрицу.
    prep,est=lr.steps[0][1],lr.steps[1][1]
    ref=prep.transform(bg)
    z=prep.transform(x)
    w=est.coef_[0]
    means=ref.mean(axis=0).A1*w
    sizes=[len(c) for c in prep.named_transformers_['category'][-1].categories_]+[1]*len(nums)
    assert sum(sizes)==len(w)
    start=0
    values=[]
    for width in sizes:
        sl=slice(start,start+width)
        values.append(np.asarray(z[:,sl]@w[sl]).ravel()-means[sl].sum())
        start+=width
    return np.column_stack(values),float(est.intercept_[0]+means.sum())

def matching(bg,x):
    # Соседи — реальные строки. Категории сравниваем на равенство,
    # числовые признаки по квартилям train, NaN в отдельной группе.
    bins={}
    for col in nums:
        a=bg[col].dropna()
        if a.nunique()>2:
            bins[col]=np.unique(a.quantile([.25,.5,.75]).values)
    def encode(frame):
        z=frame.copy()
        for col,q in bins.items():
            z[col]=np.where(frame[col].isna(),-1,np.searchsorted(q,frame[col].to_numpy(),side='left'))
        return z
    return encode(bg),encode(x)

def explain():
    cb=CatBoostClassifier()
    cb.load_model(str(cache/'cat.cbm'))
    lr=load(cache/'lr.joblib')
    d=pd.read_pickle(cache/'ranked.pkl').set_index('FOD_ID')
    cases=pd.read_csv(out/'cases.csv').set_index('FOD_ID')
    bg=pd.read_pickle(cache/'background.pkl')[cols]
    sample=d.sample(1000,random_state=42)
    rows=pd.concat([sample,d.loc[cases.index]])
    x=rows[cols]
    pool=Pool(x,cat_features=cats,thread_count=2)
    raw=cb.get_feature_importance(pool,type='ShapValues',thread_count=2)
    a,b=linear_shap(lr,bg,x)
    values={'cat':(raw[:,:-1],raw[:,-1]),'lr':(a,np.full(len(a),b))}
    global_rows=[]
    long=[]
    for m,(v,base) in values.items():
        assert v.shape==(len(rows),len(cols))
        np.testing.assert_allclose(expit(base+v.sum(axis=1)),rows[m],atol=1e-7)
        global_rows.extend(dict(model=m,feature=k,mean_abs=z) for k,z in zip(cols,np.abs(v[:len(sample)]).mean(axis=0)))
        for j,(fid,case) in enumerate(cases.iterrows(),len(sample)):
            long.append(dict(case=case['case'],FOD_ID=fid,model=m,base=base[j],score=rows[m].iloc[j],**dict(zip(cols,v[j]))))
    pd.DataFrame(global_rows).to_csv(out/'importance.csv',index=False)
    pd.DataFrame(long).to_csv(out/'shap.csv',index=False)
    pd.DataFrame(raw[:len(sample),:-1],columns=cols,index=sample.index).to_csv(out/'shap_sample.csv')
    sample[cols].to_csv(out/'shap_features.csv')
    # Ядро LIME на евклидовом расстоянии в бинарном пространстве совпадений.
    # Каждая строка имеет те же значения для обеих объясняемых моделей.
    neighborhood,query=matching(bg,d.loc[cases.index,cols])
    scores={'cat':cb.predict_proba(bg,thread_count=2)[:,1],'lr':lr.predict_proba(bg)[:,1]}
    lime=LimeBase(lambda dist:np.exp(-.5*(dist/1.1)**2),random_state=42)
    result=[]
    for fid,case in cases.iterrows():
        same=neighborhood.eq(query.loc[fid],axis=1).to_numpy(float)
        design=np.vstack([np.ones(len(cols)),same])
        dist=np.sqrt((1-design).sum(axis=1))
        for m in ['cat','lr']:
            p=np.r_[d.at[fid,m],scores[m]]
            intercept,weights,r2,local=lime.explain_instance_with_data(
                design,np.column_stack([1-p,p]),dist,1,len(cols),feature_selection='none',
                model_regressor=Ridge(alpha=1))
            coeff=np.array([dict(weights)[i] for i in range(len(cols))])
            np.testing.assert_allclose(intercept+coeff.sum(),local[0],atol=1e-8)
            result.append(dict(case=case['case'],FOD_ID=fid,model=m,score=p[0],local=local[0],R2=r2,
                               error=abs(local[0]-p[0]),neighbors=int((dist[1:]<=1).sum()),
                               **dict(zip(cols,coeff))))
    pd.DataFrame(result).to_csv(out/'lime.csv',index=False)
    print('SHAP проверен для обеих моделей, число локальных объяснений LIME:',len(result))

if __name__=='__main__':
    with threadpool_limits(limits=2):
        explain()
