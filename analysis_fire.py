"""Итоговые таблицы и сопоставление прогнозов на одних объектах."""
from pipeline import (pd,np,cache,out,average_precision_score,roc_auc_score,brier_score_loss)

def ranked(d):
    assert d.FOD_ID.is_unique and d.year.between(2018,2020).all()
    for model in ['base','lr','cat']:
        assert d[model].between(0,1).all()
        ranks=d.sort_values(['year',model,'FOD_ID'],ascending=[True,False,True]).groupby('year').cumcount()+1
        d[model+'_rank']=ranks
        d[model+'_hit']=ranks.le((d.groupby('year').FOD_ID.transform('size')+9)//10)
        for y,g in d.groupby('year'):
            assert g[model+'_hit'].sum()==(len(g)+9)//10
    return d

def summary(g,m='cat',full=False):
    y=g.large.eq(1)
    h=g[m+'_hit']
    f=(h&y).sum()
    a={'n':len(g),'large':y.sum(),'selected':h.sum(),'found':f,'miss':y.sum()-f,
       'recall':f/y.sum() if y.sum() else np.nan,'precision':f/h.sum() if h.sum() else np.nan,
       'rate':h.mean(),'area_share':g.loc[y&h,'FIRE_SIZE'].sum()/g.loc[y,'FIRE_SIZE'].sum() if y.sum() else np.nan}
    if full:
        a.update(AP=average_precision_score(y,g[m]),AUC=roc_auc_score(y,g[m]),Brier=brier_score_loss(y,g[m]),lift=a['recall']/a['rate'])
    return a

def table(d,groups,name):
    t=pd.DataFrame([dict(group=k,**summary(g)) for k,g in groups])
    t.to_csv(out/(name+'.csv'),index=False)
    return t

def error_details(d):
    big=d[d.large.eq(1)]
    by_pair=big.groupby('pair').FIRE_SIZE.agg(['size','sum','max'])
    by_pair.to_csv(out/'area_by_pair.csv')
    cutoffs=d.groupby('year').size().to_frame('n')
    for m in ['cat','lr']:
        cutoffs[m]=d[d[m+'_hit']].groupby('year')[m].min()
    cutoffs.to_csv(out/'cutoffs.csv')
    by_state=d.assign(many=d.prior_count_1825.ge(200)).groupby('STATE').agg(many=('many','mean'),median_history=('prior_count_1825','median'),risk=('cat','mean'))
    by_state.to_csv(out/'context.csv')

def evaluate():
    d=ranked(pd.read_pickle(cache/'full.pkl'))
    error_details(d)
    scores=pd.DataFrame([dict(model=m,year=y,**summary(g,m,True)) for m in ['base','lr','cat']
                         for y,g in [('all',d),*d.groupby('year')]])
    scores.to_csv(out/'scores.csv',index=False)
    print(scores.round(4).to_string(index=False))
    d['season']=((d.DISCOVERY_DATE.dt.month%12)//3).map({0:'зима',1:'весна',2:'лето',3:'осень'})
    d['history']=pd.cut(d.prior_count_1825,[-1,0,9,49,199,np.inf],labels=['0','1–9','10–49','50–199','200+'])
    d['size_group']=pd.cut(d.FIRE_SIZE,[100,500,1000,5000,10000,np.inf],labels=['100–500','500–1000','1000–5000','5000–10000','>10000'])
    d['known']=np.where(d.no_known_1825.eq(1),'нет исходов','есть исходы')
    d['kind']=np.select([d.large.eq(1)&d.cat_hit,d.large.eq(1),d.cat_hit],['TP','FN','FP'],default='TN')
    d['pair']=np.select([d.cat_hit&d.lr_hit,d.cat_hit,d.lr_hit],['обе','только CatBoost','только LR'],default='обе пропустили')
    d['odd']=d.stat|d.forest
    for k in ['year','STATE','season','history','known','size_group','kind']:
        table(d,d.groupby(k,observed=True),k)
    big=d[d.large.eq(1)]
    pairs=table(big,big.groupby('pair'),'pairs')
    assert pairs.n.sum()==len(big)
    assert big.cat_hit.sum()-big.lr_hit.sum()==len(big[big.cat_hit&~big.lr_hit])-len(big[~big.cat_hit&big.lr_hit])
    table(d,[('все',d),('обычные',d[~d.odd]),('любой флаг',d[d.odd]),('статистика',d[d.stat]),('Isolation Forest',d[d.forest]),('оба',d[d.stat&d.forest])],'flags')
    # Воспроизводимый отбор иллюстраций. Не оцениваем частоты по этим примерам.
    miss=big[~big.cat_hit]
    cases={'TP':big[big.cat_hit&big.lr_hit].nlargest(1,'FIRE_SIZE'),
           'FP':d[d.kind.eq('FP')].nlargest(1,'cat'),
           'FN':miss.nlargest(1,'FIRE_SIZE'),
           'TN':d[d.kind.eq('TN')&~d.lr_hit].nsmallest(1,'cat'),
           'CB only':big[big.cat_hit&~big.lr_hit].nlargest(1,'FIRE_SIZE'),
           'LR only':big[~big.cat_hit&big.lr_hit].nlargest(1,'FIRE_SIZE')}
    for i,idx in enumerate(miss[miss.odd].nlargest(3,'FIRE_SIZE').index):
        cases['odd '+str(i+1)]=d.loc[[idx]]
    c=pd.concat([g.assign(case=k) for k,g in cases.items()]).drop_duplicates('FOD_ID')
    c[['case','FOD_ID','STATE','DISCOVERY_DATE','FIRE_SIZE','cat','lr','cat_rank','lr_rank','stat','forest','prior_count_1825','prior_share_1825','prior_known_1825','grid_cell','kind']].to_csv(out/'cases.csv',index=False)
    d.to_pickle(cache/'ranked.pkl')
    d[['FOD_ID','year','large','FIRE_SIZE','STATE','base','lr','cat','base_hit','lr_hit','cat_hit','stat','forest']].to_csv(cache/'predictions.csv.gz',index=False)
    return d

if __name__=='__main__':
    evaluate()
