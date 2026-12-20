"""Графики для отчёта. Вход — локальные прогнозы и агрегированные CSV."""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

out=Path('results')
ink='#162f36'; green='#087e73'; coral='#cf4c25'; grey='#73858a'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#c6cecb',
                     'axes.spines.top':False,'axes.spines.right':False,'xtick.color':ink,'ytick.color':ink,
                     'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':13})
names={'STATE':'Штат','grid_cell':'Ячейка','sin_doy':'Сезон (sin)','cos_doy':'Сезон (cos)',
       'LATITUDE':'Широта','LONGITUDE':'Долгота','log_count_1825':'Число пожаров (лог.)',
       'no_history_1825':'Нет истории','prior_share_1825':'Доля крупных',
       'log_known_1825':'Известных исходов (лог.)','no_known_1825':'Нет исходов'}
def read(name):return pd.read_csv(out/(name+'.csv'))
def save(fig,key):
    fig.savefig(out/(key+'.png'),dpi=145,bbox_inches='tight',facecolor=fig.get_facecolor())
    plt.close(fig)
def plot_all():
    d=pd.read_pickle('local/ranked.pkl')
    scores=read('scores')
    fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
    for m,c,label in [('base',grey,'Baseline'),('lr',green,'Логистическая регрессия'),('cat',coral,'CatBoost')]:
        g=scores[(scores.model==m)&(scores.year!='all')]
        ax.plot(g.year,g.recall*100,'o-',color=c,label=label,lw=2.3)
    ax.set(title='Доля найденных крупных пожаров по годам',ylabel='Recall@Top10%, %',ylim=(0,80))
    ax.grid(axis='y',alpha=.3)
    ax.legend(ncol=3,loc='upper center',frameon=False)
    save(fig,'time')
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,k,title in zip(axs,['size_group','history'],['Итоговая площадь, акры','Пожаров за предыдущие пять лет']):
        z=read(k)
        y=np.arange(len(z))
        ax.barh(y,z.recall*100,color=green,height=.58)
        ax.set_yticks(y,z.group)
        ax.invert_yaxis()
        ax.set(title=title,xlim=(0,106),xlabel='Recall@Top10%, %')
        for i,r in z.iterrows():ax.text(r.recall*100+1,i,f'{r.recall:.1%}',va='center')
    save(fig,'slices')
    fig,ax=plt.subplots(figsize=(10.5,5.1),layout='constrained')
    us=d[d.LATITUDE.between(24,50)&d.LONGITUDE.between(-125,-66)]
    ax.scatter(us.LONGITUDE,us.LATITUDE,s=.22,color='#b5c5c6',alpha=.4,linewidth=0)
    for k,c,lab in [('TP',green,'Нашли'),('FN',coral,'Пропустили')]:
        s=us[us.kind==k]
        ax.scatter(s.LONGITUDE,s.LATITUDE,s=6,color=c,alpha=.72,linewidth=0,label=lab)
    ax.set_aspect(1.25)
    ax.set(title='Крупные пожары в континентальной части США, 2018–2020',xlabel='Долгота',ylabel='Широта')
    ax.legend(frameon=False,markerscale=3,loc='lower left')
    save(fig,'map')
    z=read('importance').pivot(index='feature',columns='model',values='mean_abs').sort_values('cat')
    fig,ax=plt.subplots(figsize=(10,5.2),layout='constrained')
    y=np.arange(len(z))
    for delta,key,c,n in [(.18,'cat',coral,'CatBoost'),(-.18,'lr',green,'Логистическая регрессия')]:
        ax.barh(y+delta,z[key],height=.33,color=c,label=n)
    ax.set_yticks(y,[names[k] for k in z.index])
    ax.set(title='Вклад признаков в прогноз двух моделей',xlabel='Среднее абсолютное значение SHAP в логитах')
    ax.legend(loc='lower right',frameon=False)
    save(fig,'global')
    a=read('shap_sample').set_index('FOD_ID')
    x=read('shap_features').set_index('FOD_ID')
    assert a.index.equals(x.index)
    fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
    cmap=LinearSegmentedColormap.from_list('fire',[green,'#bdbda9',coral])
    rng=np.random.default_rng(42)
    # По корзинам SHAP укладываем точки вертикально вокруг оси признака.
    for j,k in enumerate(z.index):
        vals=a[k].values
        order=rng.permutation(len(vals))
        bins=np.floor(vals/.06).astype(int)
        pos=np.zeros(len(vals))
        groups=pd.Series(bins[order]).groupby(bins[order]).indices
        for indices in groups.values():
            h=np.arange(len(indices))
            pos[order[indices]]=(h-(len(h)-1)/2)*min(.075,.72/len(h))
        colors=np.tile([.38,.46,.51,1.],(len(vals),1))
        if k not in ['STATE','grid_cell']:
            rank=x[k].rank(pct=True)
            colors[rank.notna()]=cmap(rank.dropna().values)
        ax.scatter(vals,j+pos,c=colors,s=5,linewidths=0,alpha=.7)
    ax.set_yticks(range(len(z)),[names[k] for k in z.index])
    ax.axvline(0,color=grey,lw=.7)
    ax.set(title='CatBoost. Зелёный соответствует низкому рангу, оранжевый — высокому',
           xlabel='Вклад SHAP в логит риска. Серым показаны категории и пропуски')
    save(fig,'swarm')
    fig,axs=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
    for ax,k in zip(axs,['log_count_1825','prior_share_1825']):
        ax.scatter(x[k],a[k],s=8,color=green,alpha=.55)
        ax.axhline(0,lw=.8,color=grey)
        ax.set(xlabel=names[k],ylabel='SHAP, логиты')
    save(fig,'dependence')
    s=read('shap')
    fig,axs=plt.subplots(1,2,figsize=(12,5.1),layout='constrained')
    for ax,case in zip(axs,['CB only','FN']):
        row=s[(s.model=='cat')&(s.case==case)].iloc[0]
        order=sorted(names,key=lambda k:-abs(row[k]))
        labels=[names[k] for k in order[:6]]+['Остальные']
        vals=[row[k] for k in order[:6]]+[sum(row[k] for k in order[6:])]
        start=row.base
        for j,v in enumerate(vals):
            ax.barh(j,v,left=start,color=coral if v>0 else green,height=.62)
            start+=v
            if j<6:ax.plot([start]*2,[j+.31,j+.69],color=grey,lw=.9)
        ax.axvline(row.base,ls=':',color=grey)
        ax.axvline(start,lw=1,color=ink)
        ax.set_yticks(range(len(labels)),labels)
        ax.invert_yaxis()
        ax.set(title=f'FOD_ID {row.FOD_ID}  ·  риск {row.score:.2%}',xlabel=f'Логит от {row.base:.2f} до {start:.2f}')
    save(fig,'waterfall')
if __name__=='__main__':plot_all()
