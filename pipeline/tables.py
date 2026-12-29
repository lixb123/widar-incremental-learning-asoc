"""Aggregate evaluations, keeping people, streams and source partitions explicit."""
from pathlib import Path
import numpy as np, pandas as pd
root=Path(__file__).resolve().parents[1]/'results'
z=np.load(root/'metrics.npz')
names=list(z['methods']); seeds=np.unique(z['rows'][:,1])
d=pd.DataFrame(z['rows'],columns=z['columns'])
for c in d.columns[:9]:d[c]=d[c].astype(int)
d['model']=d.model.map(dict(enumerate(names)))
d['position']=np.where(d.room==1,0,np.where(d.room==d.order//10,1,2))
idx='cap seed fold mode rotation order model'.split()
assert not d.duplicated(idx+['room','user']).any()
def save(t,n):
    t.to_csv(root/(n+'.csv'),float_format='%.10g',index=False)
def make(d):
    a=d.groupby(idx+['position'],sort=False)[['f0','f1','f2','a0','a1','a2']].mean().unstack('position')
    t=a['f2'].mean(axis=1).to_frame('F1')
    for h,j in enumerate(['src','early','late']):
        for v in ['f0','f1','f2','a0','a1','a2']:
            t[j+'_'+v]=a[v][h]
    t['Acc']=a['a2'].mean(axis=1)
    t['BWT']=((t.src_f2-t.src_f0)+(t.early_f2-t.early_f1))/2
    t['AF']=((np.maximum(t.src_f0,t.src_f1)-t.src_f2).clip(lower=0)+(t.early_f1-t.early_f2).clip(lower=0))/2
    t['AF_signed']=((np.maximum(t.src_f0,t.src_f1)-t.src_f2)+(t.early_f1-t.early_f2))/2
    t['online']=(t.src_f0+(t.src_f1+t.early_f1)/2+t.F1)/3
    t=t.reset_index()
    q=d[d.room!=1].copy()
    q['start']=np.where(q.position==1,q.f0,q.f1)
    q['post']=np.where(q.position==1,q.f1,q.f2)
    q['delta']=q.post-q.start
    for v in ['fix','harm']:q[v]=np.where(q.position==1,q[v+'1'],q[v+'2'])
    q['loss']=(-q.delta).clip(lower=0)
    q['drop']=q.delta < -1e-9
    q['obs']=np.where(q['mode']<2,720,420)
    return t,q
def tail(s):
    n=(len(s)+9)//10
    return np.partition(s.values,-n)[-n:].mean()
def sumq(q,by):
    x=q.groupby(by,sort=False)
    u=x[['start','post','delta','loss']].mean()
    u['tail']=x.loss.agg(tail)
    u['drops']=x['drop'].sum();u['n']=x.size()
    u['pct']=100*u.drops/u.n
    u[['fix','harm','obs']]=x[['fix','harm','obs']].sum()
    return u
def stats(t,q,by):
    v=t.groupby(by,sort=False)
    u=v[list(t.columns[len(idx):])].mean()
    u['endpoints']=v.size()
    return u.join(sumq(q,by)).reset_index()
if __name__=='__main__':
    t,q=make(d)
    T=t[t.cap==24];Q=q[q.cap==24]
    assert len(T)==4608*16 and len(Q)==9216*16
    for k in ['','seed','fold','order','mode','order mode']:
        u=stats(T,Q,k.split()+['model'])
        save(u,k.replace(' ','_') or 'summary')
    for k in ['room user','room user mode','room position','room user fold','room user position mode']:
        save(sumq(Q,k.split()+['model']).reset_index(),k.replace(' ','_'))
    for k in ['room','room order','room user']:
        by=k.split()+['model']
        save(d[d.cap==24].groupby(by)[['f0','f1','f2','a0','a1','a2']].mean().reset_index(),'all_'+k.replace(' ','_'))
    save(stats(t[t.seed.isin(seeds[:8])],q[q.seed.isin(seeds[:8])],['cap','model']),'budget')
    a=pd.read_csv(root/'seed.csv')
    wins=[]
    for k in names:
        u=a[a.model==k].set_index('seed')
        for ref in ['Frozen','ER','DER++','Half','LwF','EWC','Joint','C','A','AC','ABC']:
            v=a[a.model==ref].set_index('seed')
            w=(u[['F1','Acc','BWT','AF','drops','loss','tail']]-v[['F1','Acc','BWT','AF','drops','loss','tail']])*np.array([1,1,1,-1,-1,-1,-1])
            x={'model':k,'ref':ref,'all5':(w[['F1','Acc','drops','loss','tail']]>1e-9).all(axis=1).sum()}
            for c in w:
                x[c+'_win']=(w[c]>1e-9).sum()
                x[c+'_avg']=w[c].mean(); x[c+'_min']=w[c].min();x[c+'_max']=w[c].max()
            wins.append(x)
    save(pd.DataFrame(wins),'wins')
    save(pd.DataFrame(z['rotations'],columns='cap seed fold rotation order v2 v3 d21 d22 d31 d32 alpha1 alpha2'.split()),'rotations')
    save(pd.DataFrame(z['pairs'],columns='cap seed fold mode observations blocks B1 B2 AB1 AB2 BC1 BC2 ABC1 ABC2'.split()),'pairs')
    save(pd.DataFrame(z['cost'],columns='cap seed fold v0 v1 v2 v3 v4 v5 v6 v7 FT ER DER++ Half LwF EWC Joint C balanced small skew both'.split()),'cost')
    print(pd.read_csv(root/'summary.csv')['model F1 Acc AF BWT drops loss tail fix harm'.split()].round(4).to_string(index=False))

