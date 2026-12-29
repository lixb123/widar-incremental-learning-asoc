from tables import *
m=np.load(root/'second_metrics.npz')
D=pd.DataFrame(m['rows'],columns=m['columns'])
for c in D.columns[:9]:D[c]=D[c].astype(int)
D['model']=D.model.map(dict(enumerate(m['methods'])))
D['position']=np.where(D.room==1,0,np.where(D.room==D.order//10,1,2))
assert not D.duplicated(idx+['room','user']).any()
t,q=make(D)
T=t[t.cap==24];Q=q[q.cap==24]
assert len(T)==4608*36 and len(Q)==9216*36
for k in ['','seed','fold','order','mode','order mode']:
    save(stats(T,Q,k.split()+['model']),'b_'+(k.replace(' ','_') or 'summary'))
for k in ['room user','room user mode','room position','room user fold','room user position mode']:
    save(sumq(Q,k.split()+['model']).reset_index(),'b_'+k.replace(' ','_'))
for k in ['room','room order','room user']:
    by=k.split()+['model']
    save(D[D.cap==24].groupby(by)[['f0','f1','f2','a0','a1','a2']].mean().reset_index(),'b_all_'+k.replace(' ','_'))
save(stats(t[t.seed.isin(sorted(t.seed.unique())[:8])],q[q.seed.isin(sorted(q.seed.unique())[:8])],['cap','model']),'b_budget')
save(pd.DataFrame(m['rotations'],columns='cap seed fold rotation order v2 v3 d21 d22 d31 d32 alpha1 alpha2'.split()),'b_rotations')
print(pd.read_csv(root/'b_summary.csv')['model F1 Acc AF BWT drops loss tail fix harm'.split()].round(4).to_string(index=False))

