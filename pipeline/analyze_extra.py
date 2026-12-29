from tables import *
e=np.load(root/'extra.npz')
extra=pd.DataFrame(e['rows'],columns=z['columns'])
for c in extra.columns[:9]:extra[c]=extra[c].astype(int)
extra['model']=extra.model.map(dict(enumerate(e['arms'])))
extra['position']=np.where(extra.room==1,0,np.where(extra.room==extra.order//10,1,2))
check=d[(d.cap==24)&(d.model=='ABC')]
pd.testing.assert_frame_equal(check.reset_index(drop=True),extra[extra.model=='ABC'].reset_index(drop=True),atol=1e-8)
t,q=make(extra)
for k in ['','mode','seed','fold']:
    save(stats(t,q,k.split()+['model']),'additional'+('_'+k if k else ''))
print(pd.read_csv(root/'additional.csv')['model F1 Acc AF BWT drops loss tail fix harm'.split()].round(4).to_string(index=False))

