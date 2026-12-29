"""Flow-level diagnostics and an independent stage-accuracy audit."""
from pathlib import Path
import numpy as np, json, hashlib
for folder,lock,metrics in [('raw','lock.json','metrics.npz'),('confirm','second.json','second_metrics.npz')]:
    h=json.load(open(lock));z=np.load(metrics);names=z['methods'];seeds=h['seeds']
    c=np.zeros((len(names),2,3,4,2,6,6),dtype=np.int64)
    r=z['rows'];r=r[r[:,0]==24].reshape(3,48,4,8,5,len(names),19)
    for f in range(1,4):
        I=np.load('features%d.npz'%f)['ids']
        for k in range(48):
            d=np.load('%s/24_%d_%02d.npz'%(folder,f,k))
            for j,m in enumerate(['balanced','small','skew','both']):
                ids=d['balanced' if j<2 else 'skew']
                labels=I[ids,2]-1
                p=d['p_'+m]
                ok=p==labels[:,:,None,None]
                table=r[f-1,k,j]
                assert np.max(abs(100*ok.mean(-1)-table[:,:,:,12:15]))<1e-8
                # Independent per-class F1 on a path from each split and mode.
                lhs=np.zeros_like(table[0,:,:,9:12])
                for a in range(6):
                    g=labels[0,:,None,None,:]==a
                    b=p[0]==a
                    lhs+=200*(g&b).sum(-1)/(g.sum(-1)+b.sum(-1))/6
                assert np.max(abs(lhs-table[0,:,:,9:12]))<1e-8
                for stage in (1,2):
                    rows=np.arange(8);dom=d['meta'][:,1]//10 if stage==1 else d['meta'][:,1]%10
                    person=dom+1
                    pred=p[rows,person].astype(int)
                    a=pred[:,:,stage-1];b=pred[:,:,stage]
                    y=labels[rows,person,None,:]
                    for event,q in enumerate([(a==y)&(b!=y),(a!=y)&(b==y)]):
                        ii,model,item=np.where(q)
                        np.add.at(c,(model,stage-1,dom[ii]-1,j,event,a[ii,model,item],b[ii,model,item]),1)
        print(folder,f,'passed',flush=True)
    np.savez(folder+'_flow.npz',counts=c,methods=names)
print('PASS flips')


