"""Independent offline scorer. One record per path, condition, person and method."""
import hashlib,json,time
import numpy as np
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
cfg=json.load(open('lock.json'))
names=cfg['names']; rec=[]; sampled=[]; trace=[]; folds=[]; audit=[]
C=np.zeros((len(names),3,3,6,6),np.int64)
def confusion(y,p):
    a=p.astype(np.int64)+6*y[:,:,None,None,:]
    h=np.prod(a.shape[:-1])
    return np.bincount((a.reshape(h,-1)+36*np.arange(h)[:,None]).ravel(),minlength=h*36).reshape(*a.shape[:-1],6,6)
def scores(M):
    tp=M.diagonal(axis1=-2,axis2=-1)
    return (200*tp/(M.sum(-2)+M.sum(-1)).clip(1)).mean(-1),100*tp.sum(-1)/M.sum((-2,-1))
for fold in [1,2,3]:
    z=np.load(f'features{fold}.npz')
    I=z['ids'];r,u,y=I[:,:3].T;y=y-1
    train=set(z['train']);dev=set(z['validation']);test=set(z['test'])
    assert not ((train&dev)|(train&test)|(dev&test))
    for cap,N in cfg['memory']:
        for idx in range(N):
            file=Path('raw')/f'{cap}_{fold}_{idx:02d}.npz'
            while not file.with_suffix('.ok').exists():time.sleep(1)
            assert file.with_suffix('.ok').read_text()==sha(file)
            d=dict(np.load(file))
            assert all(np.isfinite(v).all() for v in d.values())
            m=d['meta']; seed=cfg['seeds'][idx]
            assert set(m[:,1])=={23,32} and set(m[:,2])=={1,2,3,6} and set(m[:,3])=={3,7,8,9}
            for k,(j,O,v,t,*dem) in enumerate(m):
                h=test|{v,t}
                assert h.isdisjoint(train|dev|set(dem))
                for w in ['first','second','b1','b2']:
                    ids=d[w][k]
                    assert h.isdisjoint(set(u[ids])) and len(set(ids))==len(ids)
                    assert np.unique(y[ids],return_counts=True)[1].min()==(20 if w in ['first','second'] else cap//6)
                assert set(r[d['first'][k]])=={O//10} and set(r[d['second'][k]])=={O%10}
                assert set(r[d['b1'][k]])=={1} and set(r[d['b2'][k]])=={1,O//10}
                assert set(d['b2'][k])<=set(d['first'][k])|set(d['b1'][k])
                assert set(u[d['b1'][k]])<=train
                for design in ['balanced','skew']:
                    ids=d[design][k]
                    assert np.array_equal(u[ids],np.broadcast_to(np.r_[z['test'],v,t][:,None],ids.shape))
                    assert np.array_equal(r[ids],np.broadcast_to(np.r_[1,1,1,2,3][:,None],ids.shape))
                    assert len(set(ids.ravel()))==ids.size
                    for row in ids:
                        assert sorted(np.bincount(y[row]))==([120]*6 if design=='balanced' else [24,42,60,78,96,120])
                sampled.append([cap,seed,fold,*m[k],*d['alpha'][k]])
            assert (m[::2,[0,2,3]]==m[1::2,[0,2,3]]).all()
            assert np.array_equal(d['first'][::2],d['second'][1::2])
            assert np.array_equal(d['second'][::2],d['first'][1::2])
            for w in ['balanced','skew','b1']:assert np.array_equal(d[w][::2],d[w][1::2])
            folds.append([cap,seed,fold,*d['cal'],*d['train_ms'],*[d['ms_'+s] for s in ['balanced','small','skew','both']]])
            for a,mode in enumerate(['balanced','small','skew','both']):
                ids=d['balanced' if a<2 else 'skew']
                p=d['p_'+mode]
                assert p.min()>=0 and p.max()<6 and (p[:,:,0]==p[:,:,0,:1]).all()
                assert np.all(p[:,:,:,0]==p[:,:,:1,0])
                if a%2:assert np.array_equal(p[:,:,:8],d['p_'+('balanced' if a==1 else 'skew')][:,:,:8])
                labels=y[ids]
                cm=confusion(labels,p)
                if cap==24:
                    for room in range(3):C[:,:,room]+=cm[:,[0,1,2] if room==0 else [room+2]].sum((0,1))
                f,acc=scores(cm)
                cor=p==labels[:,:,None,None]
                assert np.max(abs(cor.mean(-1)*100-acc))<1e-9
                fix=(~cor[:,:,:,:2]&cor[:,:,:,1:]).sum(-1)
                harm=(cor[:,:,:,:2]&~cor[:,:,:,1:]).sum(-1)
                assert np.array_equal(fix-harm,np.diff(cor.sum(-1),axis=3))
                x,t,w=np.indices(f.shape[:3]).reshape(3,-1)
                data=np.column_stack([np.full(len(x),g) for g in [cap,seed,fold,a]]+[m[x,0],m[x,1],r[ids[x,t,0]],u[ids[x,t,0]],w,f[x,t,w],acc[x,t,w],fix[x,t,w],harm[x,t,w]])
                rec.append(data)
                trace.append([cap,seed,fold,a,len(ids.ravel()),d['pair_'+mode].size//8,*d['pair_'+mode].sum((0,1,2))])
    print('Fold',fold,'passed',flush=True)
np.savez_compressed('metrics.npz',rows=np.vstack(rec),rotations=sampled,cost=folds,pairs=trace,cm=C,
    methods=names,columns='cap seed fold mode rotation order room user model f0 f1 f2 a0 a1 a2 fix1 fix2 harm1 harm2'.split())
print('PASS',np.vstack(rec).shape,sha('metrics.npz'))

