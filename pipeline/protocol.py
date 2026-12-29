"""Split generator and orchestration. No table of person-specific inference weights."""
from learner import *
import json,time,hashlib
from pathlib import Path
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
seeds=[51001+101*i for i in range(48)]
tasks=[(1,7),(2,8),(3,3),(6,9)]
modes=['balanced','small','skew','both']
domains={2:[1,2,3,6],3:[3,7,8,9]}
base=['Frozen','FT','ER','DER++','Half','LwF','EWC','Joint','Confidence']
names=base+['A','B','AB','C','AC','BC','ABC']
grids=[(24,48),(12,8),(48,8)]
def load(f):
    a=np.load('features%d.npz'%f)
    I=a['ids'];r,u,y=I[:,:3].T
    S=np.flatnonzero((r==1)&np.isin(u,a['train']))
    V=a['validation'];Q=a['test']
    Z=tensor(np.load('../il_adaptive/z%d.npy'%f))
    X=tensor(a['x']);W=tensor(a['w']).contiguous()
    return I,r,u,y-1,S,V,Q,X,W,Z
def streams(f,seed_i,cap,raw):
    seed=seeds[seed_i]
    I,r,u,y,S,V,Q,*_=raw
    pools={(d,v,c):np.flatnonzero((r==d)&(u==v)&(y==c)) for d in domains for v in domains[d] for c in range(6)}
    source=[S[y[S]==c] for c in range(6)]
    def sample(pool,k,rng):
        return np.concatenate([rng.permutation(c)[:k] for c in pool])
    def array(d,v):
        return [pools[d,v,c] for c in range(6)] if d>1 else [np.flatnonzero((r==d)&(u==v)&(y==c)) for c in range(6)]
    def testpool(d,v):
        rng=np.random.default_rng(seed*1000+v*10+d)
        cls=[rng.permutation(c)[:120] for c in array(d,v)]
        n=rng.permutation([120,96,78,60,42,24])
        return rng.permutation(np.concatenate(cls)),rng.permutation(np.concatenate([b[:k] for b,k in zip(cls,n)]))
    rows=[]
    for j,(v2,_) in enumerate(tasks):
        v3=tasks[(j+seed_i)%4][1]
        held={int(v2),int(v3)}|set(Q)
        qs=[(1,int(v)) for v in Q]+[(2,v2),(3,v3)]
        bal,sk=map(np.stack,zip(*(testpool(d,v) for d,v in qs)))
        assert held.isdisjoint(set(u[S])|set(V))
        demo={};who={}
        for d in [2,3]:
            rng=np.random.default_rng(901*seed+7*d+j)
            who[d]=sorted(map(int,rng.choice(sorted(set(domains[d])-held),2,False)))
            demo[d]=np.concatenate([sample(array(d,v),10,rng) for v in who[d]])
            assert len(demo[d])==120 and held.isdisjoint(u[demo[d]])
        buf=sample(source,cap//6,np.random.default_rng(137*seed+j))
        for O in (23,32):
            d1,d2=divmod(O,10)
            past=sample([demo[d1][y[demo[d1]]==c] for c in range(6)],cap//12,np.random.default_rng(23*seed+j))
            buf2=np.r_[buf.reshape(6,-1)[:,:cap//12].ravel(),past]
            assert len(buf2)==cap and held.isdisjoint(u[np.r_[buf,buf2,demo[2],demo[3]]])
            rows.append((j,O,v2,v3,*who[2],*who[3],demo[d1],demo[d2],buf,buf2,bal,sk))
    return np.array([a[:8] for a in rows]),*[np.stack([a[k] for a in rows]) for k in range(8,14)]
def calibration(raw):
    I,r,u,y,S,V,Q,X,W,Z=raw
    batches=[]
    for v in V:
        els=np.flatnonzero((r==1)&(u==v))
        i=tensor(np.random.default_rng(43).permutation(els)[:720])
        for n in (60,720):
            ix=i.reshape(-1,n)
            batches.append((X[ix],Z[ix],tensor(y)[ix]))
    return calibrate(batches,W)
def train(raw,data,cap):
    I,r,u,y,S,V,Q,X,W,Z=raw
    meta,i,j,b,c,_,_=data
    X=X[:,0];Y=hot(tensor(y))
    L=len(i);W=W.expand(L,-1,-1)
    x1,x2,b1,b2=[tensor(a) for a in [i,j,b,c]]
    s=tensor(S).expand(L,-1)
    init=fisher(W,X[s],Y[s])
    out={};alpha=[];cost={}
    for key in ['FT','ER','DER++','Half','LwF','EWC','Joint','C']:
        w=W;ws=[W];prev=init
        t.cuda.synchronize();tic=time.perf_counter()
        for stage,(a,buf) in enumerate(((x1,b1),(x2,b2))):
            raw_x=X[a];raw_y=Y[a]
            ref=X[buf]@W
            if stage:ref[:,cap//2:]=X[buf[:,cap//2:]]@w
            wt=None
            if key=='Joint':
                blocks=[s,x1]+[x2]*stage
                ix=t.cat(blocks,1);raw_x=X[ix];raw_y=Y[ix]
                wt=t.cat([t.full((1,v.size(1),1),ix.size(1)/v.size(1)/len(blocks),device=device) for v in blocks],1)
                w=W
            w,factor=fit(key,w,raw_x,raw_y,X[buf],Y[buf],ref,prev,wt)
            if key=='C':alpha.append(factor)
            if key=='EWC':prev=prev+fisher(w,raw_x,raw_y)
            ws.append(w)
        t.cuda.synchronize();cost[key]=(time.perf_counter()-tic)*1000/L
        out[key]=t.stack(ws,1)
    return out,t.stack(alpha,1),cost
def infer(x,z,w,heads,v):
    # Only feature tensors, parameter snapshots and source calibration vectors.
    n=x.size(1)
    old=(x[:,:,0]@w).argmax(2)
    feat=source_features(x,z,w)
    res={};pairs=[]
    for method in names:
        if method=='Frozen':p=t.stack([old]*3,1)
        elif method in heads and method!='C':
            p=t.stack([old]+[(x[:,:,0]@heads[method][:,s]).argmax(2) for s in [1,2]],1)
        else:
            path=heads['C' if 'C' in method and method!='Confidence' else 'DER++']
            hist=[old]
            for s in [1,2]:
                logit=x[:,:,0]@path[:,s]
                if method=='Confidence':
                    r0=probs(x[:,:,0]@path[:,s-1]).amax(2)
                    action=t.where(probs(logit).amax(2)>r0,logit.argmax(2),hist[-1])
                else:
                    action,pair=decide(hist[-1],logit,feat,v,'A' in method,'B' in method)
                    if 'B' in method:pairs.append(pair)
                hist.append(action)
            p=t.stack(hist,1)
        res[method]=p.byte()
    return t.stack(list(res.values()),1),t.stack(pairs,1)
def run(f,seed_i,cap,raw,v):
    data=streams(f,seed_i,cap,raw)
    meta,i,j,b,c,bal,sk=data
    I,r,u,y,S,V,Q,X,W,Z=raw
    heads,factors,times=train(raw,data,cap)
    dest=Path('raw')/f'{cap}_{f}_{seed_i:02d}.npz'
    saved=dict(meta=meta,first=i,second=j,b1=b,b2=c,balanced=bal,skew=sk,alpha=factors.cpu().numpy(),
               weights=t.stack(list(heads.values())).cpu().numpy(),cal=v.cpu().numpy(),
               train_ms=np.array(list(times.values())))
    for name,samples in zip(modes,[bal,bal,sk,sk]):
        K,L,N=samples.shape
        m=60 if name in ('small','both') else N
        ix=tensor(samples.reshape(-1,m))
        H={k:w.repeat_interleave(L*(N//m),dim=0) for k,w in heads.items()}
        t.cuda.synchronize();t0=time.perf_counter()
        p,pair=infer(X[ix],Z[ix],W,H,v)
        t.cuda.synchronize()
        saved['ms_'+name]=(time.perf_counter()-t0)*1000/(K*L)
        pred=p.reshape(K,L,N//m,len(names),3,m).permute(0,1,3,4,2,5).reshape(K,L,len(names),3,N)
        assert pred.max()<=5 and (pred[:,:,:,0]==pred[:,:,:1,0]).all()
        saved['p_'+name]=pred.cpu().numpy();saved['pair_'+name]=pair.reshape(K,L,N//m,8).cpu().numpy()
    np.savez(dest,**saved)
    return dest
if __name__=='__main__':
    Path('raw').mkdir(exist_ok=True)
    lock=json.load(open('lock.json'))
    assert lock['names']==names and lock['seeds']==seeds
    for k,v in lock['files'].items():assert sha(k)==v
    for f in (1,2,3):
        raw=load(f);v=calibration(raw)
        print('calibration',f,v.tolist(),flush=True)
        for cap,N in grids:
            for idx in range(N):
                start=time.perf_counter()
                path=Path('raw')/f'{cap}_{f}_{idx:02d}.npz'
                if path.exists() and path.with_suffix('.ok').exists():
                    assert sha(path)==path.with_suffix('.ok').read_text()
                    continue
                with t.no_grad():file=run(f,idx,cap,raw,v)
                file.with_suffix('.ok').write_text(sha(file))
                print(file,round(time.perf_counter()-start,3),flush=True)
    print('DONE',t.cuda.max_memory_allocated(),flush=True)

