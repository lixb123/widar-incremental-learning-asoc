"""Second, separately locked cohort. All causal contrasts use the same calibrated source.
The protocol is frozen before generating the new support/query permutations."""
from protocol import *
import protocol as P
P.seeds[:]=[61001+101*i for i in range(48)]
names2=['Frozen','FT','ER','DER++','Half','LwF','EWC','Joint','Confidence','A','B','AB','C','AC','BC','ABC',
        'Static','Direct','Transport','Smooth','Guard','SmoothGuard','Trust','SmoothTrust','GuardTrust','All',
        'Blend','OneFlow','Point','FrozenBlend','UpdatedViews','PointViews','HalfViews','TrustViews','ERviews','LwFviews']
def freeze():
    doc=dict(seeds=seeds,methods=names2,files={f:sha(f) for f in ['protocol.py','learner.py','lock.json','confirm.py']},
             reason='After static-calibrated control. No per-person tuning. Same recorded participants.',
             primary='All vs Static, Transport and Direct. Preserve R43 ABC vs DER++ as a separate first test.',
             definitions='Transport + smooth, guard, trust full factorial, direct heads and same-evidence controls',
             grid=grids)
    file=Path('second.json')
    if not file.exists():file.write_text(json.dumps(doc,indent=2))
    assert json.loads(file.read_text())==json.loads(json.dumps(doc))
    print('locked',sha(file),flush=True)
def restrict(raw,data):
    I,r,u,y,S,V,Q,X,W,Z=raw
    meta,i,j,b,c,_,_=data
    W=W.expand(len(i),-1,-1);w=W;ws=[w];steps=[]
    X=X[:,0];Y=hot(tensor(y))
    for s,(a,buf) in enumerate(((i,b),(j,c))):
        a=tensor(a);buf=tensor(buf)
        old=X[buf];ref=old@W
        if s:ref[:,buf.shape[1]//2:]=old[:,buf.shape[1]//2:]@w
        v,_=fit('DER++',w,X[a],Y[a],old,Y[buf],ref)
        diff=old@(v-w)
        rms=(diff-diff.mean(2,keepdim=True)).square().mean((1,2)).sqrt()
        al=(.10/rms.clamp_min(1e-8)).clamp(max=1)
        w=w+al[:,None,None]*(v-w)
        steps.append(al);ws.append(w)
    return t.stack(ws,1),t.stack(steps,1)
def neighbors(x,z):
    out=[]
    for a in (z.flatten(2),x[:,:,0,:-1]):
        a=F.normalize(a,dim=-1)
        sim=a@a.transpose(1,2)
        sim.diagonal(dim1=1,dim2=2).fill_(-10)
        v,ix=sim.topk(min(12,sim.size(-1)-1))
        out.append((ix,probs(v*14)[...,None]))
    return out
def diffuse(neigh,d):
    i=t.arange(len(d),device=device)[:,None,None]
    return .5*d+.25*sum((d[i,q]*w).sum(2) for q,w in neigh)
def changed(x,h,neigh,v):
    l=x@h[:,None]
    p=probs(l/1.6);m=p.mean(2)
    ft=[l[:,:,0]/2,l.mean(2)/2,p.std(2),m]
    ii=t.arange(len(x),device=device)[:,None,None]
    for ix,b in neigh:
        votes=(m[ii,ix]*b).sum(2)
        ft.extend([votes,(votes+.005).log()])
    return t.stack(ft,-1)@v
import inspect
exec(inspect.getsource(counter).replace('def counter(', 'def singleton(').replace(
    'tri=t.triu_indices(37,37,1,device=device)','tri=t.stack([t.arange(36,device=device),t.full((36,),36,device=device)])'))
def anonymous(x,z,w,H,v):
    p0,_=infer(x,z,w,H,v)
    neigh=neighbors(x,z);feat=source_features(x,z,w)
    init=feat@v;stat=probs(init);old=stat.argmax(2)
    hist={k:[old] for k in names2[16:]}
    hist['FrozenBlend']=[posterior(feat,v,x[:,:,0]@w).argmax(2)]*3
    hist['Direct']=[hist['FrozenBlend'][0]]
    for s in (1,2):
        views={k:changed(x,H[k][:,s],neigh,v) for k in ['DER++','Trust','Half','ER','LwF']}
        direct=x[:,:,0]@H['DER++'][:,s]
        hist['Static'].append(old)
        hist['Direct'].append(posterior(feat,v,direct).argmax(2))
        hist['Blend'].append((.8*stat+.2*probs(direct/1.6)).argmax(2))
        for key,K in [('UpdatedViews','DER++'),('HalfViews','Half'),('TrustViews','Trust'),('ERviews','ER'),('LwFviews','LwF')]:
            hist[key].append(views[K].argmax(2))
        for kind in ('DER++','Trust'):
            residual=x[:,:,0]@(H[kind][:,s]-w)
            raw=init+residual
            sm=init+diffuse(neigh,residual)
            keys=['Transport','Smooth','Guard','SmoothGuard'] if kind=='DER++' else ['Trust','SmoothTrust','GuardTrust','All']
            hist[keys[0]].append(raw.argmax(2))
            hist[keys[1]].append(sm.argmax(2))
            arms=[(keys[2],raw),(keys[3],sm)]
            if kind=='Trust':arms.extend([('Point',sm),('OneFlow',sm),('PointViews',views[kind])])
            for key,a in arms:
                last=hist[key][-1];b=a.argmax(2)
                q=.8*probs(a)+.2*stat
                ok=(q.gather(2,b[...,None])-q.gather(2,last[...,None]))[...,0]>.02
                if key.startswith('Point'):g=t.where(ok,b,last)
                else:g=(singleton if key=='OneFlow' else counter)(last,b,q,ok)[0]
                hist[key].append(g)
    more=t.stack([t.stack(hist[k],1) for k in names2[16:]],1).byte()
    return t.cat([p0,more],1)
def confirm(f,idx,cap,raw,v):
    data=streams(f,idx,cap,raw)
    meta,i,j,b,c,bal,sk=data
    I,r,u,y,S,V,Q,X,W,Z=raw
    heads,factors,cost=train(raw,data,cap)
    heads['Trust'],alpha=restrict(raw,data)
    dest=Path('confirm')/f'{cap}_{f}_{idx:02d}.npz'
    saved=dict(meta=meta,first=i,second=j,b1=b,b2=c,balanced=bal,skew=sk,alpha=alpha.cpu().numpy(),
               weights=t.stack(list(heads.values())).cpu().numpy(),cal=v.cpu().numpy())
    for name,samples in zip(modes,[bal,bal,sk,sk]):
        K,L,N=samples.shape
        m=60 if name in ('small','both') else N
        ix=tensor(samples.reshape(-1,m))
        H={k:w.repeat_interleave(L*(N//m),dim=0) for k,w in heads.items()}
        p=anonymous(X[ix],Z[ix],W,H,v)
        pred=p.reshape(K,L,N//m,len(names2),3,m).permute(0,1,3,4,2,5).reshape(K,L,len(names2),3,N)
        assert pred.max()<=5
        saved['p_'+name]=pred.cpu().numpy()
    np.savez(dest,**saved)
    dest.with_suffix('.ok').write_text(sha(dest))
if __name__=='__main__':
    freeze()
    Path('confirm').mkdir(exist_ok=True)
    for fold in (1,2,3):
        raw=load(fold);v=calibration(raw)
        for cap,N in grids:
            for idx in range(N):
                path=Path('confirm')/f'{cap}_{fold}_{idx:02d}.npz'
                if path.with_suffix('.ok').exists():
                    assert sha(path)==path.with_suffix('.ok').read_text()
                    continue
                with t.no_grad():confirm(fold,idx,cap,raw,v)
                if idx%4==3:print('done',fold,cap,idx+1,flush=True)
    print('PASS',t.cuda.max_memory_allocated())

