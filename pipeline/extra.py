"""Post-lock diagnostics. No new target tuning. Operates on saved heads, not training labels."""
from protocol import *
import inspect
text=inspect.getsource(counter)
single=text.replace('def counter(', 'def singleton(').replace('tri=t.triu_indices(37,37,1,device=device)','tri=t.stack([t.arange(36,device=device),t.full((36,),36,device=device)])')
assert single!=text and 'triu' not in single
exec(single)
def localcal(raw):
    # Match validation loss but restrict the evidence to the first four view statistics.
    I,r,u,y,S,V,Q,X,W,Z=raw
    xs=[];ys=[]
    for v in V:
        els=np.flatnonzero((r==1)&(u==v))
        i=tensor(np.random.default_rng(43).permutation(els)[:720])
        xs.append(source_features(X[i][None],Z[i][None],W)[0,:,:,:4])
        ys.append(tensor(y)[i])
    X=t.cat(xs).double();Y=t.cat(ys).long()
    v=t.zeros(4,dtype=t.float64,device=device,requires_grad=True)
    opt=t.optim.LBFGS([v],max_iter=80,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        obj=F.cross_entropy(X@v,Y)+.001*(v@v)
        obj.backward()
        return obj
    opt.step(closure)
    return v.detach().float()
arms=['Static','Direct','StaticGate','LocalA','LocalABC','One','ABC','ERgate','FTgate','LwFgate','EWCgate','HalfGate','JointGate']
def extra(x,z,w,H,v,small):
    base=x[:,:,0]@w
    old=base.argmax(2)
    ft=source_features(x,z,w)
    static=probs(ft@v)
    hist={k:[old] for k in arms}
    hist['Static']=[static.argmax(2)]*3
    hist['Direct']=[posterior(ft,v,base).argmax(2)]
    for s in [1,2]:
        for k in arms[1:]:
            key={'ERgate':'ER','FTgate':'FT','LwFgate':'LwF','EWCgate':'EWC','HalfGate':'Half','JointGate':'Joint','LocalA':'DER++'}.get(k,'C')
            logit=x[:,:,0]@H[key][:,s]
            if k=='Direct':new=posterior(ft,v,logit).argmax(2)
            elif k=='StaticGate':
                # Source-only gate with the same posterior, permitting changes to its own argmax.
                a=hist[k][-1]
                b=static.argmax(2)
                ok=static.amax(2)-static.gather(2,a[...,None])[...,0]>.02
                new=t.where(ok,b,a)
            elif k=='One':
                a=hist[k][-1];b=logit.argmax(2);p=posterior(ft,v,logit)
                ok=(p.gather(2,b[...,None])-p.gather(2,a[...,None]))[...,0]>.02
                new=singleton(a,b,p,ok)[0]
            else:
                local=k.startswith('Local')
                new=decide(hist[k][-1],logit,ft[:,:,:,:4] if local else ft,small if local else v,True,k!='LocalA')[0]
            hist[k].append(new)
    return t.stack([t.stack(hist[k],1) for k in arms],1).byte()
def records(meta,idx,names1,p,labels):
    # Offline labels used only here.
    K,L,N=labels.shape
    p=p.reshape(K,L,-1,len(names1),3,p.shape[-1]).transpose(0,1,3,4,2,5).reshape(K,L,len(names1),3,N)
    ok=p==labels[:,:,None,None]
    fix=(~ok[:,:,:,:2]&ok[:,:,:,1:]).sum(-1)
    harm=(ok[:,:,:,:2]&~ok[:,:,:,1:]).sum(-1)
    a=p.astype(np.int64)+6*labels[:,:,None,None,:]
    h=np.prod(a.shape[:-1])
    cm=np.bincount((a.reshape(h,-1)+36*np.arange(h)[:,None]).ravel(),minlength=h*36).reshape(*a.shape[:-1],6,6)
    f=(200*cm.diagonal(axis1=-2,axis2=-1)/(cm.sum(-2)+cm.sum(-1)).clip(1)).mean(-1)
    acc=100*ok.mean(-1)
    x,q,w=np.indices(f.shape[:3]).reshape(3,-1)
    data=np.column_stack([np.full(len(x),g) for g in idx]+[meta[x,0],meta[x,1],r[ids[x,q,0]],u[ids[x,q,0]],w,f[x,q,w],acc[x,q,w],fix[x,q,w],harm[x,q,w]])
    return data,p
def real_trace(x,z,w,H,v,ix,I,y):
    # U1, second stream, R2, both steps. Choose a repaired decision for the worked example after prediction.
    ft=source_features(x,z,w)
    L=x[:,:,0]@w
    a=L.argmax(-1);saved={}
    for s in [1,2]:
        logits=x[:,:,0]@H['C'][:,s]
        b=logits.argmax(-1);p=posterior(ft,v,logits)
        new,two=decide(a,logits,ft,v,True,True)
        saved.update({'logit'+str(s):logits,'post'+str(s):p,'decision'+str(s):new})
        if s==1:a=new
    j=8
    truth=tensor(y)[ix[j]]
    k=int(t.where((new[j]==truth)&(a[j]!=truth))[0][0])
    q=int(ix[j,k])
    data={name:v[j,k].cpu().numpy() for name,v in saved.items()}
    np.savez('example.npz',row=q,index=I[q],slot=k,x=x[j,k].cpu().numpy(),z=z[j,k].cpu().numpy(),views=(x[j,k]@w).cpu().numpy(),ft=ft[j,k].cpu().numpy(),v=v.cpu().numpy(),**data)
    print('Worked example',q,I[q],k,'old',a[j,k].item(),'post',p[j,k].tolist(),flush=True)
if __name__=='__main__':
    rec=[]; det=0
    for fold in (1,2,3):
        raw=load(fold);I,r,u,y,S,V,Q,X,W,Z=raw;small=localcal(raw)
        print('four coefficients',fold,small.tolist(),flush=True)
        with t.no_grad():
            for idx in range(48):
                d=dict(np.load(f'raw/24_{fold}_{idx:02d}.npz'))
                heads={k:tensor(d['weights'][j]) for j,k in enumerate(['FT','ER','DER++','Half','LwF','EWC','Joint','C'])}
                v=tensor(d['cal'])
                for a,mode in enumerate(modes):
                    ids=d['skew' if a>=2 else 'balanced']
                    K,L,N=ids.shape;m=60 if a%2 else N
                    ix=tensor(ids.reshape(-1,m))
                    H={k:h.repeat_interleave(L*(N//m),0) for k,h in heads.items()}
                    pred=extra(X[ix],Z[ix],W,H,v,small)
                    data,p=records(d['meta'],(24,seeds[idx],fold,a),arms,pred.cpu().numpy(),y[ids])
                    assert np.array_equal(p[:,:,arms.index('ABC')],d['p_'+mode][:,:,names.index('ABC')])
                    rec.append(data)
                    if idx==0:
                        rev=ix.flip(1)
                        re=extra(X[rev],Z[rev],W,H,v,small).flip(3)
                        det+=int((re!=pred).sum())
                        if fold==1 and a==0:real_trace(X[ix],Z[ix],W,H,v,ix,I,y)
                if idx%12==11:print('passed',fold,idx+1,'reversal differences',det,flush=True)
    np.savez_compressed('extra.npz',rows=np.vstack(rec),arms=arms)
    print('PASS',sha('extra.npz'))


