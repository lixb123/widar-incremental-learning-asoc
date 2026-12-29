"""Illustration only. Pick the first corrected trial in R2 U1 on the second arrival."""
from confirm import *
with t.no_grad():
    raw=load(1)
    I,r,u,y,S,V,Q,X,W,Z=raw
    for k in range(48):
        d=dict(np.load(f'confirm/24_1_{k:02d}.npz'))
        i=1
        ids=d['balanced'][i,3]
        saved=d['p_balanced'][i,3]
        path=saved[names2.index('All')]
        ok=np.flatnonzero((path[2]==y[ids])&(path[1]!=y[ids]))
        if len(ok):break
    a=int(ok[0])
    x=X[tensor(ids)][None];z=Z[tensor(ids)][None]
    v=tensor(d['cal'])
    hx=tensor(d['weights'][-1,i])
    nb=neighbors(x,z)
    f=source_features(x,z,W)
    init=f@v
    out={'id':I[ids[a]],'seed':seeds[k],'slot':a,'row':ids[a],'pred':saved[:,:,a],'v':v.cpu().numpy(),
         'x':x[0,a].cpu().numpy(),'z':z[0,a].cpu().numpy(),'alpha':d['alpha'][i],
         'views':(x[0,a]@W).cpu().numpy(),'init':init[0,a].cpu().numpy(),'feat':f[0,a].cpu().numpy()}
    last=init.argmax(2)
    for s in (1,2):
        D=x[:,:,0]@(hx[s]-W)
        sm=diffuse(nb,D)
        p=probs(init+sm)
        q=.8*p+.2*probs(init)
        b=p.argmax(2)
        ok=(q.gather(2,b[...,None])-q.gather(2,last[...,None]))[...,0]>.02
        new,two=counter(last,b,q,ok)
        assert np.array_equal(new[0].cpu().numpy(),path[s])
        out['flow'+str(s)]=np.array([(ok&(last==last[0,a])&(b==b[0,a])).sum().item(),(last!=new).sum().item(),int(two[0])])
        for key,g in [('delta',D),('smooth',sm),('q',q),('p',p)]:
            out[key+str(s)]=g[0,a].cpu().numpy()
        last=new
    print(seeds[k],out['id'],a,path[:,a],out['q2'],out['flow2'],out['alpha'],flush=True)
    np.savez('worked.npz',**out)

