from confirm import *
from time import perf_counter
import csv
@t.no_grad()
def run():
    raw=load(1);I,r,u,y,S,V,Q,X,W,Z=raw
    d=dict(np.load('confirm/24_1_00.npz'))
    heads={k:tensor(d['weights'][j]) for j,k in enumerate(['FT','ER','DER++','Half','LwF','EWC','Joint','C','Trust'])}
    v=tensor(d['cal'])
    with open('benchmark.csv','w') as handle:
        file=csv.writer(handle);file.writerow(['m','method','median_ms','q90_ms'])
        for n in [60,420,720]:
            ix=tensor(d['balanced'][1,3,:n]);x=X[ix][None];z=Z[ix][None]
            ht={k:h[1:2] for k,h in heads.items()}
            def run1(k):
                if k=='DER++':return (x[:,:,0]@ht[k][:,2]).argmax(-1)
                ft=source_features(x,z,W)
                if k=='ABC':
                    last=(x[:,:,0]@W).argmax(2)
                    for s in [1,2]:last=decide(last,x[:,:,0]@ht['C'][:,s],ft,v,True,True)[0]
                    return last
                init=ft@v;pi=probs(init)
                if k=='Static':return pi.argmax(-1)
                nb=neighbors(x,z)
                if k=='UpdatedViews':return changed(x,ht['DER++'][:,2],nb,v).argmax(-1)
                old=pi.argmax(2)
                for s in (1,2):
                    diff=x[:,:,0]@(ht['Trust'][:,s]-W)
                    a=init+diffuse(nb,diff)
                    q=.8*probs(a)+.2*pi
                    b=a.argmax(2)
                    ok=(q.gather(2,b[...,None])-q.gather(2,old[...,None]))[...,0]>.02
                    old=counter(old,b,q,ok)[0]
                return old
            for k in ['DER++','Static','ABC','All','UpdatedViews']:
                ts=[]
                for i in range(55):
                    t.cuda.synchronize();tic=perf_counter()
                    h=run1(k)
                    t.cuda.synchronize();ts.append((perf_counter()-tic)*1000)
                file.writerow([n,k,*np.quantile(ts[5:],[.5,.9])])
                if n==720:assert (h[0].cpu().numpy()==d['p_balanced'][1,3,names2.index(k),2]).all()
    pp=anonymous(x,z,W,ht,v)
    assert np.array_equal(pp[0].cpu().numpy(),d['p_balanced'][1,3])
    ft=source_features(x,z,W)
    nb=neighbors(x,z)
    val=ft@v
    old=val.argmax(2)
    ch=(x[:,:,0]@ht['Trust'][:,2]).argmax(2)
    truth=tensor(y)[ix]
    st=pp[0,names2.index('All')]
    def first(ok):
        if ok.any():return int(t.where(ok)[0][0])
    a=first((st[2]==truth)&(st[1]!=truth))
    if a is None:a=first((st[2]!=st[1]))
    if a is None:a=first((st[2]==truth)&(ch[0]!=st[2]))
    print('Example',a,I[int(ix[a])],st[:,a].tolist(),int(ch[0,a]))
    out={'index':I[int(ix[a])],'row':int(ix[a]),'slot':a,'ft':ft[0,a].cpu().numpy(),'cal':v.cpu().numpy(),
        'pred':pp[0,:,:,a].cpu().numpy(),'x':x[0,a].cpu().numpy(),'z':z[0,a].cpu().numpy(),
        'views':(x[0,a]@W).cpu().numpy(),'init':val[0,a].cpu().numpy(),'alpha':d['alpha'][1]}
    for s in (1,2):
        D=x[:,:,0]@(ht['Trust'][:,s]-W)
        for k,g in [('delta',D),('smooth',diffuse(nb,D)),('q',.8*probs(val+diffuse(nb,D))+.2*probs(val))]:
            out[k+str(s)]=g[0,a].cpu().numpy()
    np.savez('trial.npz',**out)
    print('PASS')
run()

