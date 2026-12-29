"""R43. No metadata in the learner, query-time gate or hyperparameter selection."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch as t, numpy as np
from torch.nn import functional as F
t.set_num_threads(1)
t.backends.cuda.matmul.allow_tf32=False
t.use_deterministic_algorithms(True)
device='cuda'
def tensor(a):return t.as_tensor(a,device=device)
def probs(a):return a.softmax(-1)
def hot(a):return F.one_hot(a.long(),6).float()
def loss(z,y):return -(z.log_softmax(-1)*y).sum(-1).mean(-1)
def fisher(w,x,y):
    d=(probs(x@w)-y).square()
    return x.square().transpose(-2,-1)@d/x.shape[-2]
def fit(kind,w,x,y,b=None,yb=None,zbuf=None,omega=None,warm=None):
    # Batched independent full-batch Adam. x and y are the new demonstrations.
    # For Joint the first tensor is supplied in balanced domain weights.
    z=x@w
    P=probs(z/2)
    a=w.clone()
    m=t.zeros_like(w);v=m.clone()
    for j in range(1,33):
        g=probs(x@a)-y
        if kind=='LwF':g=g+2*(probs((x@a)/2)-P)
        if kind=='Joint':g=g*warm
        grad=x.transpose(-1,-2)@g/x.shape[1]
        if kind in ('ER','DER++','Half','C'):
            logits=b@a
            gb=(probs(logits)-yb)
            if kind!='ER':gb=.5*gb+(logits-zbuf)/6.
            grad+=b.transpose(-1,-2)@gb/b.shape[1]
        if kind=='EWC':grad+=1000*omega*(a-w)
        m=.9*m+.1*grad
        v=.999*v+.001*grad.square()
        a=a-.001*(m/(1-.9**j))/((v/(1-.999**j)).sqrt()+1e-8)
    factor=t.ones(len(w),device=w.device)
    if kind=='Half':factor*=.5
    if kind=='C':
        # Choose the largest utility along the same DER++ step.
        t0=b@w
        obj=[]
        for c in (0.,.25,.5,.75,1.):
            q=w+c*(a-w)
            benefit=loss(z,y)-loss(x@q,y)
            damage=(loss(b@q,yb)-loss(t0,yb)).clamp_min(0.)
            drift=(b@(q-w)).square().mean((1,2))
            obj.append(benefit-damage-.1*drift)
        factor=t.stack(obj,1).argmax(1)/4.
    return w+factor[:,None,None]*(a-w),factor

def source_features(x,z,w):
    """Anonymous batch of width m, includes 7 views of each observation."""
    L=x@w
    p=probs(L/1.6)
    mean=p.mean(2)
    B,N=mean.shape[:2]
    feat=[L[:,:,0]/2.,L.mean(2)/2.,p.std(2),mean]
    # an entirely anonymous query mini-batch, no reference beyond it
    for a in (z.flatten(2),x[:,:,0,:-1]):
        a=F.normalize(a,dim=-1)
        sim=a@a.transpose(1,2)
        sim.diagonal(dim1=1,dim2=2).fill_(-10)
        v,ix=sim.topk(min(12,N-1))
        loc=mean[t.arange(B,device=device)[:,None,None],ix]
        votes=(loc*probs(v*14)[...,None]).sum(2)
        feat.extend([votes,(votes+.005).log()])
    return t.stack(feat,-1)
def calibrate(batches,w):
    # Only source validation subjects. All classes share the same coefficients.
    a=[];b=[]
    for x,z,y in batches:
        a.append(source_features(x,z,w).flatten(0,1))
        b.append(y.flatten())
    X=t.cat(a).double();Y=t.cat(b).long()
    v=t.zeros(X.size(-1),dtype=t.float64,device=device,requires_grad=True)
    opt=t.optim.LBFGS([v],max_iter=80,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        obj=F.cross_entropy(X@v,Y)+.001*(v@v)
        obj.backward()
        return obj
    opt.step(closure)
    return v.detach().float()
def posterior(feat,coeff,logits):
    return .8*probs(feat@coeff)+.2*probs(logits/1.6)
def counter(old,new,pr,allowed):
    # Hard predicted assignments with soft reference membership.
    # Enumerate all singleton or pair exclusions from active directional groups.
    b,n=old.shape
    cl=hot(old)
    cm=pr.transpose(1,2)@cl
    start=allowed&(old!=new)
    dest=hot(t.where(start,new,old))
    base=pr.transpose(1,2)@dest
    cnt=dest.sum(1); mass=pr.sum(1)
    def value(diag,pred):
        return (2*diag/(mass[:,None,:]+pred).clamp_min(1e-8)).mean(-1)*.5+diag.sum(-1)*(.5/n)
    stay=value(cm.diagonal(dim1=1,dim2=2)[:,None],cl.sum(1)[:,None])
    f=6*old+new
    G=F.one_hot(f,36).float()*start[...,None]
    size=G.sum(1)
    grp=G.transpose(1,2)@pr
    dirs=t.arange(36,device=device)
    D=hot(dirs//6)-hot(dirs%6)
    shift=size[...,None]*D
    hits=grp*D
    tri=t.triu_indices(37,37,1,device=device)
    # entry 36 means no second exclusion
    u,v=tri
    def options(q,off):
        xp=F.pad(q,(0,0,0,1))
        return off[:,None]+xp[:,u]+xp[:,v]
    diag=base.diagonal(dim1=1,dim2=2)
    score=value(options(hits,diag),options(shift,cnt))
    held=F.pad(size,(0,1),value=1)
    score.masked_fill_((held[:,u]==0)|(held[:,v]==0),-100.)
    best,idx=score.max(1)
    full=value(diag[:,None],cnt[:,None])[:,0]
    use=best>full+1e-6
    revised=t.maximum(best,full)>stay[:,0]+1e-6
    skip=use[:,None]&((f==u[idx,None])|(f==v[idx,None]))
    take=start&~skip&revised[:,None]
    two=use&revised&(v[idx]<36)
    return t.where(take,new,old),two
def decide(old,newlog,features,coeff,with_a,with_b):
    cand=newlog.argmax(2)
    if with_a:
        p=posterior(features,coeff,newlog)
        adv=p.gather(2,cand[...,None])-p.gather(2,old[...,None])
        eligible=adv[...,0]>.02
    else:
        eligible=old!=cand
        p=.5*(probs(features[...,0]*1.25)+probs(newlog/1.6))
    if with_b:
        return counter(old,cand,p,eligible)
    return t.where(eligible,cand,old),t.zeros(len(old),dtype=t.bool,device=device)

