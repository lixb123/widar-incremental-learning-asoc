"""Build the six-class linear probe inputs from original Room 1 graph checkpoints."""
import numpy as np, torch, json, hashlib
from pathlib import Path
from torch.nn import functional as F
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
idx='../il_validation/index.npz'
a=np.load(idx)
ids=a['ids'];q=torch.tensor(a['q'],device='cuda',dtype=torch.float32)
m=torch.tensor(a['masks'][:7],device='cuda',dtype=torch.float32)
assert len(np.unique(ids,axis=0))==len(ids)==12730
files=[idx]
for j in range(1,4):
    root='../csi-tgcn/results/fold%d'%j
    files.extend([root+'_graph.pt',root+'.json','../il_adaptive/z%d.npy'%j])
    ck=torch.load(files[-3],map_location='cuda',weights_only=True)
    cfg=json.load(open(files[-2]))
    z=torch.tensor(np.load(files[-1]),device='cuda')
    def linear(x,k):return F.linear(x,ck[k+'.weight'],ck[k+'.bias'])
    h=z+ck['rx']
    out=[]
    for mask in m:
        w=q*mask
        adj=ck['adj']*w[:,None,:]
        nb=(adj@h)/adj.sum(2,keepdim=True)
        mix=linear(F.gelu(linear(torch.cat((h,nb,h*nb),-1),'mix.0')),'mix.2')+h
        pool=(mix*w[:,:,None]).sum(1)/w.sum(1,keepdim=True)
        x=F.layer_norm(pool,[64],ck['clf.0.weight'],ck['clf.0.bias'])
        out.append(torch.cat((x,torch.ones_like(x[:,:1])),1))
    X=torch.stack(out,1)
    W=torch.cat([ck['clf.1.weight'][:6],ck['clf.1.bias'][:6,None]],dim=1).T
    p=(X@W).argmax(2).cpu().numpy()
    with np.load(f'../il_validation/partition{j}_1_0.npz') as part:
        assert set(ids[part['te1'],1])==set(cfg['test'])
    print(j, cfg['train'],cfg['validation'],cfg['test'],X.shape,W.shape, float((p[:,0]==ids[:,2]-1).mean()),flush=True)
    assert torch.isfinite(X).all() and not set(ids[ids[:,0]!=1,1]) & set(cfg['train']+cfg['validation']+cfg['test'])
    np.savez(f'features{j}.npz',x=X.cpu().numpy(),w=W.cpu().numpy(),ids=ids,
             **{k:cfg[k] for k in ('train','validation','test')})
json.dump({p:sha(p) for p in files},open('input_sha.json','w'),indent=2)
print('Ready',torch.cuda.get_device_name())
