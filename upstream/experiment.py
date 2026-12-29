"""Three subject-held-out folds on 20181130 Room 1; run from the project directory."""
import csv
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ROOT = Path('results')
SEED = 20261123
TEST = [[5,12,15], [10,13,16], [11,14,17]]
VALID = [[13,17], [11,15], [5,16]]
RX = [[.455,-.455],[1.365,-.455],[2,0],[-.455,.455],[-.455,1.365],[0,2]]
COMBOS = [c for n in (1,3,5,6) for c in combinations(range(6), n)]
MASKS = torch.tensor([[i in c for i in range(6)] for c in COMBOS], dtype=torch.float32, device=DEVICE)
SIZES = torch.tensor([len(c) for c in COMBOS], device=DEVICE)
NAMES = [''.join(str(i+1) for i in c) for c in COMBOS]

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(38,48,5,padding=2),nn.BatchNorm1d(48),nn.GELU(),
                                 nn.MaxPool1d(2),nn.Conv1d(48,64,3,padding=1),nn.BatchNorm1d(64),
                                 nn.GELU(),nn.AdaptiveAvgPool1d(4),nn.Flatten(),
                                 nn.Linear(256,64),nn.LayerNorm(64),nn.GELU())
        self.clf = nn.Linear(64,9)

    def forward(self,x):
        b = x.shape[0]
        return self.net(x.float().reshape(-1,32,38).transpose(1,2)).reshape(b,6,64)

class Fusion(nn.Module):
    def __init__(self, method, param):
        super().__init__()
        self.method = method
        self.power = param if method == 'quality' else (0 if method == 'mean' else 1)
        self.rx = nn.Parameter(torch.zeros(6,64))
        self.mix = nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,64))
        self.clf = nn.Sequential(nn.LayerNorm(64),nn.Linear(64,9))
        xy = torch.tensor(RX)
        if method == 'shuffled':
            xy = xy[[2,4,0,5,3,1]]
        adj = torch.exp(-torch.cdist(xy,xy).square() / (2 * max(.1,param)**2))
        adj.fill_diagonal_(0)
        self.register_buffer('adj',adj)

    def forward(self,z,q,m):
        h = z+self.rx
        if self.method in ('graph','shuffled'):
            w = self.adj[None,:,:] * m[:,None,:]
            degree = w.sum(-1,keepdim=True)
            neighbor = torch.where(degree>0, (w @ h)/degree.clamp_min(1e-12), h)
        else:
            neighbor = h
        h = h + self.mix(torch.cat([h,neighbor,h * neighbor],-1))
        w = m * q.pow(self.power)
        return self.clf((h*w.unsqueeze(-1)).sum(1)/w.sum(1,keepdim=True))

def schedule(n,epoch,seed,batch):
    # Exactly the same batches and missing masks reach all heads in a fold.
    g = np.random.default_rng(seed + epoch)
    idx = g.permutation(n)
    sizes = g.choice([1,3,5,6], n)
    rank = g.random((n,6)).argsort(1)
    masks = torch.tensor(rank < sizes[:,None],dtype=torch.float32,device=DEVICE)
    indices = torch.as_tensor(idx,device=DEVICE)
    return zip(indices.split(batch),masks.split(batch))

def train_encoder(x,y,tr,va,fold):
    seed = SEED+fold
    torch.manual_seed(seed)
    model = Encoder().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(),lr=.0015)
    best = float('inf')
    history = []
    for e in range(1,25):
        model.train()
        for idx,m in schedule(len(tr),e,seed,96):
            idx = tr[idx]
            opt.zero_grad(set_to_none=True)
            z = model(x[idx])
            logits = model.clf(z)
            pooled = (logits*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True)
            loss = .65*F.cross_entropy(pooled,y[idx]) + .35*F.cross_entropy(logits.flatten(0,1),y[idx].repeat_interleave(6))
            loss.backward()
            opt.step()
        if e % 2 == 0:
            model.eval()
            with torch.no_grad():
                l = torch.cat([model.clf(model(x[i])) for i in va.split(96)])
                score = (.65*F.cross_entropy(l.mean(1),y[va])+
                         .35*F.cross_entropy(l.flatten(0,1),y[va].repeat_interleave(6))).item()
            history.append([e,score])
            if score < best:
                best = score
                state = deepcopy(model.state_dict())
    model.load_state_dict(state)
    model.eval()
    torch.save(state,ROOT/f'fold{fold}_encoder.pt')
    with torch.no_grad():
        z = torch.cat([model(v) for v in x.split(96)])
    return z,history

@torch.no_grad()
def predict(model,z,q):
    model.eval()
    # Shape [mask, trial]. Chunk over trials for bounded GPU memory.
    rows = []
    for zz,qq in zip(z.split(64),q.split(64)):
        b = len(zz)
        n = len(MASKS)
        logits = model(zz.repeat(n,1,1),qq.repeat(n,1),MASKS.repeat_interleave(b,0))
        rows.append(logits.argmax(-1).view(n,b))
    return torch.cat(rows,1)

def val_score(pred, y, subjects):
    # Equal weight for people and for the three primary receiver-count conditions.
    scores = []
    offsets = torch.arange(len(MASKS), device=DEVICE)[:,None] * 81
    for s in subjects.unique():
        use = subjects == s
        bins = offsets + 9*y[use] + pred[:,use]
        cm = torch.bincount(bins.flatten(), minlength=81*len(MASKS)).reshape(-1,9,9)
        f1 = (2 * cm.diagonal(dim1=1,dim2=2) / (cm.sum(1)+cm.sum(2)).clamp_min(1)).mean(1)
        scores.append(torch.stack([f1[SIZES==n].mean() for n in (3,5,6)]).mean())
    return torch.stack(scores).mean().item()

def train_head(method,params,z,q,y,subjects,tr,va,fold):
    seed = SEED+fold
    best = -1
    history = []
    zt,qt,yt = z[tr],q[tr],y[tr]
    zv,qv,yv,sv = z[va],q[va],y[va],subjects[va]
    for param in params:
        torch.manual_seed(seed)
        model = Fusion(method,param).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(),lr=.001)
        for e in range(1,17):
            model.train()
            for idx,m in schedule(len(tr),e,seed,192):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(zt[idx],qt[idx],m),yt[idx])
                loss.backward()
                opt.step()
            if e in (4,8,12,16):
                score = val_score(predict(model,zv,qv),yv,sv)
                history.append([param,e,score])
                if score > best:
                    best = score
                    choice = [param,e,score]
                    state = deepcopy(model.state_dict())
    selected = Fusion(method,choice[0]).to(DEVICE)
    selected.load_state_dict(state)
    torch.save(state,ROOT/f'fold{fold}_{method}.pt')
    return selected,choice,history

def main():
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    inputs = []
    for p in sorted(Path('features').glob('user*.npz')):
        with np.load(p) as f:
            inputs.append(tuple(f[k] for k in ['x','q','ids']))
    x,q,ids = [torch.from_numpy(np.concatenate(col)).to(DEVICE) for col in zip(*inputs)]
    del inputs
    users,y = ids[:,0],ids[:,1]-1
    assert len(set(map(tuple,ids.cpu().tolist()))) == len(ids)
    assert sorted(users.unique().tolist()) == sorted(sum(TEST,[]))
    for fold,(test,val) in enumerate(zip(TEST,VALID),1):
        train = sorted(set(sum(TEST,[]))-set(test)-set(val))
        print(f'fold {fold} train {train}, validation {val}, test {test} on {DEVICE}', flush=True)
        tr,va,te = [torch.where(torch.isin(users,torch.tensor(a,device=DEVICE)))[0] for a in (train,val,test)]
        assert len(tr)+len(va)+len(te) == len(ids)
        z,enc_hist = train_encoder(x,y,tr,va,fold)
        log = dict(train=train,validation=val,test=test,encoder_val_loss=enc_hist,seed=SEED+fold,heads={})
        methods = {'mean':[1.], 'quality':[.5,1.], 'quality_fixed':[1.], 'graph':[.8,1.6], 'shuffled':[.8,1.6]}
        vp,tp = {},{}
        for method,params in methods.items():
            model,choice,history = train_head(method,params,z,q,y,users,tr,va,fold)
            log['heads'][method] = dict(selected=choice,validation_history=history)
            vp[method] = predict(model,z[va],q[va]).cpu().numpy().astype('uint8')
            tp[method] = predict(model,z[te],q[te]).cpu().numpy().astype('uint8')
            print(f'fold {fold} {method} locked {choice}',flush=True)
        for part,idx,outputs in [('validation',va,vp),('test',te,tp)]:
            np.savez_compressed(ROOT/f'fold{fold}_{part}.npz', ids=ids[idx].cpu().numpy(), masks=NAMES, **outputs)
        (ROOT/f'fold{fold}.json').write_text(json.dumps(log,indent=2))
if __name__ == '__main__':
    main()
