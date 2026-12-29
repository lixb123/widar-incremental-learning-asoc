"""Regenerate compact source counts from an authorized trial bank and split files."""
from pathlib import Path
import argparse
import json
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('index',type=Path)
p.add_argument('models',type=Path)
args=p.parse_args()
i=np.load(args.index)['ids']
assert i.shape==(12730,6) and len(np.unique(i,axis=0))==len(i)
r,u,y=i[:,:3].T
out={'rooms':{},'folds':{}}
for room in (1,2,3):
    x=r==room
    out['rooms'][room]=dict(labels=np.bincount(y[x])[1:].tolist(),
        users=[int(v) for v in np.unique(u[x])],n=int(x.sum()))
for f in (1,2,3):
    meta=json.loads((args.models/f'fold{f}.json').read_text())
    m={k:meta[k] for k in ('train','validation','test')}
    assert len(set(sum(m.values(),[])))==9
    m['counts']=[int(((r==1)&np.isin(u,g)).sum()) for g in m.values()]
    m['encoder']=min(meta['encoder_val_loss'],key=lambda x:x[1])[0]
    m['graph']=meta['heads']['graph']['selected'][1]
    out['folds'][f]=m
Path(__file__).with_name('source_counts.json').write_text(json.dumps(out,indent=2),encoding='utf-8')

