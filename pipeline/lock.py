from protocol import *
import inspect
assert len(set(seeds))==48
assert set(inspect.signature(infer).parameters)=={'x','z','w','heads','v'}
p=Path("lock.json")
cfg={'names':names,'seeds':seeds,'memory':grids,'primary':'ABC vs DER++ on 24 items, equal-weight sources, seeds, query rotations, arrival orders, conditions and domains','secondary':'all arms, old-domain forgetting, both arrival steps and late R2, 12/48 cache first eight seeds','folds':[1,2,3],'files':{k:sha(k) for k in ['input_sha.json','prep.py','protocol.py','learner.py','lock.py','features1.npz','features2.npz','features3.npz']}}
txt=json.dumps(cfg,indent=2)
if p.exists():assert txt==p.read_text()
else:p.write_text(txt)
print('Lock',sha(p))

