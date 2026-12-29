"""Check the original or regenerated metrics without comparing machine-dependent timings."""
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def signature(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k:z[k] for k in z.files if k!='cost'}
        # Keep capacity, seed, fold and calibration values and skip elapsed time.
        if 'cost' in z and z['cost'].ndim==2:
            d['calibration'] = z['cost'][:, :11]
        return {k:dict(shape=list(v.shape), dtype=v.dtype.str, sha256=digest(v)) for k,v in d.items()}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('metrics',type=Path)
    args=ap.parse_args()
    expected=json.loads((HERE/'reference'/(args.metrics.stem+'_signature.json')).read_text())
    got=signature(args.metrics)
    match=True
    for k,v in got.items():
        same=expected[k]==v
        print(k, v['shape'], 'matched' if same else 'DIFFERS', v['sha256'])
        match &= same
    if not match:
        raise SystemExit('Some deterministic arrays differ. Do not describe this as an exact replay.')
    print('All recorded non-timing arrays match the reference values.')

if __name__=='__main__':
    main()

