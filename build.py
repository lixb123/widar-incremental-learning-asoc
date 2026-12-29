"""Prepare a new run without touching an existing result tree. See REPRODUCE.md."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
from upstream.prepare import PAT, feature
# Lexical cache order is part of the seed-to-trial mapping.
ROOM1 = [(f'20181130_user{block}.zip', int(u)) for block in
         ('5_10_11', '12_13_14', '15_16_17') for u in block.split('_')]
ROOM1.sort(key=lambda p: f'user{p[1]}.npz')
BLOCKS = [(1, name, u, 9, 0) for name, u in ROOM1] + [
    (2, '20181204.zip', 1, 6, 0), (2, '20181209.zip', 6, 6, 0),
    (2, '20181205.zip', 2, 2, 4), (2, '20181208.zip', 2, 4, 0),
    (2, '20181205.zip', 3, 3, 3), (2, '20181208.zip', 3, 3, 0),
    *((3, '20181211.zip', u, 6, 0) for u in [3, 7, 8, 9])]
COUNTS = [1124,1125,1124,1124,1124,1123,1123,1123,1125,
          748,749,249,500,375,375,750,749,748,744]
REFERENCE = json.loads((ROOT/'reference/input_sha.json').read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def extract(job):
    source, cache, j, first = job
    r, name, user, maximum, offset = BLOCKS[j]
    path = cache / (f'user{user}.npz' if r == 1 else f'block{j:02d}.npz')
    rows = defaultdict(dict)
    with ZipFile(source/name) as archive:
        for entry in archive.infolist():
            if '__MACOSX' in entry.filename:
                continue
            match = PAT.fullmatch(Path(entry.filename).name)
            if not match:
                continue
            u, g, location, orientation, repetition, receiver = map(int, match.groups())
            if u != user or not 1 <= g <= maximum:
                continue
            key = (u, g+offset, location, orientation, repetition)
            if receiver in rows[key]:
                raise ValueError(f'duplicate receiver {name} {key} {receiver}')
            rows[key][receiver] = entry
        assert len(rows) == 125 * maximum, (name, user, len(rows))
        ids, raw, weights, failures = [], [], [], []
        for key, group in sorted(rows.items()):
            assert set(group) == set(range(1, 7)), (name, key)
            try:
                views = [feature(archive.read(group[i])) for i in range(1, 7)]
            except ValueError as exc:
                failures.append((key, str(exc)))
                continue
            ids.append(key)
            raw.append([v[0] for v in views])
            weights.append([v[1] for v in views])
            if first:
                return np.array(key), np.asarray(raw[0], 'float16'), np.asarray(weights[0], 'f')
        assert len(ids) == COUNTS[j], (name, user, len(ids), COUNTS[j], failures)
        np.savez(path, ids=np.asarray(ids, 'int64'), x=np.asarray(raw, 'float16'),
                 q=np.asarray(weights, 'float32'))
        return str(path), failures

def assemble(paths):
    assert len(paths) == len(BLOCKS)
    arrays = []
    for j, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as d:
            keys = d['ids']
            r, _, u, maximum, offset = BLOCKS[j]
            assert len(keys) == COUNTS[j] and (keys[:, 0] == u).all()
            assert (keys[:, 1] > offset).all() and (keys[:, 1] <= maximum+offset).all()
            keep = keys[:, 1] <= 6
            ii = np.column_stack([np.full(int(keep.sum()), r, dtype=np.int64), keys[keep]])
            arrays.append((ii, d['x'][keep], d['q'][keep]))
    ids, x, q = map(np.concatenate, zip(*arrays))
    assert len(np.unique(ids, axis=0)) == 12730
    assert np.array_equal(np.bincount(ids[:, 0])[1:], [6743, 2996, 2991])
    assert x.shape == (12730, 6, 32, 38) and x.dtype == np.float16
    assert q.shape == (12730, 6) and q.dtype == np.float32
    assert np.isfinite(x).all() and np.isfinite(q).all() and (q > 0).all()
    return ids, x, q

def index_arrays(ids, q):
    # Legacy field reproduced only for the byte fingerprint of index.npz.
    # None of the new training or inference functions reads this field.
    rng = np.random.default_rng(20261124)
    legacy = []
    for g in range(1,7):
        pool = np.flatnonzero((ids[:,0]==3) & (ids[:,1]==3) & (ids[:,2]==g))
        assert len(pool)==125
        legacy.extend(sorted(pool.tolist(), key=lambda _:rng.random())[:20])
    masks = np.ones((22,6), 'float32')
    choices = [(j,) for j in range(6)] + list(itertools.combinations(range(6), 2))
    for i, p in enumerate(choices):
        masks[i+1, list(p)] = 0
    return dict(ids=ids, cal=np.array(legacy,dtype=np.int64), q=q, masks=masks)

def encode(x, path):
    # Keep warm-up, batch size and threading consistent with the archived CPU encoder.
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import torch
    from upstream.experiment import Encoder
    torch.set_num_threads(2)
    enc = Encoder().eval()
    enc.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    with torch.no_grad():
        return torch.cat([enc(v) for v in torch.tensor(x).split(96)]).numpy()

def check_inputs(out):
    fingerprints = {k:sha((out/'pipeline')/k) for k in REFERENCE}
    status = {k:'identical' if v == REFERENCE[k] else 'different' for k,v in fingerprints.items()}
    report = dict(hashes=fingerprints, comparison=status)
    (out/'rebuild.json').write_text(json.dumps(report, indent=2))
    print('Comparison to the recorded ten input files', status)
    return all(v == 'identical' for v in status.values())

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csi', type=Path, required=True, help='directory containing the eight authorized ZIPs')
    ap.add_argument('--out', type=Path, required=True, help='a new, nonexistent output directory')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--retrain', action='store_true', help='fit fresh source weights instead of using frozen checkpoints')
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit('Run Python without -O to keep the input integrity checks.')
    source, out = args.csi.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(f'Choose a NEW directory. Existing run preserved at {out}')
    missing = sorted({name for _,name,*_ in BLOCKS if not (source/name).is_file()})
    if missing:
        raise FileNotFoundError(missing)
    pre = out/'csi-tgcn'
    cache = pre/'features'
    cache.mkdir(parents=True)
    (out/'il_validation').mkdir()
    (out/'il_adaptive').mkdir()
    (out/'results').mkdir()
    shutil.copytree(ROOT/'pipeline', out/'pipeline')
    jobs = [(source,cache,j,False) for j in range(len(BLOCKS))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        blocks = list(pool.map(extract, jobs))
    (out/'exclusions.json').write_text(json.dumps([v for _,v in blocks], indent=2))
    weights = pre/'results'
    if args.retrain:
        subprocess.run([sys.executable, '-B', str(ROOT/'upstream/experiment.py')], cwd=pre, check=True)
    else:
        shutil.copytree(ROOT/'checkpoints', weights)
    ids, x, q = assemble([k for k,_ in blocks])
    np.savez(out/'il_validation/index.npz', **index_arrays(ids,q))
    for f in (1,2,3):
        cfg = json.loads((weights/f'fold{f}.json').read_text())
        # prep.py reads only te1 from this guard archive.
        te = np.flatnonzero((ids[:,0]==1) & np.isin(ids[:,1], cfg['test']))
        assert len(te) == [2247,2249,2247][f-1]
        np.savez(out/f'il_validation/partition{f}_1_0.npz', te1=te)
        z = encode(x, weights/f'fold{f}_encoder.pt')
        assert z.shape==(12730,6,64) and np.isfinite(z).all()
        np.save(out/f'il_adaptive/z{f}.npy', z)
        print('Encoded', f, z.shape, flush=True)
    match = check_inputs(out)
    print('Input rebuild complete. Exact stored hashes matched:', match)
    if not match:
        print('See rebuild.json. Rebuilt features or new checkpoints must be reported as a separate run.')

if __name__ == '__main__':
    main()

