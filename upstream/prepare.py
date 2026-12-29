"""Build six-receiver link spectrograms from the Room 1, 20181130 Intel CSI archives."""
import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
import numpy as np

PAT = re.compile(r"user(\d+)-(\d+)-(\d+)-(\d+)-(\d+)-r([1-6])\.dat$")
BITS = 3 + np.array([2, 7, 12, 17, 22, 27])[:, None] * 51 + 16 * np.arange(3)
WIN = np.hanning(48).astype('f')
FREQ = np.flatnonzero((abs(np.fft.fftfreq(64, 1/200)) <= 60) & (np.fft.fftfreq(64, 1/200) != 0))
FREQ = FREQ[np.argsort(np.fft.fftfreq(64)[FREQ])]

def records(blob):
    data = np.frombuffer(blob, np.uint8)
    if len(data) and len(data) % 215 == 0:
        a = data.reshape(-1, 215)
        if np.all(a[:, :3] == [0, 213, 187]):
            return a
    chunks = []
    i = 0
    while i < len(blob):
        n = int.from_bytes(blob[i:i+2], "big")
        if n == 0 or i + 2 + n > len(blob):
            raise ValueError("truncated packet")
        if n == 213 and blob[i+2] == 187:
            chunks.append(blob[i:i+n+2])
        i += n + 2
    return np.frombuffer(b"".join(chunks), np.uint8).reshape(-1, 215)

def feature(blob):
    a = records(blob)
    if len(a) < 100 or not np.all(a[:, 11:13] == [3, 1]):
        raise ValueError("insufficient three-antenna packets")
    ticks = a[:, 3:7].copy().view('<u4').ravel()
    dt = np.diff(ticks).astype('int64')
    if np.any(dt > 2_000_000):
        raise ValueError("receiver clock discontinuity")
    time = np.r_[0, dt.cumsum()] * 1e-6
    if not .25 < time[-1] < 15:
        raise ValueError("duration outside processing window")
    # A two-packet stride preserves margin above the 60 Hz analysis band.
    a = a[::2]
    t = time[::2]
    perm = (a[:, 18:19] >> np.array([0, 2, 4], dtype='B')) & 3
    if not np.all(np.sort(perm, axis=1) == np.arange(3)):
        raise ValueError("invalid antenna permutation")
    def unpack(bits):
        i = 23 + bits // 8
        v = (a[:, i].astype('uint16') + (a[:, i+1].astype('uint16') << 8)) >> (bits % 8).astype('uint16')
        return v.astype('uint8').view('int8')
    csi = unpack(BITS).astype('F') + 1j * unpack(BITS+8)
    csi = np.take_along_axis(csi, perm.argsort(axis=1)[:, None, :], axis=2)
    amp = np.abs(csi)
    stable = (amp.mean(0) / (amp.std(0) + .1)).mean(0).argmax()
    phase = csi / np.maximum(amp, 1)
    dyn = (amp - amp.min(axis=0)) * phase * phase[:, :, stable:stable+1].conj()
    channels = dyn[:, :, np.arange(3) != stable].reshape(len(t), -1)
    # Bin irregular timestamps at 200 Hz; interpolate unoccupied bins.
    bins = np.floor(t * 200).astype(int)
    counts = np.bincount(bins)
    series = np.zeros((len(counts), channels.shape[1]), dtype='F')
    np.add.at(series, bins, channels)
    valid = np.flatnonzero(counts)
    series[valid] /= counts[valid, None]
    missing = np.flatnonzero(counts == 0)
    if len(missing):
        for k in range(series.shape[1]):
            series[missing, k] = np.interp(missing, valid, series[valid, k])
    starts = np.rint(np.linspace(0, len(series)-len(WIN), 32)).astype(int)
    windows = series[starts[:, None] + np.arange(len(WIN))]
    windows -= (windows * WIN[None, :, None]).sum(1, keepdims=True) / WIN.sum()
    fft = np.fft.fft(windows * WIN[None, :, None], n=64, axis=1)
    power = (np.abs(fft)**2).mean(2)
    band = power[:, FREQ]
    q = len(valid)/len(counts) * np.sqrt((band.mean() + 1e-6)/(power[:, 22:43].mean() + 1e-6))
    scale = np.maximum(band.mean(), 1e-6)
    x = np.log1p(band / scale).astype('float32')
    if not np.isfinite(x).all() or x.max() == 0:
        raise ValueError("empty spectrum")
    return x, np.clip(q, .1, 20), time[-1]

def prepare_subject(job):
    archive, user, out = job
    groups = defaultdict(dict)
    with ZipFile(archive) as z:
        for entry in z.infolist():
            m = PAT.fullmatch(Path(entry.filename).name)
            if not m or '__MACOSX' in entry.filename or int(m[1]) != user:
                continue
            key = tuple(map(int, m.groups()[:5]))
            rx = int(m[6])
            if rx in groups[key]:
                raise RuntimeError(f"duplicate {key} R{rx}")
            groups[key][rx] = entry
        ids, data, quals, audit = [], [], [], []
        for key, files in sorted(groups.items()):
            name = '-'.join(map(str, key))
            try:
                if set(files) != set(range(1, 7)):
                    raise ValueError("missing receiver")
                rows = [feature(z.read(files[i])) for i in range(1, 7)]
                x,q,d = zip(*rows)
                data.append(x)
                quals.append(q)
                ids.append(key)
                status = "ok"
            except ValueError as e:
                status, d = str(e), []
            audit.append([archive.name,name,status,*d])
    with (out/f"user{user}.csv").open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['archive','trial','status',*[f'r{i}_seconds' for i in range(1,7)]])
        w.writerows(audit)
    np.savez(out/f"user{user}.npz", ids=np.array(ids), x=np.asarray(data, 'float16'), q=np.asarray(quals,'f'))
    return user,len(ids),len(audit)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('features'))
    parser.add_argument('--workers', type=int, default=5)
    a = parser.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    jobs = [(p,int(u),a.output) for p in sorted(a.source.glob('20181130_user*.zip')) for u in p.stem.split('user')[1].split('_')]
    assert len(jobs) == 9 and len({j[1] for j in jobs}) == 9
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(prepare_subject,jobs):
            print(result, flush=True)
