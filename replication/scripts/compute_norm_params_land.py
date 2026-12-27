#!/usr/bin/env python3
# Normalisation statistics for the ERA5-Land sidecar, over indibench_h5_full_land/train in time order.
# Float64 running sums over all cells (ocean zeros included) give mean/std per variable; the same over the
# difference between consecutive files (6 h apart, census-verified for the repaired split) gives
# diff_mean/diff_std. Written with the same keys as the main norm_params.json (log_mean/log_std are copies
# of mean/std, kept only so loaders that expect those keys do not break).
import json
import os

import h5py
import numpy as np

ROOT = '/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full_land'
VARS = ['swvl1', 'swvl2', 'slhf', 'sshf', 'lai_hv', 'lai_lv']

files = sorted(f for f in os.listdir(f'{ROOT}/train') if f.endswith('.h5'))
assert len(files) == 26300, len(files)
s = {v: np.zeros(2) for v in VARS}      # sum, sum of squares
d = {v: np.zeros(2) for v in VARS}
n = nd = 0
prev = None
for i, f in enumerate(files):
    with h5py.File(f'{ROOT}/train/{f}', 'r', locking=False) as h:
        cur = {v: h[v][:].astype(np.float64) for v in VARS}
    n += cur[VARS[0]].size
    for v in VARS:
        s[v] += (cur[v].sum(), (cur[v] ** 2).sum())
    if prev is not None:
        nd += cur[VARS[0]].size
        for v in VARS:
            dv = cur[v] - prev[v]
            d[v] += (dv.sum(), (dv ** 2).sum())
    prev = cur
    if i % 2000 == 0:
        print(f'{i}/{len(files)} {f}', flush=True)

mean = {v: s[v][0] / n for v in VARS}
std = {v: float(np.sqrt(s[v][1] / n - mean[v] ** 2)) for v in VARS}
dmean = {v: d[v][0] / nd for v in VARS}
dstd = {v: float(np.sqrt(d[v][1] / nd - dmean[v] ** 2)) for v in VARS}
out = {'mean': mean, 'std': std, 'log_mean': dict(mean), 'log_std': dict(std), 'diff_mean': dmean, 'diff_std': dstd}
with open(f'{ROOT}/norm_params.json', 'w') as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out, indent=2))
print(f'files {len(files)}, cells {n}, diff cells {nd}')
