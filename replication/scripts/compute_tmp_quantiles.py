"""Per-pixel quantiles of 2 m temperature (TMP) over the IndiaWeatherBench train split.

Used as thresholds for the threshold-weighted CRPS. Every 2nd train file is read
to halve IO (6-hourly data is strongly autocorrelated, so this barely changes the
quantiles). Output: tmp_quantiles_train.npz + .json sidecar.
"""
import glob
import json
import os
import sys
import time

import h5py
import numpy as np

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DATA = "/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full"  # repaired split, archive norm_params
OUT = "/burg/glab/users/mck2199/IndiaWeatherBench/stats/tmp_quantiles_train"
VAR = "TMP"
STRIDE = 2
QS = {"q90": 0.90, "q95": 0.95, "q99": 0.99}


def main():
    files = sorted(glob.glob(f"{DATA}/train/*.h5"))[::STRIDE]
    n = len(files)
    years = sorted({os.path.basename(f)[:4] for f in files})
    print(f"{n} files, years {years[0]}-{years[-1]}", flush=True)

    arr = np.empty((n, 256, 256), dtype=np.float32)
    t0 = time.time()
    for i, f in enumerate(files):
        with h5py.File(f, "r", locking=False) as h:
            arr[i] = h[VAR][()]
        if i % 1000 == 0:
            print(f"{i}/{n} {time.time() - t0:.0f}s", flush=True)
    assert not np.isnan(arr).any(), "NaN in input"

    norm = json.load(open(f"{DATA}/norm_params.json"))
    mean, std = float(norm["mean"][VAR]), float(norm["std"][VAR])

    out = {"var": VAR, "n_files": n, "years": np.array(years)}
    for k, q in QS.items():
        qk = np.quantile(arr, q, axis=0).astype(np.float32)
        out[f"{k}_K"] = qk
        out[f"{k}_norm"] = ((qk - mean) / std).astype(np.float32)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT + ".npz", **out)

    q95 = out["q95_K"]
    meta = {
        "var": VAR, "split": "train", "data_dir": DATA, "n_files": n,
        "n_files_total": n * STRIDE, "file_stride": STRIDE,
        "note": "every 2nd train file used to halve IO",
        "years": years, "quantiles": QS, "mean_K": mean, "std_K": std,
        "npz_keys": sorted(out.keys()),
        "q95_K_stats": {"min": float(q95.min()), "max": float(q95.max()), "mean": float(q95.mean())},
    }
    json.dump(meta, open(OUT + ".json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    sys.exit(main())
