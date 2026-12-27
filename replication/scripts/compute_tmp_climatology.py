"""Daily 2 m temperature climatology of the IndiaWeatherBench train split (2000-2017).

For every (day of year on a 366-day calendar, UTC hour slot 00/06/12/18) and pixel: the mean TMP
and the probability of exceeding 40, 42 and 45 C, pooled over a 15-day centred circular window.
These are the reference probabilities for the Brier skill scores in analyze_heat.py.

Day-of-year index = tm_yday - 1 of the date placed in a leap year (Feb 29 = index 59). The Feb 29
slot only holds the 5 leap years; the window pools it with its neighbours, so no special handling.
Output: tmp_climatology_train.npz (mean_K float32, p_gt40/42/45 float16, each (366, 4, 256, 256),
n_window int32 (366, 4)) plus a .json sidecar. Run: sbatch --job-name=tmp_clim scripts/cpu.sbatch
replication/scripts/compute_tmp_climatology.py
"""
import argparse
import datetime
import glob
import json
import os
import sys
import time

import h5py
import numpy as np

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

DATA = "/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full"
OUT = "/burg/glab/users/mck2199/IndiaWeatherBench/stats/tmp_climatology_train"
THR_C = [40.0, 42.0, 45.0]
WINDOW = 15


def circ_window_sum(a, half):
    """Sum over doy-half .. doy+half along axis 0, wrapping around the year."""
    out = np.zeros_like(a)
    for k in range(-half, half + 1):
        out += np.roll(a, k, axis=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-files", type=int, default=0, help="smoke test: only read the first n files")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    files = sorted(glob.glob(f"{DATA}/train/*.h5"))
    if args.max_files:
        files = files[: args.max_files]
    n = len(files)
    years = sorted({os.path.basename(f)[:4] for f in files})
    print(f"{n} files, years {years[0]}-{years[-1]}", flush=True)

    thr_K = np.array(THR_C) + 273.15
    S = np.zeros((366, 4, 256, 256), np.float64)
    N = np.zeros((366, 4), np.int64)
    E = np.zeros((len(THR_C), 366, 4, 256, 256), np.int32)
    t0 = time.time()
    for i, f in enumerate(files):
        b = os.path.basename(f)  # YYYY-MM-DD_HH.h5, HH = 00..03 slot
        m, d, h = int(b[5:7]), int(b[8:10]), int(b[11:13])
        doy = datetime.date(2000, m, d).timetuple().tm_yday - 1
        with h5py.File(f, "r", locking=False) as hf:
            t = hf["TMP"][()].astype(np.float64)
        assert not np.isnan(t).any(), f"NaN in {f}"
        S[doy, h] += t
        N[doy, h] += 1
        for k in range(len(THR_C)):
            E[k, doy, h] += t > thr_K[k]
        if i % 1000 == 0:
            print(f"{i}/{n} {time.time() - t0:.0f}s", flush=True)

    half = WINDOW // 2
    Nw = circ_window_sum(N, half)
    assert (Nw > 0).all() or args.max_files, "empty (doy, hour) slot after windowing"
    Nw_safe = np.maximum(Nw, 1)[:, :, None, None]
    out = {
        "mean_K": (circ_window_sum(S, half) / Nw_safe).astype(np.float32),
        "n_window": Nw.astype(np.int32),
        "thresholds_C": np.array(THR_C, np.float32),
    }
    del S
    for k, thr in enumerate(THR_C):
        out[f"p_gt{thr:g}"] = (circ_window_sum(E[k], half) / Nw_safe).astype(np.float16)
    del E
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out + ".npz", **out)

    with h5py.File(files[0], "r", locking=False) as hf:
        land = hf["LAND"][()] > 0.5
    p40 = out["p_gt40"].astype(np.float32)
    land_p40 = p40[:, :, land].mean(axis=-1)  # (366, 4) land-mean exceedance probability
    imax = np.unravel_index(land_p40.argmax(), land_p40.shape)
    meta = {
        "var": "TMP", "split": "train", "data_dir": DATA, "n_files": n, "years": years,
        "window_days": WINDOW, "thresholds_C": THR_C,
        "doy_convention": "index = tm_yday - 1 in a leap year (Feb 29 = 59); hour index 0..3 = 00/06/12/18 UTC",
        "npz_keys": sorted(out.keys()),
        "n_window_min_max": [int(Nw.min()), int(Nw.max())],
        "mean_K_min_max": [float(out["mean_K"].min()), float(out["mean_K"].max())],
        "land_mean_p_gt40_annual_12utc": float(land_p40[:, 2].mean()),
        "land_mean_p_gt40_max": {"value": float(land_p40[imax]), "doy_index": int(imax[0]), "hour_index": int(imax[1])},
    }
    json.dump(meta, open(args.out + ".json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    sys.exit(main())
