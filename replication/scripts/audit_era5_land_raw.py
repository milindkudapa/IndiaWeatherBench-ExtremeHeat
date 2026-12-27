"""Audit of the raw ERA5-Land CDS downloads before building the land sidecar.

For every monthly file era5_land_cds/era5_land_hourly_YYYY_MM.nc (ZIP containing data_0.nc), and the 1999-12 boundary
file, check and record:
  - the file opens; the 6 variables, latitude/longitude axes and valid_time are present
  - the grid is identical in every file (321 x 321, lat 38 -> 6, lon 66 -> 98)
  - the time axis is complete and 6-hourly (4 x days in month, starting at 00 UTC on the 1st)
  - the ocean mask (NaN in swvl1) is identical in every step and every file
  - per variable: land pixels that are NaN in some steps (count, hours of day), values over ocean
  - per variable: min / max / mean over land, values outside physical ranges
  - fluxes: the accumulation pattern (since 00 UTC: |mean| grows 06 -> 12 -> 18 -> 00) and the de-accumulated
    6-hourly mean flux range
Writes replication/results/era5_land_raw_audit.json (per month) and prints a summary.
Usage: python replication/scripts/audit_era5_land_raw.py [--years 2000 2019]"""
import argparse, calendar, datetime as dt, json, os, sys, zipfile
import netCDF4  # import before h5py-linked libraries (bundled libhdf5 versions differ)
import numpy as np

SRC = "/burg/glab/users/mck2199/IndiaWeatherBench/era5_land_cds"
OUT = "/burg-archive/home/mck2199/ML-Project/replication/results/era5_land_raw_audit.json"
VARS = ["swvl1", "swvl2", "slhf", "sshf", "lai_hv", "lai_lv"]
FLUX = ["slhf", "sshf"]
RANGE = {"swvl1": (0, 1), "swvl2": (0, 1), "lai_hv": (0, 10), "lai_lv": (0, 10)}
SIX_H = dt.timedelta(hours=6)


def open_raw(path):
    raw = open(path, "rb").read()
    if raw[:2] == b"PK":
        raw = zipfile.ZipFile(path).read("data_0.nc")
    return netCDF4.Dataset("mem", memory=raw)


def times_of(ds):
    t = ds.variables["valid_time"]
    return [dt.datetime(1970, 1, 1) + dt.timedelta(seconds=int(x)) for x in np.asarray(t[:])] \
        if "since 1970" in getattr(t, "units", "seconds since 1970") else list(netCDF4.num2date(t[:], t.units))


def audit(year, month, ref):
    path = f"{SRC}/era5_land_hourly_{year}_{month:02d}.nc"
    r = {"file": os.path.basename(path), "problems": []}
    if not os.path.exists(path):
        r["problems"].append("missing file"); return r, ref
    r["size_mb"] = round(os.path.getsize(path) / 1e6, 1)
    try:
        ds = open_raw(path)
    except Exception as e:
        r["problems"].append(f"cannot open: {e}"); return r, ref
    missing = [v for v in VARS + ["latitude", "longitude", "valid_time"] if v not in ds.variables]
    if missing:
        r["problems"].append(f"missing variables {missing}"); ds.close(); return r, ref
    lat, lon = np.asarray(ds["latitude"][:]), np.asarray(ds["longitude"][:])
    times = times_of(ds)
    r["n_steps"], r["first"], r["last"] = len(times), str(times[0]), str(times[-1])
    if (year, month) != (1999, 12):
        nd = calendar.monthrange(year, month)[1]
        if len(times) != 4 * nd or times[0] != dt.datetime(year, month, 1) or any(b - a != SIX_H for a, b in zip(times, times[1:])):
            r["problems"].append(f"time axis: {len(times)} steps, expected {4 * nd} 6-hourly from the 1st 00 UTC")
    data = {v: np.ma.filled(ds[v][:].astype(np.float32), np.nan) for v in VARS}
    ds.close()
    ocean = np.isnan(data["swvl1"]).all(0)
    if ref is None:
        ref = {"lat": lat, "lon": lon, "ocean": ocean}
        r["grid"] = f"{lat.size}x{lon.size} lat {lat[0]:.2f}..{lat[-1]:.2f} lon {lon[0]:.2f}..{lon[-1]:.2f} ocean {ocean.mean():.4f}"
    else:
        if lat.shape != ref["lat"].shape or not np.allclose(lat, ref["lat"]) or not np.allclose(lon, ref["lon"]):
            r["problems"].append("grid differs from the first file")
        elif (ocean != ref["ocean"]).any():
            r["problems"].append(f"ocean mask differs from the first file in {(ocean != ref['ocean']).sum()} pixels")
    hours = np.array([t.hour for t in times])
    r["vars"] = {}
    for v in VARS:
        a = data[v]
        gaps = np.isnan(a) & ~ocean[None]
        over_ocean = (~np.isnan(a) & ocean[None]).sum()
        land = a[:, ~ocean]
        st = {"land_min": float(np.nanmin(land)), "land_max": float(np.nanmax(land)), "land_mean": float(np.nanmean(land)),
              "gap_pixels": int(gaps.sum()), "gap_steps": int(gaps.any((1, 2)).sum()),
              "gap_hours": sorted(set(hours[gaps.any((1, 2))].tolist())),
              "max_gap_pixels_per_step": int(gaps.sum((1, 2)).max()), "values_over_ocean": int(over_ocean)}
        if v in RANGE:
            lo, hi = RANGE[v]
            st["out_of_range"] = int(((land < lo - 1e-6) | (land > hi)).sum())
            if st["out_of_range"]:
                r["problems"].append(f"{v}: {st['out_of_range']} land values outside [{lo}, {hi}]")
        if over_ocean:
            r["problems"].append(f"{v}: {over_ocean} values over ocean")
        if st["max_gap_pixels_per_step"] > 50:
            r["problems"].append(f"{v}: {st['max_gap_pixels_per_step']} missing land pixels in one step")
        if v in FLUX and set(hours.tolist()) == {0, 6, 12, 18}:  # the 1999-12 boundary file only has 12/18 UTC
            # mean accumulated value over land by hour of day: should grow in magnitude 06 -> 12 -> 18 -> 00
            st["acc_mean_by_hour"] = {int(h): float(np.nanmean(land[hours == h])) for h in (6, 12, 18, 0)}
            m = st["acc_mean_by_hour"]
            if not (abs(m[6]) < abs(m[12]) and abs(m[12]) <= abs(m[18]) * 1.2):
                r["problems"].append(f"{v}: accumulation pattern unexpected {m}")
            # de-accumulated 6 h mean flux (W m-2), within the month (day-1 00 UTC skipped: needs the previous month)
            acc = land
            flux = np.full_like(acc, np.nan)
            for k in range(1, len(times)):
                prev = 0.0 if hours[k] == 6 else acc[k - 1]
                flux[k] = (acc[k] - prev) / 21600.0
            st["flux_min"], st["flux_max"] = float(np.nanmin(flux)), float(np.nanmax(flux))
            st["flux_mean_by_hour"] = {int(h): float(np.nanmean(flux[hours == h])) for h in (6, 12, 18, 0)}
            if np.nanmax(np.abs(flux)) > 1500:
                r["problems"].append(f"{v}: |de-accumulated flux| up to {np.nanmax(np.abs(flux)):.0f} W m-2")
        r["vars"][v] = st
    return r, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs=2, default=[2000, 2019])
    a = ap.parse_args()
    months = [(1999, 12)] + [(y, m) for y in range(a.years[0], a.years[1] + 1) for m in range(1, 13)]
    results, ref = {}, None
    for y, m in months:
        r, ref = audit(y, m, ref)
        results[f"{y}-{m:02d}"] = r
        g = {v: r.get("vars", {}).get(v, {}).get("gap_pixels", 0) for v in VARS}
        print(f"{y}-{m:02d} steps={r.get('n_steps')} gaps={ {k: n for k, n in g.items() if n} } problems={r['problems']}", flush=True)
        if "grid" in r:
            print("   grid:", r["grid"], flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(results, open(OUT, "w"), indent=1)
    bad = {k: v["problems"] for k, v in results.items() if v["problems"]}
    tot = {v: sum(r.get("vars", {}).get(v, {}).get("gap_pixels", 0) for r in results.values()) for v in VARS}
    hrs = {v: sorted({h for r in results.values() for h in r.get("vars", {}).get(v, {}).get("gap_hours", [])}) for v in VARS}
    mx = {v: max(r.get("vars", {}).get(v, {}).get("max_gap_pixels_per_step", 0) for r in results.values()) for v in VARS}
    print("\nSUMMARY")
    print(f"files audited: {len(results)}; files with problems: {len(bad)}")
    for k, p in bad.items():
        print(f"  {k}: {p}")
    print("missing land pixels, total over all steps:", tot)
    print("hours of day with gaps:", hrs)
    print("max missing land pixels in one step:", mx)
    for v in VARS:
        lo = min(r["vars"][v]["land_min"] for r in results.values() if "vars" in r)
        hi = max(r["vars"][v]["land_max"] for r in results.values() if "vars" in r)
        print(f"{v}: raw land range {lo:.4g} .. {hi:.4g}")
    for v in FLUX:
        lo = min(r["vars"][v]["flux_min"] for r in results.values() if "vars" in r and "flux_min" in r["vars"][v])
        hi = max(r["vars"][v]["flux_max"] for r in results.values() if "vars" in r and "flux_max" in r["vars"][v])
        print(f"{v}: de-accumulated 6 h flux range {lo:.0f} .. {hi:.0f} W m-2")
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
