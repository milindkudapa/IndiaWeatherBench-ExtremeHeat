#!/usr/bin/env python3
# Builds the ERA5-Land sidecar tree for the repaired IMDAA split, one year per run:
#   indibench_h5_full_land/<split>/YYYY-MM-DD_HH.h5  with six float32 (256,256) datasets
#   swvl1 swvl2 (m3 m-3), slhf sshf (W m-2, ECMWF sign: downward positive), lai_hv lai_lv (m2 m-2).
# Per month: read the raw CDS file (zip of data_0.nc or plain netCDF), turn the accumulated fluxes
# (J m-2 since 00 UTC; the 00 UTC step holds the whole previous day) into 6 h means by differencing against
# the previous step (previous month's last 18 UTC step for the first step of a month), fill ocean NaNs with the
# nearest land value on the 0.1 degree grid, interpolate bilinearly onto the true IMDAA grid
# (lat 6.12+0.12 i, lon 66.6+0.12 j, row 0 south) and set the ocean to exactly 0.
# The ocean mask is the ERA5-Land NaN mask moved to the IMDAA grid by nearest neighbour (--mask era5, default).
# The IMDAA LAND field is not a clean land-sea mask: about 4,300 of its zeros (10 % of the land) are scattered
# salt-and-pepper over the interior, so multiplying by it would punch holes into every field; --mask imdaa does that
# anyway for anyone who wants the literal LAND product.
# Usage: python build_land_sidecar.py [--year Y] [--months 1 2 ...] [--mask era5|imdaa]   (year defaults to 2000 + SLURM_ARRAY_TASK_ID)
import argparse
import calendar
import datetime as dt
import os
import zipfile

import netCDF4  # must be imported before h5py: the two wheels bundle different libhdf5 builds and the in-memory netCDF open fails otherwise
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

ROOT = '/burg/glab/users/mck2199/IndiaWeatherBench'
RAW = f'{ROOT}/era5_land_cds'
SRC = f'{ROOT}/indibench_h5_full'
DST = f'{ROOT}/indibench_h5_full_land'
VARS = ['swvl1', 'swvl2', 'slhf', 'sshf', 'lai_hv', 'lai_lv']
FLUX = ['slhf', 'sshf']
LAT = 6.12 + 0.12 * np.arange(256)
LON = 66.6 + 0.12 * np.arange(256)
HOUR_IDX = {0: '00', 6: '01', 12: '02', 18: '03'}
MAX_GAP_PIXELS = 50  # isolated missing land pixels per step that may be filled
SIX_H = dt.timedelta(hours=6)
DELHI = (int(round((28.6 - 6.12) / 0.12)), int(round((77.2 - 66.6) / 0.12)))


def split_of(year):
    return 'train' if year <= 2017 else 'val' if year == 2018 else 'test'


def open_raw(year, month):
    p = f'{RAW}/era5_land_hourly_{year}_{month:02d}.nc'
    if not os.path.exists(p):
        return None
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            name = [n for n in z.namelist() if n.endswith('.nc')][0]
            return netCDF4.Dataset('mem', memory=z.read(name))
    return netCDF4.Dataset(p)


def times_of(ds):
    t = ds.variables['valid_time']
    return list(netCDF4.num2date(t[:], t.units, only_use_cftime_datetimes=False, only_use_python_datetimes=True))


def prev_month_last_flux(year, month):
    # Accumulated slhf/sshf at the last 18 UTC step of the previous month, used as the base for the
    # 00 UTC step on the 1st. Returns None (caller falls back to 0 with a warning) if the file is missing.
    py, pm = (year - 1, 12) if month == 1 else (year, month - 1)
    ds = open_raw(py, pm)
    if ds is None:
        return None
    times = times_of(ds)
    want = dt.datetime(year, month, 1) - SIX_H
    if want not in times:
        ds.close()
        return None
    k = times.index(want)
    ocean = np.isnan(np.ma.filled(ds.variables['swvl1'][k].astype(np.float32), np.nan))
    out = {v: np.ma.filled(ds.variables[v][k].astype(np.float32), np.nan) for v in FLUX}
    ds.close()
    for v in FLUX:  # same isolated-gap fill as in main()
        extra = np.isnan(out[v]) & ~ocean
        if extra.any():
            assert extra.sum() <= MAX_GAP_PIXELS, f'{py}-{pm:02d} last 18 UTC: {v} has {extra.sum()} missing land pixels'
            idx = distance_transform_edt(np.isnan(out[v]), return_distances=False, return_indices=True)
            out[v][extra] = out[v][tuple(idx)][extra]
    return out


def deaccumulate(acc, times, prev_last):
    # acc: (T, ny, nx) J m-2 accumulated since 00 UTC. Returns the 6 h mean flux in W m-2.
    out = np.empty_like(acc)
    for k, t in enumerate(times):
        if t.hour == 6:
            prev = 0.0
        elif k > 0:
            prev = acc[k - 1]
        else:
            prev = prev_last
        out[k] = (acc[k] - prev) / 21600.0
    return out


def main():
    ap = argparse.ArgumentParser()
    # array index 0..19 maps to 2000..2019 (SLURM rejects indices above its MaxArraySize)
    ap.add_argument('--year', type=int, default=2000 + int(os.environ['SLURM_ARRAY_TASK_ID']) if 'SLURM_ARRAY_TASK_ID' in os.environ else None)
    ap.add_argument('--months', type=int, nargs='+', default=list(range(1, 13)))
    ap.add_argument('--mask', choices=['era5', 'imdaa'], default='era5')
    a = ap.parse_args()
    year, split = a.year, split_of(a.year)
    os.makedirs(f'{DST}/{split}', exist_ok=True)

    expected = sorted(f for f in os.listdir(f'{SRC}/{split}') if f.startswith(f'{year}-') and f.endswith('.h5'))
    expected = [f for f in expected if int(f[5:7]) in a.months]
    with h5py.File(f'{SRC}/{split}/{expected[0]}', 'r', locking=False) as h:
        imdaa_land = h['LAND'][:] > 0.5
    print(f'year {year} split {split}: {len(expected)} expected files', flush=True)

    written = []
    gap_log = []
    fill_idx = land = None
    for month in a.months:
        ds = open_raw(year, month)
        assert ds is not None, f'missing raw file for {year}-{month:02d}'
        times = times_of(ds)
        ndays = calendar.monthrange(year, month)[1]
        assert len(times) == 4 * ndays and all(b - a_ == SIX_H for a_, b in zip(times, times[1:])) \
            and times[0] == dt.datetime(year, month, 1), f'{year}-{month:02d}: time axis not 6-hourly complete'
        src_lat = np.ma.filled(ds.variables['latitude'][:].astype(np.float64))
        src_lon = np.ma.filled(ds.variables['longitude'][:].astype(np.float64))
        data = {v: np.ma.filled(ds.variables[v][:].astype(np.float32), np.nan) for v in VARS}
        ds.close()

        # Static ocean mask, taken from swvl1. ERA5-Land has a few isolated missing land pixels in some
        # steps (seen: 1-3 pixels of slhf/sshf at 06 UTC). Fill those from the nearest valid pixel of the
        # same step before de-accumulation; more than MAX_GAP_PIXELS in one step is a real problem and fails.
        nan_mask = np.isnan(data['swvl1'][0])
        for v in VARS:
            extra = np.isnan(data[v]) & ~nan_mask[None]
            assert not (~np.isnan(data[v]) & nan_mask[None]).any(), f'{year}-{month:02d}: {v} has values over ocean'
            if extra.any():
                n_step = extra.sum((1, 2))
                assert n_step.max() <= MAX_GAP_PIXELS, f'{year}-{month:02d}: {v} has {n_step.max()} missing land pixels in one step'
                for t in np.nonzero(n_step)[0]:
                    idx = distance_transform_edt(np.isnan(data[v][t]), return_distances=False, return_indices=True)
                    data[v][t][extra[t]] = data[v][t][tuple(idx)][extra[t]]
                gap_log.append((v, int(extra.sum()), int((n_step > 0).sum())))
                print(f'  {year}-{month:02d} {v}: filled {int(extra.sum())} missing land pixels in {int((n_step > 0).sum())} steps', flush=True)
            assert (np.isnan(data[v]) == nan_mask).all(), f'{year}-{month:02d}: NaN mask not static for {v}'
        if fill_idx is None:
            fill_idx = tuple(distance_transform_edt(nan_mask, return_distances=False, return_indices=True))
            ii = np.abs(src_lat[:, None] - LAT[None, :]).argmin(0)
            jj = np.abs(src_lon[:, None] - LON[None, :]).argmin(0)
            era5_land = ~nan_mask[np.ix_(ii, jj)]
            land = (era5_land if a.mask == 'era5' else imdaa_land).astype(np.float32)
            print(f'  source grid {src_lat.size}x{src_lon.size}, lat {src_lat[0]}..{src_lat[-1]}, '
                  f'lon {src_lon[0]}..{src_lon[-1]}, source ocean fraction {nan_mask.mean():.3f}; '
                  f'IMDAA-grid land pixels: era5 {era5_land.sum()}, imdaa LAND {imdaa_land.sum()}, '
                  f'era5-land with LAND==0 {(era5_land & ~imdaa_land).sum()}; using mask {a.mask}', flush=True)

        prev_last = prev_month_last_flux(year, month)
        if prev_last is None:
            print(f'  WARNING {year}-{month:02d}: previous month file missing, the 00 UTC fluxes on the 1st '
                  f'use acc(t-6h)=0 (full previous day accumulation over 6 h)', flush=True)
            prev_last = {v: 0.0 for v in FLUX}
        for v in FLUX:
            data[v] = deaccumulate(data[v], times, prev_last[v])

        # Nearest-land fill, flip latitude to ascending, bilinear interpolation onto the IMDAA grid, zero ocean.
        lat_asc = src_lat[::-1] if src_lat[0] > src_lat[-1] else src_lat
        pts = np.stack(np.meshgrid(LAT, LON, indexing='ij'), axis=-1).reshape(-1, 2)
        out = {}
        for v in VARS:
            filled = data[v][:, fill_idx[0], fill_idx[1]]
            if src_lat[0] > src_lat[-1]:
                filled = filled[:, ::-1, :]
            f = RegularGridInterpolator((lat_asc, src_lon), np.moveaxis(filled, 0, -1), method='linear',
                                        bounds_error=False, fill_value=None)
            o = np.moveaxis(f(pts).reshape(256, 256, -1), -1, 0) * land
            if v not in FLUX:
                o = np.maximum(o, 0.0)  # removes -1e-21 interpolation noise where a target point sits on a source node
            out[v] = o.astype(np.float32)
            assert not np.isnan(out[v]).any(), f'{year}-{month:02d}: NaN in output {v}'
            if v in FLUX:
                assert np.abs(out[v]).max() < 1500, f'{year}-{month:02d}: |{v}| max {np.abs(out[v]).max()} W m-2'

        for k, t in enumerate(times):
            name = f'{t:%Y-%m-%d}_{HOUR_IDX[t.hour]}.h5'
            if not os.path.exists(f'{SRC}/{split}/{name}'):
                print(f'  skip {name}: not in {SRC}/{split}', flush=True)
                continue
            tmp = f'{DST}/{split}/.{name}.tmp'
            with h5py.File(tmp, 'w') as h:
                for v in VARS:
                    h.create_dataset(v, data=out[v][k], dtype=np.float32)
            os.replace(tmp, f'{DST}/{split}/{name}')
            written.append(name)

        hours = np.array([t.hour for t in times])
        i, j = DELHI
        if land[i, j] == 0:  # only with --mask imdaa, whose LAND is 0 at that pixel
            cand = np.argwhere(land > 0)
            i, j = cand[np.abs(cand - DELHI).sum(1).argmin()]
        cyc = {h: float(out['sshf'][hours == h, i, j].mean()) for h in (6, 12, 18, 0)}
        print(f'  {year}-{month:02d}: {len(times)} steps; sshf at ({LAT[i]:.2f}N, {LON[j]:.2f}E) mean W m-2 at 06/12/18/00 UTC = '
              f'{cyc[6]:.1f} / {cyc[12]:.1f} / {cyc[18]:.1f} / {cyc[0]:.1f}; '
              f'land means: slhf {out["slhf"][:, land > 0].mean():.1f} sshf {out["sshf"][:, land > 0].mean():.1f} '
              f'swvl1 {out["swvl1"][:, land > 0].mean():.3f} lai_lv {out["lai_lv"][:, land > 0].mean():.2f}; '
              f'max|sshf| {np.abs(out["sshf"]).max():.0f} max|slhf| {np.abs(out["slhf"]).max():.0f}', flush=True)

    missing = sorted(set(expected) - set(written))
    extra = sorted(set(written) - set(expected))
    print(f'year {year}: wrote {len(written)} files, expected {len(expected)}, missing {len(missing)}, extra {len(extra)}')
    assert not missing and not extra, f'missing {missing[:5]} extra {extra[:5]}'
    print(f'gap fills (var, pixels, steps): {gap_log}', flush=True)
    print(f'YEAR {year} OK', flush=True)


if __name__ == '__main__':
    main()
