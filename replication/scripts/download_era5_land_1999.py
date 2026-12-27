#!/usr/bin/env python3
# One small CDS request: ERA5-Land for 1999-12-31 at 12 and 18 UTC, same six variables and area as the
# monthly files. The 18 UTC step is the accumulation base that build_land_sidecar.py needs to difference the
# 2000-01-01 00 UTC fluxes. Saved under the same name pattern as the monthly files (zip containing data_0.nc
# is what CDS returns for download_format zip; the builder also accepts a plain netCDF file).
import os
import cdsapi

OUT = '/burg/glab/users/mck2199/IndiaWeatherBench/era5_land_cds/era5_land_hourly_1999_12.nc'
VARIABLES = ['volumetric_soil_water_layer_1', 'volumetric_soil_water_layer_2',
             'surface_latent_heat_flux', 'surface_sensible_heat_flux',
             'leaf_area_index_high_vegetation', 'leaf_area_index_low_vegetation']

if os.path.exists(OUT):
    print('already exists:', OUT)
    raise SystemExit(0)
tmp = OUT + '.part'
cdsapi.Client().retrieve('reanalysis-era5-land', {
    'variable': VARIABLES,
    'year': '1999', 'month': '12', 'day': ['31'],
    'time': ['12:00', '18:00'],
    'area': [38, 66, 6, 98],
    'data_format': 'netcdf',
    'download_format': 'zip',
}, tmp)
os.replace(tmp, OUT)
print('saved', OUT, os.path.getsize(OUT), 'bytes')
