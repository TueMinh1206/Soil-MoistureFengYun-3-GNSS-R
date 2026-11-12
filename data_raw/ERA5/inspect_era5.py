""" Buoc 2: Doc file NetCDF ERA5-Land da download, in ra thong tin cac bien va toa do.
Lenh chạy
    python inspect_era5.py"""


import xarray as xr

file = (
    "data/raw/2026/07/"
    "ERA5Land_202607.nc"
)

ds = xr.open_dataset(file)

print(ds)

print("\nVariables:")
for var in ds.data_vars:
    print(
        var,
        ds[var].dims,
        ds[var].shape
    )

print("\nCoordinates:")

for coord in ds.coords:
    print(
        coord,
        ds[coord].shape
    )

ds.close()