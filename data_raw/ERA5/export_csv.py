import xarray as xr
import pandas as pd

INPUT = (
    "data/netcdf/"
    "ERA5Land_DakLak_PhuYen_202607.nc"
)

OUTPUT = (
    "data/csv/"
    "ERA5Land_DakLak_PhuYen_202607.csv"
)

ds = xr.open_dataset(INPUT)

df = ds.to_dataframe().reset_index()

df.to_csv(
    OUTPUT,
    index=False
)

print(
    "Saved:",
    OUTPUT
)