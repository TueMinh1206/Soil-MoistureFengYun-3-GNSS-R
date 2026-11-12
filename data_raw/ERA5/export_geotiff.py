import xarray as xr
import rioxarray

INPUT = (
    "data/netcdf/"
    "ERA5Land_DakLak_PhuYen_202607.nc"
)

OUTPUT = (
    "data/geotiff/"
    "SM_20260715_0600.tif"
)

ds = xr.open_dataset(INPUT)

sm = (
    ds["volumetric_soil_water_layer_1"]
)

target_time = "2026-07-15T06:00"

sm_one = sm.sel(
    valid_time=target_time,
    method="nearest"
)

sm_one = sm_one.rio.set_spatial_dims(
    x_dim="longitude",
    y_dim="latitude"
)

sm_one = sm_one.rio.write_crs(
    "EPSG:4326"
)

sm_one.rio.to_raster(
    OUTPUT
)

print(
    "Saved:",
    OUTPUT
)