""" Buoc 3: Doc file NetCDF ERA5-Land da download, cat theo shapefile DakLak.shp
 luu ket qua vao file NetCDF moi.
 Lenh chạy
    python process_era5.py"""


from pathlib import Path

import xarray as xr
import geopandas as gpd
import rioxarray


INPUT = Path(
    "data/raw/2026/07/"
    "ERA5Land_202607.nc"
)

SHAPEFILE = Path(
    "shapefile/daklak_phuyen.shp"
)

OUTPUT = Path(
    "data/netcdf/"
    "ERA5Land_DakLak_PhuYen_202607.nc"
)


def main():

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Opening NetCDF...")

    ds = xr.open_dataset(INPUT)

    print(ds)

    print("\nReading shapefile...")

    gdf = gpd.read_file(
        SHAPEFILE
    )

    gdf = gdf.to_crs(
        "EPSG:4326"
    )

    print(
        "CRS:",
        gdf.crs
    )

    # --------------------------------------------------------
    # Detect latitude / longitude names
    # --------------------------------------------------------

    if "latitude" in ds.coords:
        lat_name = "latitude"
    elif "lat" in ds.coords:
        lat_name = "lat"
    else:
        raise ValueError(
            "Latitude coordinate not found."
        )

    if "longitude" in ds.coords:
        lon_name = "longitude"
    elif "lon" in ds.coords:
        lon_name = "lon"
    else:
        raise ValueError(
            "Longitude coordinate not found."
        )

    # --------------------------------------------------------
    # Ensure spatial dimensions
    # --------------------------------------------------------

    ds = ds.rio.set_spatial_dims(
        x_dim=lon_name,
        y_dim=lat_name
    )

    ds = ds.rio.write_crs(
        "EPSG:4326"
    )

    # --------------------------------------------------------
    # Clip
    # --------------------------------------------------------

    print("\nClipping...")

    ds_clip = ds.rio.clip(
        gdf.geometry,
        gdf.crs,
        drop=True
    )

    print("\nClipped dataset:")

    print(ds_clip)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    print(
        "\nSaving:"
    )

    print(OUTPUT)

    ds_clip.to_netcdf(
        OUTPUT
    )

    ds.close()

    print(
        "\nDone."
    )


if __name__ == "__main__":
    main()