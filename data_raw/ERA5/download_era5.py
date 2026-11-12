""" Buoc 1: Dowload du lieu ERA5-Land cho vung Dak Lak, Viet Nam, theo bounding box cua shapefile DakLak.shp.
Cac tham so co the sua lai de download cho vung/nam/thang khac
Lenh chạy
    python download_era5.py"""

from pathlib import Path
from datetime import date
import calendar
import json
import cdsapi
import geopandas as gpd


# ============================================================
# CONFIGURATION
# ============================================================

SHAPEFILE = Path(r"F:\Project\CyGNSS\data_raw\ERA5\shapefile\DakLak.shp")

OUTPUT_DIR = Path(r"F:\Project\CyGNSS\data_raw\ERA5\data\raw")

START_YEAR = 2026
START_MONTH = 6

END_YEAR = 2026
END_MONTH = 7

VARIABLES = [
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
    "volumetric_soil_water_layer_4",

    "soil_temperature_level_1",
    "soil_temperature_level_2",

    "2m_temperature",
    "2m_dewpoint_temperature",

    "10m_u_component_of_wind",
    "10m_v_component_of_wind",

    "surface_pressure",

    "total_precipitation",
]


# ============================================================
# READ SHAPEFILE
# ============================================================

def get_bbox(shapefile):

    print("Reading shapefile:")
    print(shapefile)

    gdf = gpd.read_file(shapefile)

    if gdf.empty:
        raise ValueError("Shapefile is empty.")

    print("Original CRS:", gdf.crs)

    if gdf.crs is None:
        raise ValueError(
            "Shapefile does not contain CRS information."
        )

    gdf = gdf.to_crs("EPSG:4326")

    minx, miny, maxx, maxy = gdf.total_bounds

    print("\nBounding box:")
    print("West :", minx)
    print("South:", miny)
    print("East :", maxx)
    print("North:", maxy)

    return [
        maxy,   # North
        minx,   # West
        miny,   # South
        maxx    # East
    ]


# ============================================================
# GENERATE DATE RANGE
# ============================================================

def generate_months():

    result = []

    year = START_YEAR
    month = START_MONTH

    while True:

        result.append((year, month))

        if year == END_YEAR and month == END_MONTH:
            break

        month += 1

        if month > 12:
            month = 1
            year += 1

    return result


# ============================================================
# GENERATE DAYS
# ============================================================

def get_days(year, month):

    n_days = calendar.monthrange(year, month)[1]

    return [
        f"{day:02d}"
        for day in range(1, n_days + 1)
    ]


# ============================================================
# GENERATE HOURS
# ============================================================

def get_hours():

    return [
        f"{hour:02d}:00"
        for hour in range(24)
    ]


# ============================================================
# DOWNLOAD ONE MONTH
# ============================================================

def download_month(client, bbox, year, month):

    month_string = f"{month:02d}"

    output_dir = (
        OUTPUT_DIR
        / str(year)
        / month_string
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir
        / f"ERA5Land_{year}{month_string}.nc"
    )

    if output_file.exists():

        print(
            f"\nSKIP: {output_file}"
        )

        return

    days = get_days(
        year,
        month
    )

    hours = get_hours()

    request = {

        "variable": VARIABLES,

        "year": str(year),

        "month": month_string,

        "day": days,

        "time": hours,

        "data_format": "netcdf",

        "download_format": "unarchived",

        "area": bbox,
    }

    print("\n" + "=" * 70)

    print(
        f"Downloading ERA5-Land "
        f"{year}-{month_string}"
    )

    print("=" * 70)

    print("Output:")
    print(output_file)

    client.retrieve(
        "reanalysis-era5-land",
        request,
        str(output_file)
    )

    print("\nDownload completed.")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("ERA5-LAND DOWNLOADER")
    print("=" * 70)

    bbox = get_bbox(
        SHAPEFILE
    )

    print("\nInitializing CDS API...")

    client = cdsapi.Client()

    months = generate_months()

    print(
        f"\nTotal months: {len(months)}"
    )

    for year, month in months:

        try:

            download_month(
                client,
                bbox,
                year,
                month
            )

        except Exception as e:

            print(
                "\nERROR:"
            )

            print(e)

            print(
                "\nThe program will continue "
                "with the next month."
            )


if __name__ == "__main__":

    main()