"""
download_era5land_monthly.py

Muc dich
--------
Tai du lieu ERA5-Land (trung binh thang - monthly averaged reanalysis) tu
Copernicus Climate Data Store (CDS) cho vung nghien cuu Dak Lak / Phu Yen,
phuc vu:
    - Do am dat (validate ket qua GNSS-R soil moisture, tinh SMA/SMDI)
    - Nhiet do dat (bo tro phan tich, kiem tra dieu kien kho han)
    - Luong mua (doi chieu gian tiep voi chi so han)

Khung thoi gian: 01/2023 -> 07/2026 (lien tuc, gop ca giai doan so sanh
2023-2024 va giai doan chinh 01/2025-07/2026).

Bounding box: tinh tu shapefile buffer (DakLak-buffer.shp, +1.0 do) - day la
bbox dung de TAI, vi buffer da bao tron ranh gioi tinh goc. Bbox cua ranh
gioi tinh goc cung duoc tinh va IN RA / LUU LAI de dung cho buoc clip sau
nay (khong tai rieng, tranh nhan doi so luong request len CDS).

YEU CAU TRUOC KHI CHAY
-----------------------
1. Cai dat thu vien:
       pip install cdsapi geopandas shapely
2. Dang ky tai khoan CDS (https://cds.climate.copernicus.eu) va tao file
   cau hinh ~/.cdsapirc (Windows: C:\\Users\\<ten_may>\\.cdsapirc) voi noi dung:

       url: https://cds.climate.copernicus.eu/api
       key: <UID>:<API-KEY>

   (Lay UID va API-KEY tu trang profile cua tai khoan CDS.)
3. Chinh cac duong dan trong CONFIG ben duoi cho khop may cua ban.

LUU Y VE DON VI / BAN CHAT BIEN
--------------------------------
- volumetric_soil_water_layer_1: do am dat lop mat (~0-7cm), don vi m3/m3.
  Day la bien GAN NHAT ve mat vat ly voi do sau ma tin hieu GNSS-R phan xa
  nhay cam toi (surface soil moisture) -> dung lam THAM CHIEU/VALIDATE cho
  ket qua nghich tu bistatic radar equation, KHONG PHAI la input cho mo hinh
  nghich (mo hinh nghich dung DDM/SNR that).
- soil_temperature_level_1: nhiet do dat lop mat, don vi Kelvin.
- total_precipitation: day la san pham "monthly averaged reanalysis" nen gia
  tri tra ve la TRUNG BINH LUONG MUA TICH LUY HANG NGAY trong thang, don vi
  met nuoc/ngay. De ra luong mua TICH LUY CA THANG (mm/thang), can nhan them:
        total_precip_mm_thang = gia_tri_m_ngay * so_ngay_trong_thang * 1000
  Buoc quy doi nay KHONG lam trong script nay - lam khi doc file .nc de
  phan tich (ghi ro trong code doc du lieu, tranh nham don vi).

Script nay CHI TAI DU LIEU - khong xu ly/quy doi don vi, khong clip theo
polygon that (chi dung bounding box). Buoc clip chinh xac theo ranh gioi
tinh se lam o script phan tich rieng (dung rioxarray.clip voi shapefile
goc), vi CDS API khong nhan polygon truc tiep.
"""

import os
import time
import calendar
import zipfile
from pathlib import Path

import cdsapi
import geopandas as gpd

# Magic bytes cua file ZIP - dung de phat hien CDS tra ve zip gia dang .nc
# (van de da biet cua ha tang moi CDS khi request nhieu bien cung luc)
ZIP_MAGIC = b"PK\x03\x04"


def is_zip_file(path) -> bool:
    """Kiem tra 4 byte dau file de biet day co phai file ZIP that hay khong,
    khong phu thuoc vao duoi ten file."""
    with open(path, "rb") as f:
        header = f.read(4)
    return header == ZIP_MAGIC

# ============================== CONFIG ==================================

# Shapefile buffer (+1.0 do) - DUNG BBOX NAY DE TAI
SHAPEFILE_BUFFER = r"F:\Project\CyGNSS\data_raw\ERA5\shapefile\DakLak-buffer.shp"

# Shapefile ranh gioi tinh goc (Dak Lak / Phu Yen) - CHI de tinh bbox tham
# khao, luu lai phuc vu clip sau nay, KHONG dung de tai
SHAPEFILE_CORE = r"F:\Project\CyGNSS\data_raw\ERA5\shapefile\DakLak.shp"

# Thu muc luu file .nc dau ra, moi thang mot file
OUTPUT_FOLDER = r"F:\Project\CyGNSS\data_raw\ERA5Land_monthly"

# Cac giai doan can tai (nam_bat_dau, thang_bat_dau, nam_ket_thuc, thang_ket_thuc)
# Gop lien tuc ca giai doan so sanh va giai doan chinh
PERIODS = [
    (2023, 1, 2024, 12),   # giai doan so sanh
    (2025, 1, 2026, 7),    # giai doan chinh
]

# Bien can tai
VARIABLES = [
    "volumetric_soil_water_layer_1",
    "soil_temperature_level_1",
    "total_precipitation",
]

# So lan thu lai neu request loi (mang, timeout tu phia CDS)
MAX_RETRIES = 3
RETRY_WAIT_SECONDS = 30

# ==========================================================================


def get_bbox_from_shapefile(shapefile_path: str, round_decimals: int = 2):
    """
    Doc shapefile va tra ve bounding box theo dinh dang CDS API:
    [North, West, South, East]  (lat_max, lon_min, lat_min, lon_max)

    Lam tron nhe theo round_decimals de tranh loi do sai so toa do rat nho
    lam bbox khong khop khi doi chieu bang tay.
    """
    gdf = gpd.read_file(shapefile_path)

    # Dam bao CRS la EPSG:4326 (lat/lon) - CDS API yeu cau toa do dia ly
    if gdf.crs is None:
        raise ValueError(
            f"Shapefile {shapefile_path} khong co CRS. "
            "Kiem tra lai file .prj di kem truoc khi chay."
        )
    if gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    minx, miny, maxx, maxy = gdf.total_bounds  # (lon_min, lat_min, lon_max, lat_max)

    north = round(maxy, round_decimals)
    south = round(miny, round_decimals)
    west = round(minx, round_decimals)
    east = round(maxx, round_decimals)

    return [north, west, south, east]


def generate_year_months(periods):
    """
    Sinh danh sach (year, month) lien tuc tu danh sach cac giai doan.
    """
    year_months = []
    for start_year, start_month, end_year, end_month in periods:
        y, m = start_year, start_month
        while (y, m) <= (end_year, end_month):
            year_months.append((y, m))
            m += 1
            if m > 12:
                m = 1
                y += 1
    return year_months


def download_month(client: cdsapi.Client, year: int, month: int, bbox, output_folder: str):
    """
    Tai du lieu ERA5-Land trung binh thang cho 1 (year, month).

    CDS (ha tang moi) khi request nhieu bien cung luc (o day la 3 bien:
    swvl1/stl1/tp) thuong tra ve MOT FILE ZIP chua ben trong nhieu file .nc
    rieng le theo tung bien - nhung van luu duoi ".nc" ben ngoai, de gay
    nham lan. Ham nay tu dong phat hien va giai nen truong hop nay:

    - Neu file tai ve la ZIP that -> giai nen vao thu muc rieng
      era5land_monthly_{year}{month}/ (chua cac file .nc con ben trong,
      moi file 1 bien), roi xoa file zip tam.
    - Neu file tai ve la NetCDF that (khong bi CDS dong goi zip) -> giu
      nguyen 1 file .nc duy nhat nhu binh thuong.

    Bo qua (resume) neu ket qua cuoi cung (file don hoac thu muc) da ton tai.
    """
    month_str = f"{month:02d}"
    single_name = f"era5land_monthly_{year}{month_str}.nc"
    single_path = Path(output_folder) / single_name
    folder_path = Path(output_folder) / f"era5land_monthly_{year}{month_str}"

    # Da co ket qua cuoi cung (dang file don hoac dang thu muc da giai nen)
    if single_path.exists() or (folder_path.exists() and any(folder_path.iterdir())):
        print(f"[SKIP] {year}-{month_str} da ton tai (file hoac thu muc), bo qua.")
        return

    # Tai ve file tam truoc, chua voi ket luan la .nc hay .zip
    tmp_path = Path(output_folder) / f"_tmp_{year}{month_str}.download"

    request = {
        "product_type": "monthly_averaged_reanalysis",
        "variable": VARIABLES,
        "year": str(year),
        "month": month_str,
        "time": "00:00",
        "area": bbox,  # [North, West, South, East]
        "format": "netcdf",
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"[TAI] {year}-{month_str} (lan thu {attempt}/{MAX_RETRIES})...")
            client.retrieve(
                "reanalysis-era5-land-monthly-means",
                request,
                str(tmp_path),
            )

            if is_zip_file(tmp_path):
                print(f"  [PHAT HIEN] {year}-{month_str}: CDS tra ve dang ZIP "
                      "(nhieu bien) -> giai nen.")
                folder_path.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(tmp_path, "r") as zf:
                    zf.extractall(folder_path)
                tmp_path.unlink()  # xoa file zip tam
                extracted = list(folder_path.iterdir())
                print(f"  [XONG] Da giai nen {len(extracted)} file vao "
                      f"{folder_path.name}\\ : "
                      f"{[p.name for p in extracted]}")
            else:
                tmp_path.rename(single_path)
                print(f"  [XONG] {single_name} (NetCDF don, khong bi dong goi zip)")

            return
        except Exception as e:
            err_text = str(e)

            # Loi 403 do chua accept license la loi CAU HINH TAI KHOAN,
            # khong phai loi mang/tam thoi -> retry vo ich, dung ngay lap tuc
            # va bao nguoi dung xu ly truoc khi chay lai toan bo script.
            if "required licences not accepted" in err_text or "403" in err_text:
                print(f"[LOI CAU HINH] {year}-{month_str}: Tai khoan CDS chua "
                      "accept license cho dataset nay.")
                print("  => Vao link duoc neu trong thong bao loi ben duoi, "
                      "bam Accept, roi chay lai script (cac thang da tai "
                      "se duoc bo qua nho co che resume).")
                print(f"  Chi tiet loi goc: {err_text}")
                raise SystemExit(
                    "Dung script: can accept license CDS truoc khi tiep tuc."
                )

            # Don file tam bi loi/do dang truoc khi thu lai, tranh nham lan
            # voi lan tai sau
            if tmp_path.exists():
                tmp_path.unlink()

            print(f"[LOI] {year}-{month_str}: {e}")
            if attempt < MAX_RETRIES:
                print(f"       Thu lai sau {RETRY_WAIT_SECONDS}s...")
                time.sleep(RETRY_WAIT_SECONDS)
            else:
                print(f"[BO QUA] {year}-{month_str} sau {MAX_RETRIES} lan loi. "
                      "Kiem tra lai request nay thu cong sau.")


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print("=== Buoc 1: Tinh bounding box tu shapefile ===")
    bbox_buffer = get_bbox_from_shapefile(SHAPEFILE_BUFFER)
    print(f"Bbox buffer (dung de TAI)      : {bbox_buffer}  [N, W, S, E]")

    try:
        bbox_core = get_bbox_from_shapefile(SHAPEFILE_CORE)
        print(f"Bbox ranh gioi goc (chi tham khao, de clip sau): {bbox_core}")
    except Exception as e:
        bbox_core = None
        print(f"[CANH BAO] Khong doc duoc shapefile ranh gioi goc: {e}")
        print("           Bo qua buoc nay, van tiep tuc tai theo bbox buffer.")

    # Luu lai bbox tham khao ra file text de dung cho buoc clip sau nay,
    # khong can chay lai geopandas moi lan phan tich
    bbox_info_path = Path(OUTPUT_FOLDER) / "bbox_reference.txt"
    with open(bbox_info_path, "w", encoding="utf-8") as f:
        f.write(f"Bbox buffer (dung de tai)      [N, W, S, E]: {bbox_buffer}\n")
        f.write(f"Bbox ranh gioi goc (de clip sau) [N, W, S, E]: {bbox_core}\n")
    print(f"Da luu thong tin bbox tai: {bbox_info_path}")

    print("\n=== Buoc 2: Sinh danh sach thang can tai ===")
    year_months = generate_year_months(PERIODS)
    print(f"Tong so thang can tai: {len(year_months)} "
          f"(tu {year_months[0][0]}-{year_months[0][1]:02d} "
          f"den {year_months[-1][0]}-{year_months[-1][1]:02d})")

    print("\n=== Buoc 3: Tai du lieu tung thang ===")
    client = cdsapi.Client()
    for year, month in year_months:
        download_month(client, year, month, bbox_buffer, OUTPUT_FOLDER)

    print("\n=== HOAN TAT ===")
    print(f"Kiem tra thu muc: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()