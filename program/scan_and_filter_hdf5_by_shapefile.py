"""
Lenh chay: 
    python scan_and_filter_hdf5_by_shapefile.py

MUC DICH (Buoc 1 - loc o MUC FILE, khac voi scan_specular_index_batch.py
la loc o muc TUNG SPECULAR POINT):

Duyet toan bo file HDF5 (FY-3F/FY-3H GNOS-II L1 GNSS-R) trong mot thu muc
va cac thu muc con (vd: cac order Q.../A.../C... trong data_raw), doc toa do
specular point (Sp_lat, Sp_lon) tu group /Specular cua tung file, va loc ra
danh sach cac file CO IT NHAT MOT specular point nam trong ranh gioi vung
nghien cuu duoc chi dinh boi shapefile (.shp).

VI SAO CHI DOC TOA DO (khong doc Ddm_raw_data):
Ddm_raw_data co shape (122, 20, N) - rat lon (hang tram MB/file). Voi dataset
hang nghin file, doc het se tran RAM va rat cham. Sp_lat/Sp_lon la mang 1D
nho, du de xac dinh file nao "co ich" cho vung nghien cuu truoc khi doc sau
o Buoc 2.

VI SAO POINT-IN-POLYGON CHU KHONG PHAI BOUNDING BOX:
Ranh gioi tinh khong phai hinh chu nhat. Da tung gap truong hop 652 diem
nam trong bbox Viet Nam nhung 0 diem nam trong ranh gioi Dak Lak that.
Dung shapely + shapefile that de tranh false positive.

KET QUA: 1 file CSV liet ke tung file HDF5 kem so luong/ty le specular point
roi vao vung nghien cuu, de Penguin loc ra file nao can giu lai xu ly tiep.
"""

import os
import csv
import h5py
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
from shapely.prepared import prep

# ============================================================
# CONFIG - PENGUIN SUA LAI 3 DUONG DAN NAY TRUOC KHI CHAY
# ============================================================
INPUT_FOLDER = r"\\EphemerisNAS\homes\phucth\01. save_satellite_data\fengyun\A202608130850066379"                   # thu muc goc chua cac order (se duyet ca thu muc con)
SHAPEFILE_PATH = r"F:\Project\CyGNSS\data_raw\ERA5\shapefile\DakLak-buffer.shp"   # SUA LAI duong dan that toi shapefile Dak Lak/Phu Yen
OUTPUT_CSV = r"F:\Project\CyGNSS\output\matched_files.csv"

HDF5_EXTENSIONS = (".h5", ".hdf5", ".HDF5", ".H5")
SPECULAR_GROUP = "Specular"
LAT_VAR = "Sp_lat"
LON_VAR = "Sp_lon"
# ============================================================


def load_study_area(shapefile_path):
    """Doc shapefile, dam bao CRS la EPSG:4326, tra ve prepared geometry (test nhanh)."""
    gdf = gpd.read_file(shapefile_path)
    if gdf.crs is None:
        raise ValueError(
            f"Shapefile khong co CRS: {shapefile_path} - kiem tra file .prj co di kem khong."
        )
    if gdf.crs.to_epsg() != 4326:
        print(f"  Shapefile dang o CRS {gdf.crs} - dang chuyen sang EPSG:4326...")
        gdf = gdf.to_crs(epsg=4326)

    # union_all() thay the unary_union o cac ban geopandas moi (>=1.0)
    union_geom = gdf.union_all() if hasattr(gdf, "union_all") else gdf.unary_union
    return prep(union_geom)


def find_hdf5_files(root_folder):
    """Duyet de quy toan bo thu muc con, tra ve danh sach duong dan file HDF5."""
    matches = []
    for dirpath, _, filenames in os.walk(root_folder):
        for fn in filenames:
            if fn.endswith(HDF5_EXTENSIONS):
                matches.append(os.path.join(dirpath, fn))
    return matches


def read_specular_coords(h5_path):
    """
    Doc Sp_lat, Sp_lon tu group /Specular.
    Tra ve (lat_array, lon_array); tra ve (None, None) neu file loi hoac thieu bien
    (khong lam dung ca chuong trinh - chi bao qua file do va ghi log).
    """
    try:
        with h5py.File(h5_path, "r") as f:
            if SPECULAR_GROUP not in f:
                print(f"  [BO QUA] Khong co group /{SPECULAR_GROUP}: {h5_path}")
                return None, None
            grp = f[SPECULAR_GROUP]
            if LAT_VAR not in grp or LON_VAR not in grp:
                print(f"  [BO QUA] Thieu {LAT_VAR}/{LON_VAR}: {h5_path}")
                return None, None
            lat = np.asarray(grp[LAT_VAR][()]).ravel()
            lon = np.asarray(grp[LON_VAR][()]).ravel()
            return lat, lon
    except OSError as e:
        print(f"  [LOI DOC FILE] {h5_path}: {e}")
        return None, None


def count_points_in_area(lat, lon, prepared_geom):
    """Dem so specular point nam trong vung nghien cuu (point-in-polygon)."""
    if lat is None or lat.size == 0:
        return 0
    valid = np.isfinite(lat) & np.isfinite(lon)
    count = 0
    for la, lo in zip(lat[valid], lon[valid]):
        if prepared_geom.contains(Point(lo, la)):  # Point(x=lon, y=lat)
            count += 1
    return count


def main():
    print(f"Doc shapefile vung nghien cuu: {SHAPEFILE_PATH}")
    prepared_geom = load_study_area(SHAPEFILE_PATH)

    print(f"Duyet thu muc (de quy): {INPUT_FOLDER}")
    all_files = find_hdf5_files(INPUT_FOLDER)
    print(f"Tim thay {len(all_files)} file HDF5.\n")

    if not all_files:
        print("Khong tim thay file HDF5 nao - kiem tra lai INPUT_FOLDER.")
        return

    results = []
    for i, fpath in enumerate(all_files, start=1):
        lat, lon = read_specular_coords(fpath)
        n_total = 0 if lat is None else lat.size
        n_in_area = count_points_in_area(lat, lon, prepared_geom)
        matched = n_in_area > 0

        results.append({
            "file_path": fpath,
            "n_specular_total": n_total,
            "n_specular_in_area": n_in_area,
            "matched": matched,
        })

        status = "MATCH" if matched else "-"
        print(f"[{i}/{len(all_files)}] {os.path.basename(fpath)}: "
              f"{n_in_area}/{n_total} diem trong vung  {status}")

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["file_path", "n_specular_total", "n_specular_in_area", "matched"]
        )
        writer.writeheader()
        writer.writerows(results)

    n_matched = sum(r["matched"] for r in results)
    n_readable = sum(1 for r in results if r["n_specular_total"] > 0)
    print("\n" + "=" * 60)
    print(f"Tong so file HDF5:              {len(all_files)}")
    print(f"So file doc duoc toa do:        {n_readable}")
    print(f"So file CO diem trong vung:     {n_matched}")
    print(f"Ket qua chi tiet da luu:        {OUTPUT_CSV}")
    print("=" * 60)


if __name__ == "__main__":
    main()
