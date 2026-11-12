"""
filter_specular_points_by_extent.py
------------------------------------
Muc dich:
  1. Doc extent (4 diem goc bounding box) tu 1 shapefile vung nghien cuu.
  2. Quet toan bo file .HDF (thuc chat la HDF5) trong 1 thu muc (va cac
     thu muc con - vi du 10 order NSMC), lay Sp_lat/Sp_lon cua tung file.
  3. Loc cac diem specular nam trong vung:
       - Buoc 1 (bbox): loc nhanh theo 4 diem goc extent (dung nhu yeu cau).
       - Buoc 2 (polygon that): trong so diem da qua bbox, kiem tra lai
         bang shapely xem co thuc su nam trong polygon shapefile khong.
         Day la quy uoc chuan cua du an (khong dung bbox xap xi lam ket
         qua cuoi cung) - xem BBOX_ONLY ben duoi neu muon tat buoc nay.
  4. Xuat:
       - CSV danh sach diem da loc (co ca cot in_bbox va in_polygon)
       - Anh PNG: ranh gioi vung + cac diem da loc
       - Anh PNG: bieu do cot so diem loc duoc theo tung file HDF

LUU Y HOC THUAT:
  - Day la buoc tien xu ly khong gian (Pass 1 - chi doc lat/lon), chua
    phai ket qua nghien cuu (chua co SNR/reflectivity/soil moisture).
  - Neu shapefile co CRS khac EPSG:4326 (vi du UTM 48N/EPSG:32648), script
    tu dong reproject ve EPSG:4326 truoc khi so sanh voi lat/lon (do/vi).
"""

import os
import glob

import h5py
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import matplotlib.pyplot as plt

# ============================ CONFIG ============================
# TODO: sua lai cho dung may/duong dan cua ban
HDF_FOLDER = r"F:\Project\CyGNSS\data_raw"          # thu muc chua cac order (co the co thu muc con)
SHAPEFILE_PATH = r"F:\Project\CyGNSS\data_raw\Đắk Lắk (tỉnh thành) - 34\Đắk Lắk (tỉnh thành) - 34.shp"       # shapefile vung nghien cuu
OUTPUT_DIR = r"output"

# Duong dan bien trong file HDF (da xac nhan tu Variable_Dictionary that)
LAT_PATH = "/Specular/Sp_lat"
LON_PATH = "/Specular/Sp_lon"

# FY-3 dung quy uoc kinh do 0-360 do -> phai chuyen ve -180/180 de so voi shapefile
LON_IS_0_360 = True

# False (mac dinh, DUNG QUY UOC DU AN): bbox chi la loc so bo, ket qua cuoi
#   phai qua kiem tra polygon that.
# True: chi dung bbox (dung sat yeu cau ban dau, nhung co the lay du diem
#   ngoai ranh gioi that o cac goc tinh lom/loi).
BBOX_ONLY = False

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ===================== 1. Doc extent tu shapefile =====================
def get_shapefile_extent(shp_path):
    gdf = gpd.read_file(shp_path)

    # Dam bao he toa do la geographic (do/vi) truoc khi so sanh voi Sp_lat/Sp_lon
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        print(f"[INFO] Shapefile CRS = {gdf.crs} -> reproject ve EPSG:4326")
        gdf = gdf.to_crs(epsg=4326)

    minx, miny, maxx, maxy = gdf.total_bounds
    corners = [
        (minx, miny),  # goc duoi-trai
        (minx, maxy),  # goc tren-trai
        (maxx, maxy),  # goc tren-phai
        (maxx, miny),  # goc duoi-phai
    ]

    try:
        boundary_geom = gdf.union_all()  # geopandas moi
    except AttributeError:
        boundary_geom = gdf.unary_union  # geopandas cu

    return corners, (minx, miny, maxx, maxy), boundary_geom, gdf


# ===================== 2. Doc lat/lon tu 1 file HDF =====================
def read_lat_lon(hdf_path):
    with h5py.File(hdf_path, "r") as f:
        lat = f[LAT_PATH][:]
        lon = f[LON_PATH][:]
    if LON_IS_0_360:
        lon = ((lon + 180) % 360) - 180
    return np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)


# ===================== 3. Loc diem theo bbox + polygon =====================
def filter_points(lat, lon, bbox, boundary_geom, bbox_only=False):
    minx, miny, maxx, maxy = bbox
    in_bbox = (lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy)

    if bbox_only:
        return in_bbox, in_bbox.copy()

    in_polygon = np.zeros_like(in_bbox, dtype=bool)
    for i in np.where(in_bbox)[0]:
        in_polygon[i] = boundary_geom.contains(Point(lon[i], lat[i]))
    return in_bbox, in_polygon


# ===================== 4. Pipeline chinh =====================
def main():
    corners, bbox, boundary_geom, gdf = get_shapefile_extent(SHAPEFILE_PATH)

    print("4 diem goc extent (lon, lat):")
    for c in corners:
        print(f"  {c}")
    print(f"Bbox (minx, miny, maxx, maxy) = {bbox}\n")

    hdf_files = sorted(
        glob.glob(os.path.join(HDF_FOLDER, "**", "*.HDF"), recursive=True)
        + glob.glob(os.path.join(HDF_FOLDER, "**", "*.hdf"), recursive=True)
    )
    print(f"Tim thay {len(hdf_files)} file HDF trong {HDF_FOLDER}\n")

    rows = []
    per_file_count = []

    for fp in hdf_files:
        fname = os.path.basename(fp)
        try:
            lat, lon = read_lat_lon(fp)
        except KeyError:
            print(f"  [SKIP] {fname}: khong tim thay {LAT_PATH} / {LON_PATH}")
            continue
        except OSError as e:
            print(f"  [SKIP] {fname}: loi doc file ({e})")
            continue

        in_bbox, in_polygon = filter_points(lat, lon, bbox, boundary_geom, BBOX_ONLY)
        mask_final = in_bbox if BBOX_ONLY else in_polygon
        n_filtered = int(mask_final.sum())
        per_file_count.append((fname, n_filtered))

        for i in np.where(mask_final)[0]:
            rows.append(
                {
                    "file": fname,
                    "point_index": int(i),
                    "lat": float(lat[i]),
                    "lon": float(lon[i]),
                    "in_bbox": bool(in_bbox[i]),
                    "in_polygon": bool(in_polygon[i]),
                }
            )
        print(f"  {fname}: {len(lat)} diem tho -> {n_filtered} diem trong vung")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR, "filtered_specular_points.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\nDa ghi {len(df)} diem vao: {csv_path}")

    # ---------------- Anh: ranh gioi + diem da loc ----------------
    fig, ax = plt.subplots(figsize=(8, 8))
    gdf.boundary.plot(ax=ax, color="black", linewidth=1)
    if not df.empty:
        ax.scatter(
            df["lon"], df["lat"],
            s=10, color="black", zorder=3,
            label=f"Specular points trong vung (n={len(df)})",
        )
    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.set_title("Specular points loc theo extent shapefile")
    ax.set_aspect("equal")
    ax.legend()
    map_path = os.path.join(OUTPUT_DIR, "filtered_points_map.png")
    fig.savefig(map_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Da luu anh ban do: {map_path}")

    # ---------------- Bieu do cot: so diem loc duoc / file ----------------
    # GIA DINH (chua duoc xac nhan): moi cot = 1 file HDF, gia tri = so diem
    # loc duoc trong file do. Neu ban muon nhom theo ngay/constellation thay
    # vi theo tung file, bao minh de sua lai cho dung parse_filename().
    if per_file_count:
        names, counts = zip(*per_file_count)
        fig2, ax2 = plt.subplots(figsize=(max(8, len(names) * 0.3), 5))
        ax2.bar(range(len(names)), counts, color="steelblue")
        ax2.set_xticks(range(len(names)))
        ax2.set_xticklabels(names, rotation=90, fontsize=6)
        ax2.set_ylabel("So diem trong vung")
        ax2.set_title("So specular points loc duoc theo tung file HDF")
        fig2.tight_layout()
        bar_path = os.path.join(OUTPUT_DIR, "filtered_points_per_file.png")
        fig2.savefig(bar_path, dpi=200)
        plt.close(fig2)
        print(f"Da luu bieu do cot: {bar_path}")


if __name__ == "__main__":
    main()
