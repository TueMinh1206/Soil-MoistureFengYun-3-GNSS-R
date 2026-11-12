"""
Gop chuc nang cua list_orders_summary.py + extract_hdf5_coordinates.py

Muc dich:
    - Tu dong duyet qua TAT CA cac order (thu muc con) trong DATA_ROOT
      (khong can sua INPUT_FOLDER va chay tay tung order nhu truoc).
    - Voi moi file .HDF: doc ten file de xac dinh ve tinh (FY3E/F/G/H) va ngay,
      dong thoi doc Sp_lat/Sp_lon THO (chua loc theo polygon nao ca).
    - Ghi ra:
        1) Mot file CSV chi tiet cho MOI order (giong dinh dang coordinates_*.csv
           cu, nhung co them cot 'satellite' va 'date' lay tu ten file).
        2) Mot file CSV tong hop (orders_summary.csv): moi dong la 1 order,
           gom so file, danh sach ve tinh xuat hien, danh sach ngay xuat hien,
           tong so diem toa do hop le.

    Day la buoc DEBUG can thiet truoc khi ket luan ve van de "0 diem sau khi
    loc polygon" - vi da phat hien bo du lieu thuc te lan nhieu the he ve tinh
    (FY-3E/F/G/H) va nhieu khoang thoi gian khac nhau, khong dong nhat nhu
    gia dinh ban dau (10 order deu FY-3F, 01-14/07/2026).

Lenh chay:
    python extract_and_summarize_orders.py
"""

import re
import csv
from pathlib import Path

import h5py
import numpy as np


# ============================================================
# CAU HINH
# ============================================================

# Thu muc goc chua TAT CA cac order (moi order la 1 thu muc con)
DATA_ROOT = r"F:\data\Fengyun"

# Thu muc luu ket qua
OUTPUT_FOLDER = r"F:\Project\CyGNSS\output"

# Dataset toa do trong file GNOS-R (nhom Specular)
LAT_PATH = "Specular/Sp_lat"
LON_PATH = "Specular/Sp_lon"

# Cac phan mo rong duoc phep doc (FY-3 dung .HDF, khong phai .HDF5)
HDF_EXTENSIONS = {".hdf", ".h5", ".hdf5"}

# Mau ten file GNOS-R chuan de tach ve tinh / ngay / gio / ma GNSS
# Vi du: FY3H_GNOSR_ORBT_L1_20260701_0041_RFLC5_V0.HDF
FILENAME_PATTERN = re.compile(
    r"(?P<sat>FY3[A-Z])_GNOSR_ORBT_L1_(?P<date>\d{8})_(?P<time>\d{4})_"
    r"(?P<code>RFL[A-Z]\d)_V\d\.HDF",
    re.IGNORECASE,
)

# ============================================================


def parse_filename(filename):
    """
    Tach thong tin ve tinh / ngay / gio / ma GNSS tu ten file.

    Neu ten file khong khop mau chuan, tra ve None cho tung truong
    (khong raise loi - de khong lam gian doan qua trinh quet).
    """
    m = FILENAME_PATTERN.match(filename)
    if m:
        return {
            "satellite": m.group("sat").upper(),
            "date": m.group("date"),
            "time": m.group("time"),
            "gnss_code": m.group("code").upper(),
        }
    return {
        "satellite": None,
        "date": None,
        "time": None,
        "gnss_code": None,
    }


def is_valid_coordinate(lat, lon):
    """Kiem tra mot cap toa do co hop le hay khong."""
    if not np.isfinite(lat) or not np.isfinite(lon):
        return False
    if lat < -90 or lat > 90:
        return False
    # FY-3 dung kinh do quy uoc 0-360
    if lon < 0 or lon > 360:
        return False
    return True


def extract_coordinates(hdf_file):
    """Doc toan bo Sp_lat/Sp_lon tho tu mot file HDF (khong loc gi ca)."""
    with h5py.File(hdf_file, "r") as f:
        if LAT_PATH not in f:
            raise KeyError(f"Khong tim thay dataset: {LAT_PATH}")
        if LON_PATH not in f:
            raise KeyError(f"Khong tim thay dataset: {LON_PATH}")

        latitude = np.asarray(f[LAT_PATH][:], dtype=float)
        longitude = np.asarray(f[LON_PATH][:], dtype=float)

    return latitude, longitude


def find_hdf_files(folder):
    """Tim tat ca file HDF trong 1 thu muc (khong de quy vao thu muc con)."""
    folder = Path(folder)
    files = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in HDF_EXTENSIONS
    ]
    files.sort()
    return files


def find_order_dirs(data_root):
    """Tim tat ca thu muc order (thu muc con cap 1) trong DATA_ROOT."""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Khong tim thay thu muc: {data_root}")
    return sorted([d for d in root.iterdir() if d.is_dir()])


def process_order(order_dir, output_folder):
    """
    Xu ly mot order: doc tat ca file HDF, trich xuat toa do tho,
    ghi ra CSV chi tiet. Tra ve dict thong ke de dung cho bang tong hop.
    """
    hdf_files = find_hdf_files(order_dir)

    output_csv = Path(output_folder) / f"coordinates_{order_dir.name}.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    satellites_seen = set()
    dates_seen = set()
    total_points = 0
    total_valid = 0
    total_invalid = 0
    total_error_files = 0

    print("=" * 70)
    print(f"ORDER: {order_dir.name}")
    print(f"  So file .HDF tim thay: {len(hdf_files)}")
    print("=" * 70)

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "order_dir", "file_name", "satellite", "date",
            "sample_index", "latitude", "longitude",
        ])

        for file_index, hdf_file in enumerate(hdf_files, start=1):
            meta = parse_filename(hdf_file.name)
            if meta["satellite"]:
                satellites_seen.add(meta["satellite"])
            if meta["date"]:
                dates_seen.add(meta["date"])

            print(f"  [{file_index}/{len(hdf_files)}] {hdf_file.name}", end=" ")

            try:
                latitude, longitude = extract_coordinates(hdf_file)

                if len(latitude) != len(longitude):
                    print("-> [ERROR] Lat/Lon khac chieu dai")
                    total_error_files += 1
                    continue

                n_points = len(latitude)
                total_points += n_points

                n_valid_this_file = 0
                for i in range(n_points):
                    lat, lon = latitude[i], longitude[i]
                    if is_valid_coordinate(lat, lon):
                        writer.writerow([
                            order_dir.name, hdf_file.name,
                            meta["satellite"], meta["date"],
                            i, f"{lat:.8f}", f"{lon:.8f}",
                        ])
                        total_valid += 1
                        n_valid_this_file += 1
                    else:
                        total_invalid += 1

                print(f"-> {n_valid_this_file} diem hop le")

            except Exception as e:
                print(f"-> [ERROR] {e}")
                total_error_files += 1

    print(f"  Tong diem hop le trong order nay: {total_valid}")
    print()

    return {
        "order_dir": order_dir.name,
        "n_files": len(hdf_files),
        "satellites": sorted(satellites_seen),
        "dates": sorted(dates_seen),
        "total_points_raw": total_points,
        "total_valid": total_valid,
        "total_invalid": total_invalid,
        "n_error_files": total_error_files,
        "output_csv": str(output_csv),
    }


def write_summary(all_stats, output_folder):
    """Ghi bang tong hop tat ca order ra 1 file CSV + in ra man hinh."""
    summary_csv = Path(output_folder) / "orders_summary.csv"

    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "order_dir", "n_files", "satellites", "dates",
            "total_points_raw", "total_valid", "total_invalid",
            "n_error_files", "output_csv",
        ])
        for s in all_stats:
            writer.writerow([
                s["order_dir"], s["n_files"],
                ";".join(s["satellites"]), ";".join(s["dates"]),
                s["total_points_raw"], s["total_valid"],
                s["total_invalid"], s["n_error_files"], s["output_csv"],
            ])

    print("=" * 70)
    print("BANG TONG HOP TAT CA ORDER")
    print("=" * 70)
    for s in all_stats:
        print(f"- {s['order_dir']}: {s['n_files']} file | "
              f"ve tinh={s['satellites']} | ngay={s['dates']} | "
              f"diem hop le={s['total_valid']}")
    print()
    print(f"Da luu bang tong hop: {summary_csv}")


def main():
    order_dirs = find_order_dirs(DATA_ROOT)
    print(f"Tim thay {len(order_dirs)} order trong {DATA_ROOT}\n")

    all_stats = []
    for order_dir in order_dirs:
        stats = process_order(order_dir, OUTPUT_FOLDER)
        all_stats.append(stats)

    write_summary(all_stats, OUTPUT_FOLDER)


if __name__ == "__main__":
    main()