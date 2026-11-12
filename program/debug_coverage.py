"""
debug_coverage.py - Kiem tra nhanh: trong toan bo 1 thu muc du lieu, cac
specular point thuc su bay qua khu vuc nao (khong loc theo shapefile), de
biet du lieu co bao gio cham toi dai kinh do Viet Nam (102-115E) hay khong.
Dung de debug truoc khi nghi ngo shapefile sai.
"""
import sys
from pathlib import Path
import numpy as np
from read_ddm import get_specular_table

data_dir = Path(sys.argv[1])
hdf_files = sorted(data_dir.rglob("*.HDF")) + sorted(data_dir.rglob("*.hdf"))
hdf_files = sorted(set(hdf_files))
print(f"Tim thay {len(hdf_files)} file")

all_lon = []
all_lat = []
for fp in hdf_files:
    try:
        t = get_specular_table(fp)
        all_lon.append(t["sp_lon_180"].to_numpy())
        all_lat.append(t["sp_lat"].to_numpy())
    except Exception as e:
        print(f"  Loi doc {fp}: {e}")

lon = np.concatenate(all_lon)
lat = np.concatenate(all_lat)
print(f"Tong so scan: {len(lon)}")
print(f"Lon180 range toan bo: {lon.min():.2f} -> {lon.max():.2f}")
print(f"Lat range toan bo: {lat.min():.2f} -> {lat.max():.2f}")

# Kiem tra co diem nao trong dai kinh do Viet Nam khong (khong quan tam vi do)
vn_lon_mask = (lon >= 102) & (lon <= 115)
print(f"So diem co kinh do trong dai Viet Nam (102-115E), bat ke vi do: {vn_lon_mask.sum()}")
if vn_lon_mask.sum() > 0:
    vn_lat = lat[vn_lon_mask]
    print(f"  Vi do cua cac diem nay: min={vn_lat.min():.2f}, max={vn_lat.max():.2f}")
    dl_mask = (lat[vn_lon_mask] >= 8) & (lat[vn_lon_mask] <= 24)
    print(f"  Trong so do, so diem co vi do trong dai Viet Nam (8-24N): {dl_mask.sum()}")
