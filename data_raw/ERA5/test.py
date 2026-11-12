"""
check_header.py

Kiem tra 4-8 byte dau tien cua file de xac dinh dinh dang THAT SU cua file,
khong phu thuoc vao duoi ten file (.nc co the khong phai NetCDF that).
"""

# ==== SUA DUONG DAN NAY CHO DUNG FILE BAN MUON KIEM TRA ====
FILE_PATH = r"F:\Project\CyGNSS\data_raw\ERA5Land_monthly\era5land_monthly_202401.nc"
# =============================================================

with open(FILE_PATH, "rb") as f:
    header = f.read(8)

print(f"File: {FILE_PATH}")
print(f"8 byte dau tien (raw)  : {header}")
print(f"8 byte dau tien (hex)  : {header.hex()}")
print()

# Doi chieu voi cac "magic number" dinh dang pho bien
if header[:4] == b"PK\x03\x04":
    print(">> KET LUAN: Day la file ZIP (khong phai NetCDF that).")
    print("   CDS da tra ve mot file zip chua ben trong nhieu file .nc rieng le,")
    print("   nhung van dat ten .nc ben ngoai. Can giai nen truoc khi dung.")
elif header[:3] == b"CDF":
    print(">> KET LUAN: Day la file NetCDF3 that (classic format).")
    print("   Neu ArcGIS/xarray van khong mo duoc, kha nang file bi tai do dang/hong.")
elif header[:4] == b"\x89HDF":
    print(">> KET LUAN: Day la file NetCDF4/HDF5 that.")
    print("   Neu xarray bao loi khong mo duoc, kiem tra file co bi cat cut")
    print("   giua chung khong (vi du do bi ngat khi dang tai, dung luong bat")
    print("   thuong nho so voi cac file thang khac).")
else:
    print(">> KET LUAN: Khong khop dinh dang nao trong danh sach da biet.")
    print("   Gui lai ket qua hex nay de kiem tra them.")