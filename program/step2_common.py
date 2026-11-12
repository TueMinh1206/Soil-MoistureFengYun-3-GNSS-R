"""
step2_common.py

Cau hinh + ham dung chung cho 3 notebook BUOC 2:
  02a_nbrcs_product.ipynb   - Huong 1: dung san pham NBRCS/SNR NSMC da xu ly
  02b_power_to_brcs.ipynb   - Huong 2: tu tinh Power -> BRCS -> NBRCS tu Ddm_raw_data
  02c_compare.ipynb         - So sanh ket qua 2 huong

DU LIEU: toan bo la DU LIEU THAT (FY-3 GNOS-II L1), chi gom cac diem specular
da loc theo extent 4 diem (bbox). Khong co du lieu synthetic/proxy o buoc nay.

CHI SUA PHAN "CAU HINH" BEN DUOI, roi chay lai cac notebook.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

# =====================================================================
# CAU HINH  (sua o day)
# =====================================================================

# Dung duong dan tuan tu theo workspace nay de tranh loi do path cu he thong khac.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PROGRAM_DIR = Path(__file__).resolve().parent

# CSV danh sach diem specular DA LOC theo extent (bbox 4 diem).
# Cot that trong file: file, point_index, lat, lon
INDEX_CSV = _PROGRAM_DIR / "outputs" / "filtered_specular_points_bbox.csv"

# Cot `file` trong CSV chi la TEN file (khong co duong dan) -> can thu muc goc chua cac file HDF.
# Code se tim de quy (rglob) trong thu muc nay. Neu muon chay voi du lieu khac,
# hay thay DATA_DIR thanh duong dan thu muc chua file HDF.
DATA_DIR = _PROJECT_ROOT / "data_raw"

# Anh xa ten cot trong INDEX_CSV -> ten chuan dung trong notebook.
COLUMN_MAP = {
    "file_path": "file",         # ten file HDF (se duoc doi thanh duong dan day du)
    "scan_index": "point_index", # chi so diem trong file - GIA DINH cung he chi so voi read_ddm (kiem tra o 02a)
    "lat": "lat",                # vi do specular point
    "lon": "lon",                # kinh do specular point
}
HDF_SUFFIXES = {".hdf", ".h5", ".hdf5"}

# Extent 4 diem (lon_min, lon_max, lat_min, lat_max) - dung de VE khung tren ban do.
# Dat None neu khong muon ve khung.
EXTENT = None  # vi du: (107.0, 109.5, 11.5, 14.5)

# Thu muc ket qua (CSV + PNG)
OUT_DIR = _PROGRAM_DIR / "step2_outputs"
RESULT_A_CSV = OUT_DIR / "result_A_nbrcs_product.csv"
RESULT_B_CSV = OUT_DIR / "result_B_power_to_brcs.csv"

# Gioi han so diem de chay thu / debug (None = chay het)
MAX_POINTS = None

# Huong 2: co tru nhieu nen (Ddm_noise_raw) truoc khi quy doi Power hay khong.
# True = giu nguyen hanh vi cua compute_snr_nbrcs.py hien tai.
SUBTRACT_NOISE = True

# Cua so tich phan NBRCS quanh bin specular: 3 delay x 5 Doppler (theo dinh nghia Ddm_sp_nbrcs)
DELAY_HALF_WINDOW = 1
DOPPLER_HALF_WINDOW = 2
# Gia dinh (CHUA xac nhan chinh thuc): hang 0 cua Ddm_effective_area = sp_row - 4
EFF_AREA_ROW_OFFSET = 4

DATA_LABEL = "DỮ LIỆU THẬT — FY-3 GNOS-II L1, điểm specular đã lọc theo extent"

# =====================================================================
# HAM DUNG CHUNG
# =====================================================================


def generation_from_path(path):
    """Suy ra the he FY-3 (E/F/G/H...) tu ten file. Khong tim thay -> 'unknown'.
    Dung de gan nhan the he trong moi bieu do (khong tron the he khi khong gan nhan)."""
    m = re.search(r"FY-?3([A-Z])", Path(str(path)).name.upper())
    return f"FY-3{m.group(1)}" if m else "unknown"


def _resolve_file_paths(df, data_dir):
    """Doi ten file -> duong dan day du bang cach tim de quy trong data_dir.
    Diem thuoc file khong tim thay se bi loai va duoc bao cao ro rang."""
    names = df["file_path"].unique()
    need_search = [n for n in names if not Path(n).exists()]
    lookup = {}
    if need_search:
        data_dir = Path(data_dir)
        if not data_dir.exists():
            raise FileNotFoundError(f"Khong thay DATA_DIR: {data_dir}. Sua DATA_DIR trong step2_common.py")
        lookup = {p.name.lower(): p for p in data_dir.rglob("*")
                  if p.is_file() and p.suffix.lower() in HDF_SUFFIXES}
    mapping = {}
    for n in names:
        mapping[n] = Path(n) if Path(n).exists() else lookup.get(Path(n).name.lower())
    missing = [n for n, p in mapping.items() if p is None]
    if missing:
        print(f"[CANH BAO] Khong tim thay {len(missing)} file trong {data_dir}:")
        for n in missing:
            print("   -", n)
    df = df.assign(file_name=df["file_path"])
    df["file_path"] = df["file_path"].map(lambda n: str(mapping[n]) if mapping[n] is not None else None)
    return df.dropna(subset=["file_path"])


def load_filtered_points(index_csv=INDEX_CSV, column_map=COLUMN_MAP, data_dir=DATA_DIR,
                         max_points=MAX_POINTS):
    """Doc danh sach diem da loc extent: chuan hoa ten cot, bo dong trung,
    doi ten file thanh duong dan day du, gan nhan the he."""
    index_csv = Path(index_csv)
    if not index_csv.exists():
        raise FileNotFoundError(f"Khong thay INDEX_CSV: {index_csv}. Sua INDEX_CSV trong step2_common.py")

    df = pd.read_csv(index_csv, encoding="utf-8-sig")   # utf-8-sig: bo BOM o dau file
    missing = [src for src in column_map.values() if src not in df.columns]
    if missing:
        raise KeyError(
            f"CSV thieu cot {missing}. Cac cot hien co: {list(df.columns)}. "
            f"Sua COLUMN_MAP trong step2_common.py cho khop."
        )

    inv = {src: std for std, src in column_map.items()}
    df = df[list(inv.keys())].rename(columns=inv).copy()
    df["scan_index"] = df["scan_index"].astype(int)
    df["lon"] = ((df["lon"] + 180) % 360) - 180  # chuan hoa ve -180..180
    df = df.dropna(subset=["lat", "lon"])

    # Bo dong trung: neu de nguyen, moi diem bi xu ly 2 lan -> N ao, thong ke bi sai
    n_before = len(df)
    df = df.drop_duplicates(subset=["file_path", "scan_index"]).reset_index(drop=True)
    if len(df) < n_before:
        print(f"[LUU Y] Da bo {n_before - len(df)} dong trung (file, point_index) trong CSV: "
              f"{n_before} -> {len(df)} diem duy nhat.")

    df = _resolve_file_paths(df, data_dir).reset_index(drop=True)
    df["generation"] = df["file_name"].map(generation_from_path)
    if max_points:
        df = df.head(int(max_points))
    return df


def iterate_points(points, func, desc="Dang xu ly"):
    """Chay func(file_path, scan_index) cho tung diem; gom loi thay vi dung ca batch.
    Tra ve (DataFrame ket qua, list loi)."""
    try:
        from tqdm.auto import tqdm
        it = tqdm(points.itertuples(index=False), total=len(points), desc=desc)
    except Exception:
        it = points.itertuples(index=False)

    rows, errors = [], []
    for p in it:
        try:
            res = func(p.file_path, int(p.scan_index))
            res.update(file_path=p.file_path, scan_index=int(p.scan_index),
                       lat=p.lat, lon=p.lon, generation=p.generation)
            rows.append(res)
        except Exception as exc:  # noqa: BLE001 - chu y: chi ghi lai, khong nuot am tham
            errors.append((p.file_path, int(p.scan_index), repr(exc)))
    return pd.DataFrame(rows), errors


def draw_extent(ax, extent=EXTENT):
    """Ve khung extent 4 diem len ban do (neu da cau hinh)."""
    if extent is None:
        return
    from matplotlib.patches import Rectangle
    lon0, lon1, lat0, lat1 = extent
    ax.add_patch(Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0,
                           fill=False, edgecolor="k", lw=1.2, ls="--", label="Extent"))


def add_footer(fig, text=DATA_LABEL):
    """Chu thich hoc thuat bat buoc tren moi hinh."""
    fig.text(0.5, 0.005, text, ha="center", va="bottom", fontsize=8, style="italic", color="0.3")


def summary_stats(a, b):
    """Thong ke so sanh b so voi a (b - a)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = len(a)
    if n < 2:
        return {"N": n}
    d = b - a
    r = np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan
    slope, intercept = np.polyfit(a, b, 1) if np.std(a) > 0 else (np.nan, np.nan)
    return {
        "N": n,
        "bias (B-A) [dB]": d.mean(),
        "std của hiệu [dB]": d.std(ddof=1),
        "RMSE [dB]": float(np.sqrt(np.mean(d ** 2))),
        "MAE [dB]": np.abs(d).mean(),
        "Pearson r": r,
        "R²": r ** 2 if np.isfinite(r) else np.nan,
        "slope (B~A)": slope,
        "intercept [dB]": intercept,
    }
