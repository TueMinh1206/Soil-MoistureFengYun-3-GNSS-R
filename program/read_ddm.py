"""
read_ddm.py

BUOC 1 - Module doc chuan hoa du lieu GNOS-II L1 GNSS-R (.HDF, thuc chat la
HDF5) tu ve tinh FY-3. Cau truc 84 bien duoc XAC NHAN la NHAT QUAN qua ca 222
file FY-3H (ngay 01/07/2026, theo FY3_GNOS_Variable_Dictionary.csv do Penguin
tu trich xuat). Voi cac the he khac (FY-3E/F/G...) CHUA xac nhan cau truc - ham
se CANH BAO neu thieu bien thay vi im lang tra NaN.

Day la du lieu THAT tu NSMC, khong phai synthetic. Moi ham trong module nay
CHI doc du lieu, KHONG tinh toan vat ly (SNR, reflectivity...) - viec do
thuoc Buoc 2, se dung lai cac ham o day de tranh viet trung logic doc file.

Muc dich module:
  1. parse_filename()       - phan tich ten file de biet ve tinh/thoi gian/
                              ma san pham/kenh/he GNSS
  2. get_specular_table()   - doc BANG NHE (khong dong Ddm_raw_data) cho toan
                              bo scan trong 1 file - dung cho quet vung
                              (scan_specular_index.py se goi ham nay)
  3. get_full_observation() - doc DAY DU du lieu DDM cho 1 scan cu the (dua
                              vao scan_index) - dung cho Buoc 2 sau nay

CHU Y VE MA SAN PHAM / HE GNSS:
  RFLC = BeiDou, RFLG = GPS, RFLE = GLONASS - da xac nhan qua catalogue that
  (FY3_GNOS_Product_Catalogue.csv, 222 file FY-3H). Ma cho Galileo (co the la
  RFLJ hoac ky hieu khac) CHUA duoc xac nhan truc tiep vi chua thay xuat hien
  trong catalogue 1 ngay da kiem tra - neu gap ma la, in canh bao thay vi
  doan lieu, va nen doi chieu them voi Transmitter/Gnss_block_flag trong file.
"""

import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# Dat tay duong dan folder chua file HDF neu ban khong muon viet lai khi chay.
# Vi du: MANUAL_INPUT_PATH = r"F:\Project\CyGNSS\data_raw\Q202607101554253888"
MANUAL_INPUT_PATH = None

# Da xac nhan qua FY3_GNOS_Product_Catalogue.csv (222 file FY-3H, 01/07/2026)
GNSS_CODE_MAP = {
    "RFLC": "BeiDou",
    "RFLG": "GPS",
    "RFLE": "GLONASS",
    # "RFLJ": "Galileo",  # CHUA XAC NHAN qua du lieu that - bo comment khi kiem chung duoc
}

# ---------------------------------------------------------------------------
# XU LY GIA TRI LAP DAY (fill value)
# NSMC ghi -9999.9 cho quan sat khong hop le (da gap o Ddm_sp_nbrcs/Ddm_sp_snr).
# Moi gia tri <= nguong nay (o bien dang float) duoc doi thanh NaN de KHONG lot
# vao thong ke/bieu do. Nguong -9990 la GIA DINH tu du lieu da quan sat, CHUA doc
# tu thuoc tinh cua file: hay chay print_dataset_attrs() tren 1 file that de xac
# nhan (FillValue / valid range), roi chinh hang so nay neu can.
# Dat CLEAN_FILL_VALUES = False de lay du lieu tho nguyen ban.
# ---------------------------------------------------------------------------
FILL_VALUE_THRESHOLD = -9990.0
CLEAN_FILL_VALUES = True

_WARNED_MISSING = set()   # chi canh bao 1 lan cho moi bien vang mat


def _warn_missing(dataset_path):
    if dataset_path not in _WARNED_MISSING:
        _WARNED_MISSING.add(dataset_path)
        print(f"  [CANH BAO] Khong co bien '{dataset_path}' trong file - tra ve NaN. "
              f"(cau truc nay chi duoc xac nhan cho FY-3H)")


def _clean_array(a, clean=True):
    """Doi fill value (<= FILL_VALUE_THRESHOLD) thanh NaN; chi ap cho mang float."""
    a = np.asarray(a)
    if not clean or a.dtype.kind != "f":
        return a
    return np.where(a <= FILL_VALUE_THRESHOLD, np.nan, a)


FILENAME_PATTERN = re.compile(
    r"^(?P<satellite>FY3[A-Z])_GNOSR_ORBT_L1_"
    r"(?P<date>\d{8})_(?P<time>\d{4})_"
    r"(?P<product_code>RFL[A-Z])(?P<channel>\d+)_"
    r"(?P<version>V\d+)\.HDF$",
    re.IGNORECASE,
)


def parse_filename(path):
    """
    Phan tich ten file theo quy uoc da xac nhan:
    FY3<X>_GNOSR_ORBT_L1_<YYYYMMDD>_<HHMM>_<RFLx><kenh>_V<n>.HDF

    Tra ve dict; neu ten file khong khop mau, tra ve dict voi cac truong None
    va in canh bao (khong dung chuong trinh, vi co the gap ten file bien the
    khac ma chua gap qua).
    """
    name = Path(path).name
    m = FILENAME_PATTERN.match(name)
    if not m:
        print(f"  [CANH BAO] Ten file khong khop mau da biet, khong parse duoc: {name}")
        return {
            "satellite": None, "date": None, "time": None,
            "product_code": None, "channel": None, "version": None,
            "gnss_system_from_filename": None,
        }
    d = m.groupdict()
    d["channel"] = int(d["channel"])
    d["gnss_system_from_filename"] = GNSS_CODE_MAP.get(d["product_code"].upper(), "UNKNOWN")
    if d["gnss_system_from_filename"] == "UNKNOWN":
        print(f"  [CANH BAO] Ma san pham '{d['product_code']}' chua co trong GNSS_CODE_MAP "
              f"- kiem tra lai file {name}, khong doan he GNSS.")
    return d


def _read_str_attr(f, key, default=""):
    v = f.attrs.get(key, default)
    return v.decode() if isinstance(v, bytes) else str(v)


def _to_lon180(lon):
    """Chuyen lon tu quy uoc 0-360 (dung trong file GNOS-R) sang -180..180."""
    return np.where(lon > 180, lon - 360, lon)


def get_specular_table(path):
    """
    Doc BANG NHE cho toan bo scan trong 1 file - CHI cac bien Specular +
    metadata cap file, KHONG dong Ddm_raw_data (nang nhat trong file).

    Tra ve: pandas.DataFrame, moi dong la 1 specular point/scan, kem cot
    'scan_index' de tra cuu lai chinh xac quan sat do bang get_full_observation().
    """
    meta = parse_filename(path)

    with h5py.File(path, "r") as f:
        sat_name = _read_str_attr(f, "Satellite Name", meta["satellite"] or "UNKNOWN")
        gnss_sys_attr = _read_str_attr(f, "Gnss_System", "UNKNOWN")
        _orbit = f.attrs.get("Orbit Number", None)
        orbit_num = None if _orbit is None else int(np.atleast_1d(_orbit)[0])
        obs_date = _read_str_attr(f, "Observing Beginning Date", "")

        required = ["Specular/Sp_lat", "Specular/Sp_lon"]
        missing = [r for r in required if r not in f]
        if missing:
            raise KeyError(f"File thieu bien bat buoc {missing}: {path}")

        lat = f["Specular/Sp_lat"][:]
        lon = f["Specular/Sp_lon"][:]
        n = len(lat)

        def opt(dataset_path):
            if dataset_path not in f:
                _warn_missing(dataset_path)
                return np.full(n, np.nan)
            return _clean_array(f[dataset_path][:], CLEAN_FILL_VALUES)

        df = pd.DataFrame({
            "scan_index": np.arange(n),
            "sp_lat": lat,
            "sp_lon_180": _to_lon180(lon),
            "sp_surface_type": opt("Specular/Sp_surface_type"),
            "sp_land_sea_mask": opt("Specular/Sp_land_sea_mask"),
            "sp_dist_to_coastline_km": opt("Specular/Sp_dist_to_coastline"),
            "sp_inc_angle_deg": opt("Specular/Sp_inc_angle"),
            "sp_fresnel_coeff_square": opt("Specular/Sp_fresnel_coeff_square"),
            "ddm_sp_snr": opt("DDM/Ddm_sp_snr"),
            "ddm_sp_reflectivity_coherent": opt("DDM/Ddm_sp_reflectivity"),
            "ddm_quality_flag": opt("DDM/Ddm_quality_flag"),
        })

        df["file_path"] = str(path)
        df["satellite"] = sat_name
        df["gnss_system_file_attr"] = gnss_sys_attr
        df["gnss_system_from_filename"] = meta["gnss_system_from_filename"]
        df["channel"] = meta["channel"]
        df["orbit_number"] = orbit_num
        df["observing_date"] = obs_date

    return df


def get_full_observation(path, scan_index, clean_fill=None):
    """
    Doc DAY DU du lieu can thiet cho 1 scan cu the (scan_index tu
    get_specular_table) de tinh SNR/reflectivity o Buoc 2.

    Tra ve dict gom:
      - ddm_raw_data: mang 2D (delay_bin x doppler_bin) cua ĐUNG scan nay
        (khong load toan bo (122,20,N) cua file, chi lay 1 lat cat)
      - ddm_power_factor, ddm_noise_raw, ddm_noise_m: he so quy doi
      - sp_inc_angle_deg, sp_fresnel_coeff_square: dung cho Fresnel/dielectric
      - cac truong dinh vi/thoi gian de doi chieu

    scan_index phai la so nguyen trong [0, N). So am (se bi h5py cuon vong ve
    cuoi mang mot cach im lang) va so vuot bien deu bi tu choi ro rang.
    clean_fill: None = theo CLEAN_FILL_VALUES; True/False de ghi de.
    Gia tri fill (<= FILL_VALUE_THRESHOLD) duoc doi thanh NaN khi clean_fill=True.
    """
    clean = CLEAN_FILL_VALUES if clean_fill is None else bool(clean_fill)

    # Chap nhan int/numpy int, hoac float nguyen (vd 2.0 doc tu CSV); tu choi con lai
    if isinstance(scan_index, (float, np.floating)):
        if not float(scan_index).is_integer():
            raise TypeError(f"scan_index phai la so nguyen, nhan {scan_index!r}")
    scan_index = int(scan_index)

    with h5py.File(path, "r") as f:
        n_samples = f["DDM/Ddm_raw_data"].shape[2]
        if not (0 <= scan_index < n_samples):
            raise IndexError(
                f"scan_index={scan_index} ngoai khoang [0, {n_samples}) cua file {Path(path).name}"
            )

        # Ddm_raw_data co shape (delay_bin, doppler_bin, sample) - chi lay
        # lat cat ung voi scan_index o chieu thu 3, tranh load ca mang lon.
        ddm_raw = _clean_array(f["DDM/Ddm_raw_data"][:, :, scan_index], clean)

        # Ddm_effective_area co shape (9, doppler_bin, sample) - GIA DINH 9
        # hang nay tuong ung sp_row-4..sp_row+4 trong ma tran goc (chua co
        # bien metadata xac nhan truc tiep offset nay - can doi chieu voi
        # Ddm_sp_nbrcs de kiem chung gia dinh nay dung hay sai).
        if "DDM/Ddm_effective_area" in f:
            ddm_eff_area = _clean_array(f["DDM/Ddm_effective_area"][:, :, scan_index], clean)
        else:
            _warn_missing("DDM/Ddm_effective_area")
            ddm_eff_area = None

        def scalar(dataset_path):
            if dataset_path not in f:
                _warn_missing(dataset_path)
                return np.nan
            v = f[dataset_path][scan_index]
            if clean and np.asarray(v).dtype.kind == "f" and v <= FILL_VALUE_THRESHOLD:
                return np.nan
            return v

        return {
            "file_path": str(path),
            "scan_index": scan_index,
            "ddm_raw_data": ddm_raw,
            "ddm_effective_area": ddm_eff_area,
            "ddm_power_factor": scalar("DDM/Ddm_power_factor"),
            "ddm_brcs_factor": scalar("DDM/Ddm_brcs_factor"),
            "ddm_noise_raw": scalar("DDM/Ddm_noise_raw"),
            "ddm_noise_m": scalar("DDM/Ddm_noise_m"),
            "ddm_peak_row": scalar("DDM/Ddm_peak_row"),
            "ddm_peak_column": scalar("DDM/Ddm_peak_column"),
            "ddm_peak_raw": scalar("DDM/Ddm_peak_raw"),
            "ddm_sp_row": scalar("DDM/Ddm_sp_row"),
            "ddm_sp_column": scalar("DDM/Ddm_sp_column"),
            "ddm_sp_raw": scalar("DDM/Ddm_sp_raw"),
            "ddm_sp_reflectivity": scalar("DDM/Ddm_sp_reflectivity"),
            # Gia tri NSMC da tinh san - CHI dung de DOI CHIEU/KIEM CHUNG
            # cong thuc tu viet, KHONG dung truc tiep thay the (debug co
            # he thong - so sanh voi gia tri da biet la dung).
            "ddm_sp_snr_reference": scalar("DDM/Ddm_sp_snr"),
            "ddm_sp_nbrcs_reference": scalar("DDM/Ddm_sp_nbrcs"),
            "sp_lat": scalar("Specular/Sp_lat"),
            "sp_lon_180": _to_lon180(np.array([scalar("Specular/Sp_lon")]))[0],
            "sp_inc_angle_deg": scalar("Specular/Sp_inc_angle"),
            "sp_antenna_gain_dbi": scalar("Specular/Sp_antenna_gain"),
            "sp_fresnel_coeff_square": scalar("Specular/Sp_fresnel_coeff_square"),
            "sp_surface_type": scalar("Specular/Sp_surface_type"),
        }


def print_dataset_attrs(path, names=None):
    """
    In THUOC TINH (attrs) cua cac dataset quan trong trong 1 file that, de xac
    nhan tu chinh file: mo ta bien, gia tri fill, khoang hop le, quy uoc chi so
    (0/1-based) cua Ddm_sp_row/column, cach cat 9 hang cua Ddm_effective_area...
    Dung de KIEM CHUNG cac gia dinh, khong doan.
    """
    if names is None:
        names = ["DDM/Ddm_sp_row", "DDM/Ddm_sp_column", "DDM/Ddm_sp_nbrcs",
                 "DDM/Ddm_sp_snr", "DDM/Ddm_effective_area", "DDM/Ddm_raw_data",
                 "Specular/Sp_inc_angle", "Specular/Sp_surface_type"]
    with h5py.File(path, "r") as f:
        for name in names:
            print(f"\n== {name}")
            if name not in f:
                print("   (khong co trong file)")
                continue
            ds = f[name]
            print(f"   shape={ds.shape}, dtype={ds.dtype}")
            for k, v in ds.attrs.items():
                print(f"   {k}: {v}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Doc bang Specular tu mot file hoac toan bo file HDF trong thu muc."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default=None,
        help="Duong dan file HDF hoac thu muc chua cac file HDF. Neu bo trong se dung MANUAL_INPUT_PATH.",
    )
    parser.add_argument(
        "--output", "-o",
        default="specular_all_files.csv",
        help="CSV tong hop dau ra (mac dinh: specular_all_files.csv)",
    )
    args = parser.parse_args()

    input_path = Path(args.input_path) if args.input_path else (
        Path(MANUAL_INPUT_PATH).expanduser() if MANUAL_INPUT_PATH else None
    )

    if input_path is None:
        parser.error(
            "Ban chua nhap duong dan.\n"
            "- Dat tay: MANUAL_INPUT_PATH = r\"F:\\Project\\CyGNSS\\data_raw\\YOUR_FOLDER\"\n"
            "- Hoac chay: python read_ddm.py \"F:\\Project\\CyGNSS\\data_raw\\YOUR_FOLDER\""
        )

    if input_path.is_file():
        input_files = [input_path]
    elif input_path.is_dir():
        input_files = sorted(
            path for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in {".hdf", ".h5", ".hdf5"}
        )
    else:
        parser.error(f"Khong tim thay file/thu muc: {input_path}")

    if not input_files:
        parser.error(f"Khong tim thay file HDF trong: {input_path}")

    tables = []
    failed_files = []
    for file_path in input_files:
        try:
            table = get_specular_table(file_path)
            tables.append(table)
            print(f"Da doc: {file_path} ({len(table)} scan)")
        except Exception as exc:
            failed_files.append((str(file_path), str(exc)))
            print(f"[LOI] Bo qua file {file_path}: {exc}")

    if tables:
        combined_table = pd.concat(tables, ignore_index=True)
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined_table.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"Da doc {len(tables)}/{len(input_files)} file, "
              f"tong {len(combined_table)} scan.")
        print(f"Da ghi ket qua vao: {output_path}")
    else:
        print("Khong doc duoc file HDF nao.")

    if failed_files:
        print(f"Co {len(failed_files)} file bi loi:")
        for file_path, error in failed_files:
            print(f"  - {file_path}: {error}")