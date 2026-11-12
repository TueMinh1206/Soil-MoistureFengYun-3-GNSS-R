"""
compute_snr_nbrcs.py

BUOC 2 - Tinh SNR va NBRCS (Normalized Bistatic Radar Cross Section) tu
Ddm_raw_data, theo DUNG cong thuc ghi trong metadata cua chinh file L1 that
(khong phai cong thuc tu suy dien). Day la mo hinh tan xa INCOHERENT, phu
hop cho dat lien - khac voi Ddm_sp_reflectivity co san trong file (mo hinh
coherent, chi dung tot cho mat nuoc phang).

CO SO VAT LY (tom tat):
  Phuong trinh radar song tinh (bistatic radar equation - Zavorotny &
  Voronovich, 2000) cho biet cong suat tin hieu phan xa thu duoc lien he
  voi bistatic radar cross section (BRCS, ky hieu sigma0) cua be mat, hinh
  hoc Tx-SP-Rx, va do loi anten. NBRCS la BRCS da CHUAN HOA theo dien tich
  tan xa hieu dung (effective scattering area) trong 1 cua so delay-Doppler
  quanh specular point - day la dai luong DUNG lam proxy cho he so phan xa
  be mat trong cac nghien cuu GNSS-R dat lien (vd Chew & Small, 2018 - tuong
  tu cach CYGNSS xu ly du lieu dat lien).

CHUOI BIEN DOI (theo dung Description trong file that):
  1. Power (dBW)  = 10*log10(raw_counts) - Ddm_power_factor
  2. BRCS (dBm^2) = Power(dBW) - Ddm_brcs_factor
  3. NBRCS (dB)   = 10*log10( sum(BRCS_linear trong cua so 3x5 quanh sp) /
                               sum(effective_area_linear cung cua so) )
  4. SNR_sp (dB)  = 10*log10( S_sp/N_avg - 1 )
     trong do S_sp = raw count tai DUNG bin specular, N_avg = Ddm_noise_raw

CHU Y HOC THUAT: day la CONG THUC AP DUNG CHO DU LIEU THAT, khong phai
synthetic. Ket qua tinh duoc o day duoc DOI CHIEU truc tiep voi
Ddm_sp_snr/Ddm_sp_nbrcs da co san trong file (do NSMC tu tinh) de KIEM CHUNG
cong thuc va gia dinh ve vi tri cua so effective_area truoc khi tin dung
cho toan bo pipeline. Neu sai lech lon, PHAI dieu chinh lai gia dinh, khong
duoc bo qua sai lech.
"""

import numpy as np

from read_ddm import get_full_observation, get_specular_table


def raw_to_power_dbw(raw_counts, power_factor, noise_raw=None):
    """
    Buoc 1: raw counts -> power (dBW).
    Neu co noise_raw, TRU nhieu nen truoc khi quy doi (raw_counts - noise_raw)
    - day la buoc quan trong: raw counts luon bao gom ca tin hieu THAT lan
    nhieu nen cua may thu, khong tru se lam BRCS/NBRCS bi uoc luong cao hon
    thuc te mot cach he thong.
    """
    raw_counts = np.asarray(raw_counts, dtype=float)
    signal = raw_counts - noise_raw if noise_raw is not None else raw_counts
    with np.errstate(divide="ignore", invalid="ignore"):
        power_db = 10 * np.log10(signal) - power_factor
    power_db[signal <= 0] = np.nan
    return power_db


def power_to_brcs_dbm2(power_dbw, brcs_factor):
    """Buoc 2: power (dBW) -> BRCS (dBm^2)."""
    return power_dbw - brcs_factor


def db_to_linear(x_db):
    return 10 ** (np.asarray(x_db, dtype=float) / 10.0)


def linear_to_db(x_linear):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(x_linear)


def compute_snr_sp_db(sp_raw, noise_raw):
    """
    Cong thuc DUNG theo Description cua Ddm_sp_snr trong file that:
    SNR_sp (dB) = 10*log10(S_sp/N_avg - 1)
    """
    ratio = sp_raw / noise_raw - 1
    if ratio <= 0:
        return np.nan  # SNR am/khong xac dinh - can loai quan sat nay
    return 10 * np.log10(ratio)


def compute_nbrcs_db(ddm_raw, ddm_effective_area, power_factor, brcs_factor,
                      sp_row, sp_col, noise_raw=None, delay_half_window=1,
                      doppler_half_window=2, eff_area_row_offset=4):
    """
    Buoc 3: tinh NBRCS trong cua so 3 delay (2*1+1) x 5 Doppler (2*2+1)
    quanh bin specular - DUNG theo dinh nghia chinh thuc cua Ddm_sp_nbrcs.

    ddm_raw: mang (122, 20) - toan bo DDM raw counts cua 1 scan
    ddm_effective_area: mang (9, 20) - dien tich tan xa hieu dung (dBm^2),
        GIA DINH 9 hang nay la sp_row-4..sp_row+4 trong ma tran 122 hang goc
        (eff_area_row_offset=4 tuc hang 0 cua effective_area = sp_row-4).
        Day la GIA DINH CAN KIEM CHUNG, khong phai xac nhan chinh thuc.
    """
    sp_row = int(round(sp_row))
    sp_col = int(round(sp_col))

    # Cua so trong he toa do goc (122 hang)
    row_lo, row_hi = sp_row - delay_half_window, sp_row + delay_half_window
    col_lo, col_hi = sp_col - doppler_half_window, sp_col + doppler_half_window

    raw_window = ddm_raw[row_lo:row_hi + 1, col_lo:col_hi + 1]
    power_window_dbw = raw_to_power_dbw(raw_window, power_factor, noise_raw)
    brcs_window_dbm2 = power_to_brcs_dbm2(power_window_dbw, brcs_factor)
    brcs_window_linear = db_to_linear(brcs_window_dbm2)

    # Cua so tuong ung trong he toa do cua effective_area (9 hang, offset)
    eff_row_lo = row_lo - (sp_row - eff_area_row_offset)
    eff_row_hi = row_hi - (sp_row - eff_area_row_offset)
    if eff_row_lo < 0 or eff_row_hi >= ddm_effective_area.shape[0]:
        return np.nan  # cua so vuot ra ngoai pham vi effective_area co san

    eff_window_dbm2 = ddm_effective_area[eff_row_lo:eff_row_hi + 1, col_lo:col_hi + 1]
    eff_window_linear = db_to_linear(eff_window_dbm2)

    nbrcs_linear = np.nansum(brcs_window_linear) / np.nansum(eff_window_linear)
    return linear_to_db(nbrcs_linear)


def process_observation(path, scan_index, verbose=True):
    """
    Tinh SNR va NBRCS cho 1 scan cu the, DOI CHIEU voi gia tri NSMC da co
    san (ddm_sp_snr_reference, ddm_sp_nbrcs_reference) de kiem chung.
    """
    obs = get_full_observation(path, scan_index)

    my_snr = compute_snr_sp_db(obs["ddm_sp_raw"], obs["ddm_noise_raw"])
    my_nbrcs = (compute_nbrcs_db(
        obs["ddm_raw_data"], obs["ddm_effective_area"],
        obs["ddm_power_factor"], obs["ddm_brcs_factor"],
        obs["ddm_sp_row"], obs["ddm_sp_column"],
        noise_raw=obs["ddm_noise_raw"],
    ) if obs["ddm_effective_area"] is not None else np.nan)

    result = {
        "file_path": path,
        "scan_index": scan_index,
        "my_snr_db": my_snr,
        "reference_snr_db": obs["ddm_sp_snr_reference"],
        "snr_diff": my_snr - obs["ddm_sp_snr_reference"],
        "my_nbrcs_db": my_nbrcs,
        "reference_nbrcs_db": obs["ddm_sp_nbrcs_reference"],
        "nbrcs_diff": my_nbrcs - obs["ddm_sp_nbrcs_reference"],
        "sp_inc_angle_deg": obs["sp_inc_angle_deg"],
        "sp_surface_type": obs["sp_surface_type"],
    }
    if verbose:
        print(f"Scan {scan_index}:")
        print(f"  SNR   - tu tinh: {my_snr:.2f} dB | NSMC: {obs['ddm_sp_snr_reference']:.2f} dB "
              f"| lech: {result['snr_diff']:+.3f} dB")
        print(f"  NBRCS - tu tinh: {my_nbrcs:.2f} dB | NSMC: {obs['ddm_sp_nbrcs_reference']:.2f} dB "
              f"| lech: {result['nbrcs_diff']:+.3f} dB")
    return result


if __name__ == "__main__":
    import argparse
    import csv
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Tinh SNR/NBRCS cho mot file hoac tat ca file HDF trong thu muc."
    )
    parser.add_argument(
        "input_path",
        help="Duong dan file HDF hoac thu muc chua cac file HDF",
    )
    parser.add_argument(
        "--output", "-o",
        default="snr_nbrcs_results.csv",
        help="File CSV dau ra (mac dinh: snr_nbrcs_results.csv)",
    )
    parser.add_argument(
        "--max-scans",
        type=int,
        default=None,
        help="Chi xu ly toi da so scan nay moi file; mac dinh xu ly tat ca scan",
    )
    args = parser.parse_args()

    input_path = Path(args.input_path)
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
    if args.max_scans is not None and args.max_scans < 1:
        parser.error("--max-scans phai lon hon 0")

    fieldnames = [
        "file_path", "scan_index", "my_snr_db", "reference_snr_db", "snr_diff",
        "my_nbrcs_db", "reference_nbrcs_db", "nbrcs_diff",
        "sp_inc_angle_deg", "sp_surface_type",
    ]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    failed_files = []
    processed_files = 0
    total_scans = 0
    with output_path.open("w", newline="", encoding="utf-8-sig") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for file_path in input_files:
            try:
                scan_count = len(get_specular_table(file_path))
                scan_count = min(scan_count, args.max_scans) if args.max_scans else scan_count
                print(f"Dang xu ly {file_path} ({scan_count} scan)")
                for scan_index in range(scan_count):
                    writer.writerow(process_observation(file_path, scan_index, verbose=False))
                processed_files += 1
                total_scans += scan_count
            except Exception as exc:
                failed_files.append((str(file_path), str(exc)))
                print(f"  [LOI] Bo qua file {file_path}: {exc}")

    if total_scans:
        print(f"Da ghi {total_scans} dong tu {processed_files} file vao: {output_path}")
    else:
        print("Khong co du lieu nao duoc ghi.")

    if failed_files:
        print(f"Co {len(failed_files)} file bi loi.")
        for file_path, error in failed_files:
            print(f"  - {file_path}: {error}")
