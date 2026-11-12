"""
plot_ddm_batch.py
Xuất ảnh DDM từ NHIỀU file FY-3 GNOS-R HDF/HDF5.

Chức năng:
1. Quét toàn bộ file .HDF/.H5/.HDF5 trong một thư mục.
2. Lọc theo vệ tinh: FY3F, FY3H, ...
3. Lọc theo hệ GNSS/product:
      RFLC -> BeiDou
      RFLG -> GPS
      RFLE -> GLONASS
4. Chọn scan_index hoặc xuất nhiều scan trong mỗi file.
5. Xuất ảnh DDM raw và power dB.
6. Tổ chức output theo vệ tinh / hệ GNSS / file.

Cách dùng cơ bản:
    python plot_ddm_batch.py "D:\\FY3H"

Lọc vệ tinh:
    python plot_ddm_batch.py "D:\\GNOS" --satellite FY3H

Nhiều vệ tinh:
    python plot_ddm_batch.py "D:\\GNOS" --satellite FY3F FY3H

Lọc hệ GNSS:
    python plot_ddm_batch.py "D:\\GNOS" --gnss GPS
    python plot_ddm_batch.py "D:\\GNOS" --gnss BeiDou
    python plot_ddm_batch.py "D:\\GNOS" --gnss GLONASS

Lọc cả vệ tinh + GNSS:
    python plot_ddm_batch.py "D:\\GNOS" --satellite FY3H --gnss GPS

Xuất scan 0:
    python plot_ddm_batch.py "D:\\GNOS" --scan 0

Xuất các scan 0,1,2:
    python plot_ddm_batch.py "D:\\GNOS" --scan 0 1 2

Xuất 10 scan đầu tiên:
    python plot_ddm_batch.py "D:\\GNOS" --num-scans 10

Nếu không chỉ định --scan hoặc --num-scans:
    mặc định xuất scan 0 của mỗi file.

Ví dụ cấu trúc output:
    ddm_output/
    ├── FY3F/
    │   ├── GPS/
    │   │   └── <file>/
    │   │       ├── scan00000_raw.png
    │   │       ├── scan00000_power_db.png
    │   │       └── scan00000_info.txt
    │   └── BeiDou/
    └── FY3H/
        └── GLONASS/
"""

import argparse
import re
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt


GNSS_CODE_MAP = {
    "RFLC": "BeiDou",
    "RFLG": "GPS",
    "RFLE": "GLONASS",
}

FILENAME_PATTERN = re.compile(
    r"^(?P<satellite>FY3[A-Z])_GNOSR_ORBT_L1_"
    r"(?P<date>\d{8})_(?P<time>\d{4})_"
    r"(?P<product_code>RFL[A-Z])(?P<channel>\d+)_"
    r"(?P<version>V\d+)\.HDF$",
    re.IGNORECASE,
)


def parse_filename(path):
    """Phân tích tên file FY-3 GNOS-R."""
    name = Path(path).name
    match = FILENAME_PATTERN.match(name)

    if not match:
        return {
            "satellite": "UNKNOWN",
            "date": "",
            "time": "",
            "product_code": "UNKNOWN",
            "channel": None,
            "version": "",
            "gnss": "UNKNOWN",
        }

    d = match.groupdict()
    d["satellite"] = d["satellite"].upper()
    d["product_code"] = d["product_code"].upper()
    d["channel"] = int(d["channel"])
    d["gnss"] = GNSS_CODE_MAP.get(d["product_code"], "UNKNOWN")
    return d


def read_scalar(f, path, scan_index, default=np.nan):
    """Đọc một giá trị scalar tại scan_index."""
    if path not in f:
        return default

    value = f[path][scan_index]

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def read_ddm(path, scan_index):
    """Đọc một DDM tại scan_index."""
    with h5py.File(path, "r") as f:

        if "DDM/Ddm_raw_data" not in f:
            raise KeyError("Không tìm thấy DDM/Ddm_raw_data.")

        ds = f["DDM/Ddm_raw_data"]

        if ds.ndim != 3:
            raise ValueError(
                f"Ddm_raw_data phải có 3 chiều, nhận được shape={ds.shape}"
            )

        n_scan = ds.shape[2]

        if scan_index < 0 or scan_index >= n_scan:
            raise IndexError(
                f"scan_index={scan_index} ngoài phạm vi 0..{n_scan - 1}"
            )

        raw = np.asarray(ds[:, :, scan_index], dtype=float)

        return {
            "raw": raw,
            "noise_raw": read_scalar(
                f, "DDM/Ddm_noise_raw", scan_index
            ),
            "power_factor": read_scalar(
                f, "DDM/Ddm_power_factor", scan_index
            ),
            "sp_row": read_scalar(
                f, "DDM/Ddm_sp_row", scan_index
            ),
            "sp_col": read_scalar(
                f, "DDM/Ddm_sp_column", scan_index
            ),
            "peak_row": read_scalar(
                f, "DDM/Ddm_peak_row", scan_index
            ),
            "peak_col": read_scalar(
                f, "DDM/Ddm_peak_column", scan_index
            ),
            "sp_lat": read_scalar(
                f, "Specular/Sp_lat", scan_index
            ),
            "sp_lon": read_scalar(
                f, "Specular/Sp_lon", scan_index
            ),
            "n_scan": n_scan,
        }


def raw_to_power_db(raw, noise_raw, power_factor):
    """
    Chuyển raw counts -> power dB theo công thức đang dùng
    trong pipeline compute_snr_nbrcs.py:

        Power = 10*log10(raw - noise_raw) - power_factor
    """
    signal = raw.copy()

    if np.isfinite(noise_raw):
        signal = signal - noise_raw

    with np.errstate(divide="ignore", invalid="ignore"):
        power_db = 10.0 * np.log10(signal) - power_factor

    power_db[signal <= 0] = np.nan
    return power_db


def add_markers(ax, data):
    """Đánh dấu specular point và peak."""
    sp_row = data["sp_row"]
    sp_col = data["sp_col"]
    peak_row = data["peak_row"]
    peak_col = data["peak_col"]

    if np.isfinite(sp_row) and np.isfinite(sp_col):
        ax.scatter(
            sp_col,
            sp_row,
            marker="x",
            s=120,
            linewidths=2,
            label="Specular point",
        )

    if np.isfinite(peak_row) and np.isfinite(peak_col):
        ax.scatter(
            peak_col,
            peak_row,
            marker="o",
            facecolors="none",
            s=120,
            linewidths=2,
            label="DDM peak",
        )

    if ax.get_legend_handles_labels()[0]:
        ax.legend()


def save_ddm_images(data, output_dir, metadata, scan_index, show=False, profile_row=None, profile_col=None):
    """Lưu DDM 2D, hai profile 1D và thông tin scan.

    Delay 1D  = DDM[:, col]
    Doppler 1D = DDM[row, :]
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Đọc DDM TRƯỚC khi lấy shape.
    # Bản v2 có lỗi dùng biến raw trước khi gán, gây:
    # UnboundLocalError: cannot access local variable 'raw'...
    raw = np.asarray(data["raw"], dtype=float)

    # DDM có dạng [Delay bin, Doppler bin].
    # Delay profile  = DDM[:, selected_doppler_col]
    # Doppler profile = DDM[selected_delay_row, :]
    n_delay, n_doppler = raw.shape

    if profile_row is None:
        if np.isfinite(data["sp_row"]):
            row = int(round(data["sp_row"]))
        else:
            row = n_delay // 2
    else:
        row = int(profile_row)

    if profile_col is None:
        if np.isfinite(data["sp_col"]):
            col = int(round(data["sp_col"]))
        else:
            col = n_doppler // 2
    else:
        col = int(profile_col)

    row = max(0, min(row, n_delay - 1))
    col = max(0, min(col, n_doppler - 1))
    power_db = raw_to_power_db(
        raw,
        data["noise_raw"],
        data["power_factor"],
    )

    satellite = metadata["satellite"]
    gnss = metadata["gnss"]

    # ---------------------------------------------------------
    # RAW
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 7))

    im = ax.imshow(
        raw,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
    )

    fig.colorbar(im, ax=ax, label="Raw counts")
    ax.set_xlabel("Doppler bin")
    ax.set_ylabel("Delay bin")
    ax.set_title(
        f"FY-3 GNOS-R DDM Raw | "
        f"{satellite} | {gnss} | Scan {scan_index}"
    )

    add_markers(ax, data)

    fig.tight_layout()

    raw_file = (
        output_dir /
        f"scan{scan_index:05d}_raw.png"
    )

    fig.savefig(raw_file, dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------
    # POWER dB
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 7))

    im = ax.imshow(
        power_db,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
    )

    fig.colorbar(im, ax=ax, label="Power (dBW)")
    ax.set_xlabel("Doppler bin")
    ax.set_ylabel("Delay bin")
    ax.set_title(
        f"FY-3 GNOS-R DDM Power | "
        f"{satellite} | {gnss} | Scan {scan_index}"
    )

    add_markers(ax, data)

    fig.tight_layout()

    power_file = (
        output_dir /
        f"scan{scan_index:05d}_power_db.png"
    )

    fig.savefig(power_file, dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------
    # INFO
    # ---------------------------------------------------------
    info_file = (
        output_dir /
        f"scan{scan_index:05d}_info.txt"
    )

    with open(info_file, "w", encoding="utf-8") as f:
        f.write("FY-3 GNOS-R DDM\n")
        f.write("====================\n")
        f.write(f"File: {metadata['filename']}\n")
        f.write(f"Satellite: {satellite}\n")
        f.write(f"GNSS: {gnss}\n")
        f.write(f"Product code: {metadata['product_code']}\n")
        f.write(f"Channel: {metadata['channel']}\n")
        f.write(f"Date: {metadata['date']}\n")
        f.write(f"Time: {metadata['time']}\n")
        f.write(f"Version: {metadata['version']}\n")
        f.write(f"Scan index: {scan_index}\n")
        f.write(f"DDM shape: {raw.shape}\n")
        f.write(f"Number of scans: {data['n_scan']}\n")
        f.write(f"Noise raw: {data['noise_raw']}\n")
        f.write(f"Power factor: {data['power_factor']}\n")
        f.write(f"Specular row: {data['sp_row']}\n")
        f.write(f"Specular column: {data['sp_col']}\n")
        f.write(f"Peak row: {data['peak_row']}\n")
        f.write(f"Peak column: {data['peak_col']}\n")
        f.write(f"Specular latitude: {data['sp_lat']}\n")
        f.write(f"Specular longitude: {data['sp_lon']}\n")



    # ---------------- 1D Delay profile ----------------
    delay = np.arange(n_delay)
    fig_delay, ax_delay = plt.subplots(figsize=(10, 5))
    ax_delay.plot(delay, power_db[:, col], linewidth=1.8)
    ax_delay.axvline(row, linestyle="--", linewidth=1.2, label=f"Selected delay = {row}")
    ax_delay.set_xlabel("Delay bin")
    ax_delay.set_ylabel("Power (dB)")
    ax_delay.set_title(f"1D Delay Profile | Doppler bin = {col} | Scan {scan_index}")
    ax_delay.grid(True, alpha=0.3)
    ax_delay.legend()
    fig_delay.tight_layout()
    delay_file = output_dir / f"scan{scan_index:05d}_Delay_1D.png"
    fig_delay.savefig(delay_file, dpi=200, bbox_inches="tight")

    # ---------------- 1D Doppler profile ----------------
    doppler = np.arange(n_doppler)
    fig_dop, ax_dop = plt.subplots(figsize=(10, 5))
    ax_dop.plot(doppler, power_db[row, :], linewidth=1.8)
    ax_dop.axvline(col, linestyle="--", linewidth=1.2, label=f"Selected Doppler = {col}")
    ax_dop.set_xlabel("Doppler bin")
    ax_dop.set_ylabel("Power (dB)")
    ax_dop.set_title(f"1D Doppler Profile | Delay bin = {row} | Scan {scan_index}")
    ax_dop.grid(True, alpha=0.3)
    ax_dop.legend()
    fig_dop.tight_layout()
    doppler_file = output_dir / f"scan{scan_index:05d}_Doppler_1D.png"
    fig_dop.savefig(doppler_file, dpi=200, bbox_inches="tight")

    # Hình tổng hợp 2D + 2 profile 1D
    fig_all = plt.figure(figsize=(15, 9))
    ax1 = fig_all.add_axes([0.07, 0.38, 0.55, 0.55])
    ax1.imshow(power_db, origin="lower", aspect="auto", interpolation="nearest")
    ax1.axhline(row, linestyle="--", linewidth=1.0)
    ax1.axvline(col, linestyle="--", linewidth=1.0)
    ax1.set_xlabel("Doppler bin")
    ax1.set_ylabel("Delay bin")
    ax1.set_title(f"DDM 2D | {metadata['satellite']} | {metadata['gnss']} | Scan {scan_index}")
    ax2 = fig_all.add_axes([0.07, 0.08, 0.55, 0.20])
    ax2.plot(delay, power_db[:, col], linewidth=1.8)
    ax2.set_xlabel("Delay bin")
    ax2.set_ylabel("Power (dB)")
    ax2.set_title(f"Delay 1D: DDM[:, {col}]")
    ax2.grid(True, alpha=0.3)
    ax3 = fig_all.add_axes([0.70, 0.38, 0.25, 0.55])
    ax3.plot(power_db[row, :], doppler, linewidth=1.8)
    ax3.set_xlabel("Power (dB)")
    ax3.set_ylabel("Doppler bin")
    ax3.set_title(f"Doppler 1D: DDM[{row}, :]")
    ax3.grid(True, alpha=0.3)
    fig_all.suptitle(metadata["filename"], fontsize=13)
    fig_all.savefig(output_dir / f"scan{scan_index:05d}_2D_plus_1D.png", dpi=200, bbox_inches="tight")

    if show:
        print(
            f"      Hiển thị: Delay 1D DDM[:, {col}] | "
            f"Doppler 1D DDM[{row}, :]"
        )
        plt.show(block=True)
    else:
        plt.close(fig_delay)
        plt.close(fig_dop)
        plt.close(fig_all)

    return raw_file, power_file, info_file


def collect_files(input_dir):
    """Thu thập HDF/H5/HDF5 đệ quy."""
    extensions = {".hdf", ".h5", ".hdf5"}

    files = [
        p for p in Path(input_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]

    return sorted(files)


def select_files(files, satellites=None, gnss=None):
    """Lọc file theo vệ tinh và hệ GNSS."""
    selected = []

    satellites = {
        s.upper() for s in satellites
    } if satellites else None

    gnss = {
        g.lower() for g in gnss
    } if gnss else None

    for path in files:
        meta = parse_filename(path)

        if satellites and meta["satellite"].upper() not in satellites:
            continue

        if gnss and meta["gnss"].lower() not in gnss:
            continue

        selected.append((path, meta))

    return selected


def parse_args():
    parser = argparse.ArgumentParser(
        description="Xuất ảnh DDM từ nhiều file FY-3 GNOS-R."
    )

    parser.add_argument(
        "input_dir",
        help="Thư mục chứa file HDF."
    )

    parser.add_argument(
        "--output",
        default="ddm_output",
        help="Thư mục output. Mặc định: ddm_output"
    )

    parser.add_argument(
        "--satellite",
        nargs="+",
        help="Lọc vệ tinh, ví dụ: FY3F FY3H"
    )

    parser.add_argument(
        "--gnss",
        nargs="+",
        choices=["GPS", "BeiDou", "GLONASS", "gps", "beidou", "glonass"],
        help="Lọc hệ GNSS."
    )

    parser.add_argument(
        "--scan",
        nargs="+",
        type=int,
        help="Các scan cụ thể, ví dụ: --scan 0 1 2"
    )

    parser.add_argument(
        "--num-scans",
        type=int,
        default=None,
        help="Xuất N scan đầu tiên của mỗi file."
    )

    parser.add_argument("--show", action="store_true", help="Hiển thị trực tiếp DDM 2D và hai đồ thị 1D.")
    parser.add_argument("--profile-row", type=int, default=None, help="Delay bin để lấy Doppler 1D; mặc định dùng Ddm_sp_row.")
    parser.add_argument("--profile-col", type=int, default=None, help="Doppler bin để lấy Delay 1D; mặc định dùng Ddm_sp_column.")

    return parser.parse_args()


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output)

    if not input_dir.exists():
        print(f"[LỖI] Không tồn tại thư mục: {input_dir}")
        return

    print("=" * 70)
    print("FY-3 GNOS-R DDM BATCH EXPORT")
    print("=" * 70)
    print(f"Input : {input_dir}")
    print(f"Output: {output_dir}")

    if args.satellite:
        print(f"Satellite filter: {', '.join(args.satellite)}")
    else:
        print("Satellite filter: ALL")

    if args.gnss:
        print(f"GNSS filter: {', '.join(args.gnss)}")
    else:
        print("GNSS filter: ALL")

    files = collect_files(input_dir)

    print(f"\nTổng số HDF tìm thấy: {len(files)}")

    selected = select_files(
        files,
        satellites=args.satellite,
        gnss=args.gnss,
    )

    print(f"Số file sau khi lọc: {len(selected)}")

    if not selected:
        print("\n[THÔNG BÁO] Không có file phù hợp.")
        return

    success = 0
    failed = 0

    for file_no, (path, metadata) in enumerate(
        selected, start=1
    ):
        print("\n" + "-" * 70)
        print(
            f"[FILE {file_no}/{len(selected)}] "
            f"{metadata['filename'] if 'filename' in metadata else path.name}"
        )
        print(
            f"Satellite={metadata['satellite']} | "
            f"GNSS={metadata['gnss']} | "
            f"Product={metadata['product_code']}"
        )

        metadata["filename"] = path.name

        try:
            # Lấy số scan trước để xác định phạm vi.
            with h5py.File(path, "r") as f:
                if "DDM/Ddm_raw_data" not in f:
                    raise KeyError(
                        "Không tìm thấy DDM/Ddm_raw_data"
                    )
                n_scan = f["DDM/Ddm_raw_data"].shape[2]

            if args.scan is not None:
                scan_indices = args.scan

            elif args.num_scans is not None:
                if args.num_scans <= 0:
                    raise ValueError(
                        "--num-scans phải > 0"
                    )
                scan_indices = range(
                    min(args.num_scans, n_scan)
                )

            else:
                # Mặc định: scan đầu tiên.
                scan_indices = [0]

            # Tạo cấu trúc thư mục:
            # output / satellite / GNSS / filename
            file_output = (
                output_dir /
                metadata["satellite"] /
                metadata["gnss"] /
                path.stem
            )

            for scan_index in scan_indices:

                if scan_index < 0 or scan_index >= n_scan:
                    print(
                        f"  [BỎ QUA] scan {scan_index}: "
                        f"ngoài phạm vi 0..{n_scan - 1}"
                    )
                    continue

                try:
                    data = read_ddm(
                        path,
                        scan_index
                    )

                    save_ddm_images(
                        data,
                        file_output,
                        metadata,
                        scan_index,
                        show=args.show,
                        profile_row=args.profile_row,
                        profile_col=args.profile_col,
                    )

                    print(
                        f"  [OK] scan {scan_index:05d} "
                        f"| shape={data['raw'].shape}"
                    )

                    success += 1

                except Exception as e:
                    print(
                        f"  [LỖI] scan {scan_index}: "
                        f"{type(e).__name__}: {e}"
                    )
                    failed += 1

        except OSError as e:
            # HDF5 bị hỏng/chưa tải hoàn chỉnh thường rơi vào đây.
            print(
                f"[LỖI FILE] Không thể mở HDF5: {e}"
            )
            print(
                "           File này có thể bị truncated/corrupt "
                "hoặc chưa tải xong. Chương trình sẽ bỏ qua file."
            )
            failed += 1
        except Exception as e:
            print(
                f"[LỖI FILE] {type(e).__name__}: {e}"
            )
            failed += 1

    print("\n" + "=" * 70)
    print("KẾT QUẢ")
    print("=" * 70)
    print(f"File phù hợp : {len(selected)}")
    print(f"Scan thành công: {success}")
    print(f"Scan lỗi/bỏ qua: {failed}")
    print(f"Output: {output_dir.resolve()}")


if __name__ == "__main__":
    main()