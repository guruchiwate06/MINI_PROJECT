"""Read-only DR-Train cross-vehicle provenance and limited MAT header check."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from scipy.io import whosmat


ACC_RE = re.compile(r"(\d+)_(\d{8})_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)\.mat", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def scan_acc_dir(directory: Path) -> dict[str, dict]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing accelerometer directory: {directory}")
    records = {}
    for p in sorted(directory.iterdir()):
        if not p.is_file():
            continue
        m = ACC_RE.fullmatch(p.name)
        if m is None:
            raise ValueError(f"Unrecognized accelerometer filename in {directory}: {p.name}")
        records[p.name] = {
            "path": p,
            "traversal_ch": (*m.groups()[1:6], int(m.group(7))),
            "channel": int(m.group(7)),
        }
    return records


def run(root: Path) -> dict:
    r4306 = scan_acc_dir(root / "LRV4306" / "accelerometer_data")
    r4313 = scan_acc_dir(root / "LRV4313" / "accelerometer_data")

    by_trav_4313 = {}
    for name, rec in r4313.items():
        by_trav_4313.setdefault(rec["traversal_ch"], []).append(name)

    # 1) Investigate anomalous channels (>= 6) in LRV4306
    anomalous_chs = sorted({rec["channel"] for rec in r4306.values() if rec["channel"] >= 6})
    anom_by_ch = {}
    unreadable_count = 0
    missing_save_var_count = 0
    valid_save_var_count = 0
    extra_vars_count = 0
    dtypes_counter = Counter()
    ndims_counter = Counter()
    min_rows = None
    max_rows = None

    for ch in anomalous_chs:
        subset = {n: rec for n, rec in r4306.items() if rec["channel"] == ch}
        same_name_matches = 0
        exact_byte_identical = 0
        same_name_differing_bytes = 0
        unmatched = 0
        unmatched_but_same_traversal_diff_serial = 0

        for name, rec in subset.items():
            # Limited MAT variable header check
            try:
                vars_info = whosmat(rec["path"])
                var_names = [v[0] for v in vars_info]
                save_vars = [v for v in vars_info if v[0] == "save_var"]
                if not save_vars:
                    missing_save_var_count += 1
                else:
                    valid_save_var_count += 1
                    _, shape, dtype = save_vars[0]
                    dtypes_counter[str(dtype)] += 1
                    ndims_counter[str(len(shape))] += 1
                    rows = int(shape[0]) if shape else 0
                    min_rows = rows if min_rows is None else min(min_rows, rows)
                    max_rows = rows if max_rows is None else max(max_rows, rows)
                if any(vn != "save_var" for vn in var_names):
                    extra_vars_count += 1
            except Exception:
                unreadable_count += 1

            # Cross-vehicle exact filename comparison & dual SHA-256 verification
            if name in r4313:
                same_name_matches += 1
                h4306 = sha256_file(rec["path"])
                h4313 = sha256_file(r4313[name]["path"])
                if h4306 == h4313:
                    exact_byte_identical += 1
                else:
                    same_name_differing_bytes += 1
            else:
                unmatched += 1
                if rec["traversal_ch"] in by_trav_4313:
                    unmatched_but_same_traversal_diff_serial += 1

        anom_by_ch[str(ch)] = {
            "total_files": len(subset),
            "same_filename_matches_in_lrv4313": same_name_matches,
            "exact_byte_identical_matches": exact_byte_identical,
            "same_name_differing_bytes": same_name_differing_bytes,
            "unmatched_files_unverified_vehicle_provenance": unmatched,
            "unmatched_same_traversal_channel_diff_serial": unmatched_but_same_traversal_diff_serial,
        }

    anom_total = {
        k: sum(anom_by_ch[str(ch)][k] for ch in anomalous_chs)
        for k in next(iter(anom_by_ch.values())).keys()
    }

    # 2) Channels 1-5 cross-vehicle check (same-name byte-identical check + traversal check)
    ch15_by_ch = {}
    same_trav_15_matches = 0
    same_trav_15_byte_identical = 0
    for ch in range(1, 6):
        sub4306 = {n: rec for n, rec in r4306.items() if rec["channel"] == ch}
        sub4313 = {n: rec for n, rec in r4313.items() if rec["channel"] == ch}
        common_names = sorted(set(sub4306) & set(sub4313))
        byte_identical = 0
        diff_bytes = 0
        for name in common_names:
            if sha256_file(sub4306[name]["path"]) == sha256_file(sub4313[name]["path"]):
                byte_identical += 1
            else:
                diff_bytes += 1

        # Also check matching traversal+channel across vehicles even if filename serial differs
        for n4306, rec in sub4306.items():
            cands = by_trav_4313.get(rec["traversal_ch"], [])
            if cands:
                same_trav_15_matches += len(cands)
                h4306 = sha256_file(rec["path"])
                for n4313 in cands:
                    if sha256_file(r4313[n4313]["path"]) == h4306:
                        same_trav_15_byte_identical += 1

        ch15_by_ch[str(ch)] = {
            "lrv4306_files": len(sub4306),
            "lrv4313_files": len(sub4313),
            "same_filename_matches": len(common_names),
            "same_name_byte_identical": byte_identical,
            "same_name_differing_bytes": diff_bytes,
        }

    ch15_total = {
        k: sum(ch15_by_ch[str(ch)][k] for ch in range(1, 6))
        for k in next(iter(ch15_by_ch.values())).keys()
    }

    total_anom_files = anom_total["total_files"]
    return {
        "dataset_record": "https://zenodo.org/records/5816232",
        "scope": "Read-only SHA-256 cross-vehicle file comparison and limited MAT variable metadata check via scipy.io.whosmat. No raw paths, filenames, or per-file hashes exported.",
        "lrv4306_total_acc_files": len(r4306),
        "lrv4313_total_acc_files": len(r4313),
        "lrv4306_anomalous_channels_6_8": {
            "by_channel": anom_by_ch,
            "total": anom_total,
        },
        "lrv4306_anomalous_mat_header_check": {
            "files_inspected": total_anom_files,
            "valid_save_var_headers": valid_save_var_count,
            "unreadable_files": unreadable_count,
            "missing_save_var_header": missing_save_var_count,
            "unexpected_extra_variables": extra_vars_count,
            "save_var_dtypes": dict(sorted(dtypes_counter.items())),
            "save_var_ndims": dict(sorted(ndims_counter.items())),
            "min_save_var_samples": min_rows,
            "max_save_var_samples": max_rows,
        },
        "channels_1_5_cross_vehicle_check": {
            "by_channel": ch15_by_ch,
            "total": ch15_total,
            "same_traversal_channel_pairs_tested": same_trav_15_matches,
            "same_traversal_channel_byte_identical": same_trav_15_byte_identical,
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Folder containing LRV4306 and LRV4313")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = run(args.root)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"Wrote aggregate provenance check to {args.output}")


if __name__ == "__main__":
    main()
