"""Inspect duplicate GPS date provenance without reopening acceleration members."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

from recheck_dr_train_channel_eight import digest
from run_dr_train_canonical_numeric_qc import write_json
from run_phase3_waveforms import check_membership
from run_phase4_duplicate_verify import SOURCE, candidate_pairs, checkpoint_rows, verified_member


def matlab_datetime(serial):
    return datetime.fromordinal(int(serial)).replace(tzinfo=timezone.utc) + timedelta(days=serial % 1 - 366)


def run(args):
    start = perf_counter()
    cohort, _ = check_membership(args.archive, args.manifest, args.qc_private)
    pairs = candidate_pairs(checkpoint_rows(args.features, cohort))
    try:
        local = ZoneInfo("America/New_York")
    except ZoneInfoNotFoundError:
        local = None
    counts, pairs_by_date_group, durations = Counter(), Counter(), []
    with ZipFile(args.archive) as archive:
        for pair in pairs:
            shared = []
            for key in pair:
                gps, _, size = verified_member(archive, cohort[key], "gps", "save_var_gps")
                first, last = map(matlab_datetime, (float(gps[0, 4]), float(gps[-1, 4])))
                nominal = datetime.strptime(key[1], "%Y%m%d").date()
                match_utc = first.date() <= nominal <= last.date()
                match_local = local and first.astimezone(local).date() <= nominal <= last.astimezone(local).date()
                counts.update(gps_bytes_compressed=size, matching_utc_calendar_day=int(match_utc))
                if local:
                    counts["matching_pittsburgh_calendar_day"] += int(match_local)
                shared.append((int(match_utc), int(bool(match_local))))
                durations.append((last - first).total_seconds())
            counts[f"pairs_with_{sum(x[0] for x in shared)}_nominal_dates_within_utc_span"] += 1
            if local:
                counts[f"pairs_with_{sum(x[1] for x in shared)}_nominal_dates_within_pittsburgh_span"] += 1
            pairs_by_date_group[tuple(sorted((pair[0][1], pair[1][1])))] += 1
    write_json(args.output, {"source_phase3_commit": SOURCE, "source_sha256": digest(Path(__file__)),
                            "counts": dict(counts), "pairs": len(pairs), "matched_gps_members_read": 2 * len(pairs),
                            "date_group_pair_multiplicity": sorted(pairs_by_date_group.values(), reverse=True),
                            "gps_seconds_p05_p50_p95": np.quantile(durations, [.05, .5, .95]).tolist(),
                            "pittsburgh_time_zone_available": local is not None,
                            "wall_seconds": perf_counter() - start,
                            "scope": "Calendar concordance under UTC and Pittsburgh local interpretations of the exported GPS serials. No ground-truth acquisition date adjudication."})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("archive", "manifest", "qc-private", "features", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    run(parser.parse_args())
