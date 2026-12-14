"""Count waveform availability around Beechview service milestones from authenticated metadata."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from run_dr_train_canonical_numeric_qc import write_json
from run_phase3_waveforms import check_membership

CLOSURE = "20160327"
REOPENING = "20160925"


def coverage(cohort):
    counts = Counter()
    for vehicle, day, _, _, region, _ in cohort:
        period = ("before" if day < CLOSURE else "after_reopening" if day >= REOPENING else "closed")
        counts[vehicle, "all_regions", period] += 1
        if region == 4:
            counts[vehicle, "region4", period] += 1
    return {
        "published_date_min": min(key[1] for key in cohort),
        "published_date_max": max(key[1] for key in cohort),
        "closure_service_boundary": CLOSURE,
        "reopening_service_boundary": REOPENING,
        "counts": [
            {"vehicle": vehicle, "scope": scope, **{
                period: counts[vehicle, scope, period] for period in ("before", "closed", "after_reopening")}}
            for vehicle in sorted({key[0] for key in cohort}) for scope in ("all_regions", "region4")
        ],
        "scope": "Date availability only. Region and date do not establish observed project-track exposure.",
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("archive", "manifest", "qc-private", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    cohort, provenance = check_membership(args.archive, args.manifest, args.qc_private)
    write_json(args.output, {**provenance, **coverage(cohort)})
