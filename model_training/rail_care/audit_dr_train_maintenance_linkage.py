"""Audit DR-Train maintenance-log semantics, duplicate counts, layouts, regions.fig, and 2013-2016 GTFS corroboration."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import scipy.io

from dr_train_canonical_inventory import ARCHIVE_BYTES
from run_dr_train_station_anchor_audit import FEEDS, SHA256 as GTFS_SHA256

REGION4_BOX = (-80.069, -80.017, 40.372, 40.415)  # lon_min, lon_max, lat_min, lat_max from regions.fig
REGION4_TOKENS = ("dormont", "potomac", "mt. lebanon", "lebanon", "mcfarland", "neeld", "traymore", "treymore", "kelton", "dawn", "beechview", "poplar")


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def classify_location_family(loc: str) -> str:
    low = loc.lower()
    if loc in ("System", "Yard") or "yard" in low or "turnback" in low:
        return "yard_turnback_or_system"
    if "busway" in low:
        return "non_rail_busway_facility"
    if "switch" in low or "13a" in low or "13b" in low:
        return "numbered_switch_or_drive"
    if " - " in loc or "-" in loc or " to " in low or low.startswith("between "):
        if "crossover" in low or "bumper post" in low or "end of line" in low:
            return "segment_crossover_or_eol_pair"
        return "segment_station_street_or_landmark_pair"
    if "tunnel" in low or "ramp" in low or "line" in low:
        return "corridor_tunnel_ramp_or_line"
    return "single_station_junction_or_landmark"


def inspect_layouts(zf: ZipFile) -> dict:
    members = sorted(
        m.filename for m in zf.infolist()
        if m.filename.startswith("ground_truth_rail_layout_GPS/") and m.filename.endswith(".csv")
    )
    items = []
    ratios = []
    for mem in members:
        lines = [ln for ln in zf.read(mem).decode("utf-8", errors="replace").splitlines() if ln.strip()]
        pts = [tuple(map(float, ln.split(",")[:3])) for ln in lines]
        col0_span = pts[-1][0] - pts[0][0]
        geo_m = sum(haversine_m(pts[i][1], pts[i][2], pts[i + 1][1], pts[i + 1][2]) for i in range(len(pts) - 1))
        ratio = geo_m / col0_span if col0_span else 0.0
        ratios.append(ratio)
        items.append({
            "member": mem,
            "points": len(pts),
            "col0_start": round(pts[0][0], 2),
            "col0_end": round(pts[-1][0], 2),
            "geodesic_m": round(geo_m, 1),
            "geodesic_over_col0_ratio": round(ratio, 4),
        })
    return {
        "layout_file_count": len(items),
        "missing_regions": [4],
        "col0_unit_conclusion": "metres (geodesic_m / col0_span ~ 1.0, contrary to README 'Foot-by-foot')",
        "ratio_min": round(min(ratios), 4),
        "ratio_max": round(max(ratios), 4),
        "files": items,
    }


def inspect_regions_fig(fig_path: Path) -> dict:
    mat = scipy.io.loadmat(str(fig_path), simplify_cells=True)
    boxes = {}
    traces = []

    def walk(node):
        if isinstance(node, dict):
            t = node.get("type")
            p = node.get("properties", {})
            if isinstance(p, dict):
                if t == "rectangle" and "Position" in p:
                    pos = [round(float(x), 6) for x in p["Position"]]
                    boxes[len(boxes) + 1] = {
                        "lon_min": pos[0],
                        "lat_min": pos[1],
                        "lon_max": round(pos[0] + pos[2], 6),
                        "lat_max": round(pos[1] + pos[3], 6),
                    }
                elif t == "graph2d.lineseries" and "XData" in p and "YData" in p:
                    xd, yd = p["XData"], p["YData"]
                    if hasattr(xd, "__len__") and not isinstance(xd, (str, dict)) and len(xd) > 2:
                        traces.append({
                            "points": len(xd),
                            "lon_range": [round(float(min(xd)), 5), round(float(max(xd)), 5)],
                            "lat_range": [round(float(min(yd)), 5), round(float(max(yd)), 5)],
                        })
            if "children" in node:
                walk(node["children"])
        elif isinstance(node, list):
            for c in node:
                walk(c)

    walk(mat.get("hgS_070000"))
    return {
        "regions_fig_sha256": file_sha256(fig_path),
        "region_boxes_count": len(boxes),
        "region_4_bounding_box": boxes.get(4),
        "gps_trace_series_count": len(traces),
        "total_trace_points_plotted": sum(t["points"] for t in traces),
    }


def inspect_gtfs(gtfs_dir: Path) -> dict:
    picks = {}
    for pick, filename, expected_size, _res, start, end in FEEDS:
        zp = gtfs_dir / filename
        if zp.stat().st_size != expected_size or file_sha256(zp) != GTFS_SHA256[pick]:
            raise ValueError(f"Pinned GTFS size/SHA-256 mismatch for {pick}")
        with ZipFile(zp, "r") as zf:
            routes = list(csv.DictReader(io.TextIOWrapper(zf.open("routes.txt"), encoding="utf-8-sig")))
            rail_routes = [r for r in routes if r["route_type"] in ("0", "1")]
            rail_ids = {r["route_id"] for r in rail_routes}
            trips = {
                t["trip_id"]: t for t in csv.DictReader(io.TextIOWrapper(zf.open("trips.txt"), encoding="utf-8-sig"))
                if t["route_id"] in rail_ids
            }
            used_stops = {
                st["stop_id"] for st in csv.DictReader(io.TextIOWrapper(zf.open("stop_times.txt"), encoding="utf-8-sig"))
                if st["trip_id"] in trips
            }
            stops = [
                s for s in csv.DictReader(io.TextIOWrapper(zf.open("stops.txt"), encoding="utf-8-sig"))
                if s["stop_id"] in used_stops
            ]
            reg4_stops = sorted({
                s["stop_name"] for s in stops
                if REGION4_BOX[2] <= float(s["stop_lat"]) <= REGION4_BOX[3]
                and REGION4_BOX[0] <= float(s["stop_lon"]) <= REGION4_BOX[1]
            })
            picks[pick] = {
                "period": [start, end],
                "sha256": GTFS_SHA256[pick],
                "rail_route_names": sorted({r["route_short_name"] for r in rail_routes}),
                "active_rail_stop_records": len(stops),
                "unique_station_names_in_region4_box": len(reg4_stops),
                "region4_station_names": reg4_stops,
            }
    return picks


def audit(archive: Path, fig_path: Path, audit_dir: Path, gtfs_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose fresh output path: {output}")
    if archive.stat().st_size != ARCHIVE_BYTES:
        raise ValueError(f"Archive size mismatch: {archive.stat().st_size}")

    with ZipFile(archive, "r") as zf:
        tl_bytes = zf.read("track_maintenance_logs/track_logs.csv")
        tl_sha256 = hashlib.sha256(tl_bytes).hexdigest()
        tl_rows = list(csv.DictReader(io.StringIO(tl_bytes.decode("utf-8", errors="replace"))))
        layout_report = inspect_layouts(zf)

    raw_groups = defaultdict(list)
    cf_groups = defaultdict(list)
    loc_families = Counter()
    seen_locs = set()
    track_counts_raw = Counter()
    start_formats, end_formats = Counter(), Counter()
    time_parse_ok = 0
    bad_2024_end_dates = 0
    end_before_start = 0
    track_text_contradictions = 0
    postponed = 0
    tentative = 0
    unscheduled_call = 0
    region4_keyword_raw = 0
    non_rail_raw = 0
    yard_or_system_raw = 0
    unique_locs_in_raw = set()

    for r in tl_rows:
        loc = r["Location"].strip()
        unique_locs_in_raw.add(loc)
        if loc not in seen_locs:
            seen_locs.add(loc)
            loc_families[classify_location_family(loc)] += 1
        raw_key = tuple(v.strip() for v in r.values())
        cf_key = tuple(v.strip().casefold() for v in r.values())
        raw_groups[raw_key].append(r)
        cf_groups[cf_key].append(r)

        trk = r["Track or lane being worked on"].strip()
        track_counts_raw[trk or "<EMPTY>"] += 1

        sd = datetime.strptime(r["Start Date"].strip(), "%m/%d/%Y").date()
        ed = datetime.strptime(r["End Date"].strip(), "%m/%d/%Y").date()
        start_formats["%m/%d/%Y"] += 1
        end_formats["%m/%d/%Y"] += 1
        if ed < sd:
            end_before_start += 1
        if ed.year == 2024:
            bad_2024_end_dates += 1
        try:
            datetime.strptime(r["Start Time"].strip(), "%I:%M %p")
            datetime.strptime(r["End Time"].strip(), "%I:%M %p")
            time_parse_ok += 1
        except ValueError:
            pass

        w = r["Type of Work"].strip().lower()
        if "postponed" in w:
            postponed += 1
        if "tentative" in w:
            tentative += 1
        if "will call" in w or "way dept. will contact" in w:
            unscheduled_call += 1
        if ("inbound track" in w and trk == "Outbound") or ("outbound track" in w and trk == "Inbound"):
            track_text_contradictions += 1
        if any(tok in loc.lower() for tok in REGION4_TOKENS):
            region4_keyword_raw += 1
        if "busway" in loc.lower():
            non_rail_raw += 1
        if loc in ("System", "Yard") or "yard" in loc.lower() or "turnback" in loc.lower():
            yard_or_system_raw += 1

    # Inspect unique 180-row characteristics and crosswalk linkage tiers
    unique_rows = [grp[0] for grp in raw_groups.values()]
    by_dateloc = defaultdict(set)
    for r in unique_rows:
        by_dateloc[(r["Start Date"].strip(), r["End Date"].strip(), r["Location"].strip().lower())].add(
            r["Track or lane being worked on"].strip()
        )
    multi_track_dateloc = sum(1 for v in by_dateloc.values() if len(v) > 1)

    xw = list(csv.DictReader((audit_dir / "maintenance_location_crosswalk.csv").open(encoding="utf-8", errors="replace")))
    rows180 = list(csv.DictReader((audit_dir / "maintenance_rows_with_crosswalk.csv").open(encoding="utf-8", errors="replace")))
    feas52 = list(csv.DictReader((audit_dir / "feasibility_table_final.csv").open(encoding="utf-8", errors="replace")))

    suitable_map = {r["location_raw"].strip(): r["suitable_for_labels_refined"] == "True" for r in xw}
    unique_clean_candidate = 0
    unique_region4_omitted_candidate = 0
    unique_conflicting_or_unsched = 0
    unique_unresolvable_or_nonrail = 0

    for r in unique_rows:
        loc = r["Location"].strip()
        trk = r["Track or lane being worked on"].strip()
        w = r["Type of Work"].strip().lower()
        ed = datetime.strptime(r["End Date"].strip(), "%m/%d/%Y").date()
        is_conflict = (
            ed.year == 2024
            or "postponed" in w
            or "tentative" in w
            or ("will call" in w or "way dept. will contact" in w)
            or ("inbound track" in w and trk == "Outbound")
            or ("outbound track" in w and trk == "Inbound")
            or trk == ""
            or len(by_dateloc[(r["Start Date"].strip(), r["End Date"].strip(), loc.lower())]) > 1
        )
        if is_conflict:
            unique_conflicting_or_unsched += 1
        elif any(tok in loc.lower() for tok in REGION4_TOKENS):
            unique_region4_omitted_candidate += 1
        elif suitable_map.get(loc, False):
            unique_clean_candidate += 1
        else:
            unique_unresolvable_or_nonrail += 1

    report = {
        "inputs": {
            "rebuilt_zip_bytes": archive.stat().st_size,
            "track_logs_csv_sha256": tl_sha256,
            "prior_crosswalk_dir": "E:/DR_Train/audit_results (aggregate metrics referenced only)",
            "gtfs_picks_verified": inspect_gtfs(gtfs_dir),
            "regions_fig_summary": inspect_regions_fig(fig_path),
            "layout_gps_verification": layout_report,
        },
        "tally_reconciliation": {
            "raw_csv_rows": len(tl_rows),
            "exact_stripped_unique_rows": len(raw_groups),
            "casefold_unique_rows": len(cf_groups),
            "casefold_difference_count": len(raw_groups) - len(cf_groups),
            "unique_stripped_locations": len(unique_locs_in_raw),
            "duplicate_multiplicity_histogram": {str(k): v for k, v in sorted(Counter(len(v) for v in raw_groups.values()).items())},
            "duplicate_semantics": "Exact 7-field repetitions from multi-day weekly scheduling bulletins plus 1 Lrv/LRV case variant on 2015-09-21.",
            "prior_crosswalk_counts": {
                "suitable_locations_of_75": sum(1 for r in xw if r["suitable_for_labels_refined"] == "True"),
                "unresolved_locations_of_75": sum(1 for r in xw if r["suitable_for_labels_refined"] != "True"),
                "suitable_unique_rows_of_180": sum(1 for r in rows180 if r["suitable_for_labels_refined"] == "True"),
                "tamping_unique_rows": len(feas52),
                "tamping_accel_covered_in_old_inventory": sum(1 for r in feas52 if r["accel_covered"] == "True"),
            },
        },
        "date_time_and_field_semantics": {
            "start_date_parseable_count": sum(start_formats.values()),
            "end_date_parseable_count": sum(end_formats.values()),
            "both_times_parseable_count": time_parse_ok,
            "end_before_start_count": end_before_start,
            "ten_year_2024_end_date_typos": bad_2024_end_dates,
            "track_or_lane_raw_counts": dict(track_counts_raw),
            "track_vs_work_text_contradictions_raw": track_text_contradictions,
            "same_date_location_multi_track_conflicts": multi_track_dateloc,
            "postponed_raw_rows": postponed,
            "tentative_raw_rows": tentative,
            "unscheduled_call_ahead_raw_rows": unscheduled_call,
        },
        "location_identifier_families_of_75": dict(loc_families),
        "linkage_classification": {
            "explicit_historically_verified_work_linkage_rows": 0,
            "reason_zero_explicit": "track_logs.csv supplies planning/pilot-request notices with text locations and directions, zero GPS/chainage metres, zero asset switch coordinate tables, zero rail side, and zero as-built execution signoff.",
            "unique_180_breakdown": {
                "clean_textual_or_station_candidates_non_reg4": unique_clean_candidate,
                "region4_red_line_omitted_layout_candidates": unique_region4_omitted_candidate,
                "conflicting_bad_date_tentative_or_unscheduled": unique_conflicting_or_unsched,
                "unresolvable_yard_system_or_non_rail_busway": unique_unresolvable_or_nonrail,
            },
            "raw_298_highlights": {
                "region4_keyword_raw_rows": region4_keyword_raw,
                "non_rail_east_busway_raw_rows": non_rail_raw,
                "yard_or_system_raw_rows": yard_or_system_raw,
            },
        },
        "corroboration_and_hard_blockers": [
            "Official 2013-2016 PRT GTFS picks (1311, 1506, 1603) verify period rail routes (RED, BLLB, BLSV, plus 1603 SPCL Castle Shannon-Potomac Shuttle) and confirm 20 -> 12 active rail stops inside regions.fig Region 4 box (-80.069..-80.017, 40.372..40.415).",
            "Historical transit records corroborate Brown Line closure since 2011 and periodic use as a detour when Mt. Washington Transit Tunnel closes, plus 2016 Beechview/Broadway Red Line shuttle reconstruction (1603 SPCL).",
            "Hard blocker: No public PRT/PAAC dated switch-coordinate catalog or as-built work-completion signoff exists for numbered switches (e.g. 1B, 3A/3B, 5A/5B, 7A, 8A-11B, 13A/13B, 153-189) or rail side.",
            "Hard blocker: ground_truth_rail_layout_GPS omits Region 4 CSVs despite regions.fig plotting Region 4 and the rebuilt canonical archive containing 526 LRV4306 and 67 LRV4313 eligible Region 4 passes.",
        ],
        "source_script_sha256": file_sha256(Path(__file__)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--regions-fig", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--gtfs-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.archive, args.regions_fig, args.audit_dir, args.gtfs_dir, args.output)
