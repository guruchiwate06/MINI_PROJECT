"""Seal score-only referrals, then evaluate them against a sealed independent survey."""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
from math import ceil, floor, isfinite
from pathlib import Path

import referral_selection
from referral_selection import greedy, ordered_match

SETTINGS = {"grid_m": 5, "spacing_strictly_over_m": 20, "budget": 3, "match_m": 5}
METHODS = ("physical", "rf", "rf_tcn", "moving_average", "local_rf_tcn")


def value_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def scorer_fingerprints():
    return {path.name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for path in (Path(__file__), Path(referral_selection.__file__))}


def inside(mark, intervals, half_width=0):
    return any(start <= mark - half_width and mark + half_width <= end for start, end in intervals)


def intervals_valid(intervals):
    last = float("-inf")
    for left, right in intervals:
        if not isfinite(left) or not isfinite(right) or not last <= left < right:
            raise ValueError("Support must be sorted nonoverlapping finite intervals")
        last = right


def freeze_scores(manifest):
    if manifest["evidence_type"] not in {"synthetic_fixture", "independent_survey"}:
        raise ValueError("Explicit evidence type required")
    pin = manifest["survey_sha256"]
    if len(pin) != 64 or any(c not in "0123456789abcdef" for c in pin):
        raise ValueError("Require an independent survey digest")
    if set(manifest["scoring_fingerprints"]) != set(METHODS) or not all(manifest["scoring_fingerprints"].values()):
        raise ValueError("All scoring families require a recorded fingerprint")
    evidence_type = manifest["evidence_type"]
    if evidence_type == "independent_survey" and not all(manifest.get(key) for key in (
        "admission_reference", "data_release_and_permission", "blind_custodian", "seal_timestamp"
    )):
        raise ValueError("Field evidence needs a named admission, release, custodian and seal")
    frozen, seen, passes = [], set(), {}
    for block in manifest["blocks"]:
        key = (block["corridor_id"], block["block_id"])
        if not all((*key, block["pass_id"])) or key in seen:
            raise ValueError("Missing or duplicate dispatch identity")
        seen.add(key)
        if passes.setdefault(key[0], block["pass_id"]) != block["pass_id"]:
            raise ValueError("Exactly one designated traversal per corridor")
        lower, upper = block["span_m"]
        survey, common = block["surveyed_intervals_m"], block["common_support_m"]
        intervals_valid([(lower, upper)])
        intervals_valid(survey)
        intervals_valid(common)
        for start, stop in survey:
            if not lower <= start < stop <= upper:
                raise ValueError("Survey intervals must be inside the dispatch block")
        for start, stop in common:
            if not inside((start + stop) / 2, survey, (stop - start) / 2):
                raise ValueError("Common support must have complete blinded survey coverage")
        origin = block["grid_origin_m"]
        grid = SETTINGS["grid_m"]
        if not isfinite(origin):
            raise ValueError("Grid origin must be finite")
        by_index = {}
        for row in block["candidates"]:
            position = row["chainage_m"]
            grid_index = (position - origin) / grid
            if not isfinite(position) or not isfinite(grid_index) or abs(grid_index - round(grid_index)) > 1e-9:
                raise ValueError("Candidate off the fixed grid")
            index = round(grid_index)
            position = origin + index * grid
            if (index in by_index or not inside(position, common, half_width=grid / 2)
                    or not inside(position, survey, half_width=SETTINGS["match_m"])):
                raise ValueError("Candidate is duplicated or lacks common surveyed support")
            if set(row["scores"]) != set(METHODS):
                raise ValueError("All arms require a score or an explicit null at every candidate")
            by_index[index] = row["scores"]
        expected = {
            i for start, stop in common
            for i in range(ceil((start + grid / 2 - origin) / grid),
                           floor((stop - grid / 2 - origin) / grid) + 1)
            if inside(origin + i * grid, survey, half_width=SETTINGS["match_m"])
        }
        if set(by_index) != expected:
            raise ValueError("Every eligible grid cell must have an explicit candidate row")
        lists = {}
        for method in METHODS:
            cells = [(origin + i * grid, scores[method])
                     for i, scores in sorted(by_index.items()) if scores[method] is not None]
            positions = [p for p, _ in cells]
            indices = greedy(positions, [v for _, v in cells], SETTINGS["budget"], SETTINGS["spacing_strictly_over_m"]) if positions else ()
            lists[method] = [positions[i] for i in indices]
        frozen.append({"corridor_id": key[0], "block_id": key[1], "pass_id": block["pass_id"],
                       "budget": SETTINGS["budget"], "span_m": [lower, upper],
                       "surveyed_intervals_m": survey, "common_support_m": common, "referrals": lists})
    by_corridor = defaultdict(list)
    for block in frozen:
        by_corridor[block["corridor_id"]].append(block["span_m"])
    for spans in by_corridor.values():
        intervals_valid(sorted(spans))
    if not frozen:
        raise ValueError("At least one dispatch block is required")
    plan = {"evidence_type": evidence_type, "settings": SETTINGS,
            "survey_sha256": pin, "score_manifest_sha256": value_hash(manifest),
            "scorer_sha256": scorer_fingerprints(),
            "frozen_blocks": frozen}
    return {**plan, "plan_sha256": value_hash(plan)}


def evaluate(plan, survey_bytes):
    plan_fields = {k: v for k, v in plan.items() if k != "plan_sha256"}
    if (value_hash(plan_fields) != plan["plan_sha256"] or plan["settings"] != SETTINGS
            or plan["scorer_sha256"] != scorer_fingerprints()):
        raise ValueError("Frozen plan or scorer changed")
    if hashlib.sha256(survey_bytes).hexdigest() != plan["survey_sha256"]:
        raise ValueError("Survey does not match its preregistered digest")
    blocks = {(block["corridor_id"], block["block_id"]): block for block in plan["frozen_blocks"]}
    last_block = {}
    for key, block in blocks.items():
        if key[0] not in last_block or block["span_m"][1] > blocks[last_block[key[0]]]["span_m"][1]:
            last_block[key[0]] = key
    sites, seen, coordinates = defaultdict(list), set(), set()
    for target in json.loads(survey_bytes)["targets"]:
        key = (target["corridor_id"], target["block_id"])
        site = (key[0], target["site_id"])
        coordinate = target["chainage_m"]
        location = (key[0], coordinate)
        if (site in seen or location in coordinates or key not in blocks
                or not inside(coordinate, blocks[key]["surveyed_intervals_m"])):
            raise ValueError("Survey site repeated, unregistered or outside the surveyed envelope")
        _, right = blocks[key]["span_m"]
        if coordinate == right and last_block[key[0]] != key:
            raise ValueError("Shared block boundaries use the downstream half-open block")
        seen.add(site)
        coordinates.add(location)
        sites[key].append(coordinate)
    by_corridor = defaultdict(lambda: dict(common=[], surveyed=[], visits=defaultdict(list), km=0.0, slots=0))
    for key, block in blocks.items():
        aggregate = by_corridor[key[0]]
        aggregate["common"].extend(site for site in sites[key] if inside(site, block["common_support_m"]))
        aggregate["surveyed"].extend(sites[key])
        aggregate["km"] += sum(b - a for a, b in block["common_support_m"]) / 1000
        aggregate["slots"] += block["budget"]
        for method, visits in block["referrals"].items():
            aggregate["visits"][method].extend(visits)
    corridor, paired = {}, {}
    for key, aggregate in by_corridor.items():
        methods = corridor[key] = {}
        km = aggregate["km"]
        for method, visits in aggregate["visits"].items():
            match, error = ordered_match(visits, aggregate["common"], SETTINGS["match_m"])
            measured, _ = ordered_match(visits, aggregate["surveyed"], SETTINGS["match_m"])
            unmatched = len(visits) - measured
            methods[method] = dict(
                common_matches=match, common_sites=len(aggregate["common"]),
                measured_matches=measured, measured_sites=len(aggregate["surveyed"]),
                referrals=len(visits), unused_slots=aggregate["slots"] - len(visits),
                target_total_localization_error_m=error, common_unmatched_referrals=unmatched,
                eligible_route_km=km, unmatched_referrals_per_eligible_km=unmatched / km if km else None)
        local, moving = methods["local_rf_tcn"], methods["moving_average"]
        n = local["common_sites"]
        paired[key] = (local["common_matches"] - moving["common_matches"]) / n if n else None
    values = [value for value in paired.values() if value is not None]
    return {"evidence_type": plan["evidence_type"], "plan_sha256": plan["plan_sha256"], "corridors": corridor,
            "paired_corridor_difference": paired,
            "equal_corridor_mean_difference": sum(values) / len(values) if values else None}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "score"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--survey", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    if args.command == "score":
        if args.survey is None:
            parser.error("score requires --survey")
        result = evaluate(data, args.survey.read_bytes())
    else:
        result = freeze_scores(data)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
