"""Evidence-level admission for prospective corrective-maintenance observations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateEvidence:
    kind: str
    in_scope: bool = True
    conflict: bool = False
    within_measured_support: bool | None = None
    execution_verified: bool = False
    location_verified: bool = False
    time_and_horizon_verified: bool = False
    followup_complete: bool = False
    no_qualifying_event: bool = False


def classify(record):
    if record.kind not in {"schedule", "reported_work", "negative_window"}:
        raise ValueError("Unknown evidence kind")
    if not record.in_scope:
        return "EXCLUDED"
    if record.conflict:
        return "AMBIGUOUS"
    if record.within_measured_support is False:
        return "OUTSIDE_RECORDING_COVERAGE"
    if record.kind == "schedule":
        return "SCHEDULE_ONLY"
    if record.kind == "reported_work" and not record.execution_verified:
        return "EXECUTION_UNVERIFIED"
    if record.within_measured_support is not True or not record.location_verified:
        return "LOCATION_UNVERIFIED"
    if not record.time_and_horizon_verified:
        return "TIME_UNVERIFIED"
    if not record.followup_complete or (record.kind == "negative_window" and not record.no_qualifying_event):
        return "FOLLOWUP_UNVERIFIED"
    return "VERIFIED_POSITIVE" if record.kind == "reported_work" else "VERIFIED_NEGATIVE"
