"""Eligibility and leakage checks for a prospective maintenance endpoint."""

from dataclasses import dataclass
from datetime import date, timedelta

HORIZON = timedelta(days=30)


@dataclass(frozen=True)
class Observation:
    as_of: date
    asset_id: str
    acquisition_id: str
    track_reference_verified: bool
    followup_through: date | None
    executed_date: date | None = None
    execution_verified: bool = False
    work_link_verified: bool = False
    episode_id: str | None = None


def outcome(row):
    """Return 0/1 only with verified track linkage and complete ascertainment."""
    horizon_end = row.as_of + HORIZON
    if (not row.track_reference_verified or not row.asset_id or not row.acquisition_id
            or row.followup_through is None or row.followup_through < horizon_end):
        return None
    if row.executed_date is None:
        return 0 if row.episode_id is None and not row.execution_verified else None
    if not row.execution_verified or not row.work_link_verified or not row.episode_id:
        return None
    return int(row.as_of < row.executed_date <= horizon_end)


def forward_split(rows, cutoff, held_assets=frozenset()):
    """Use only labeled windows, purge at the boundary and reject shared episodes."""
    train, test = [], []
    for i, row in enumerate(rows):
        if outcome(row) is None:
            continue
        if row.as_of + HORIZON < cutoff and row.asset_id not in held_assets:
            train.append(i)
        if row.as_of >= cutoff and (not held_assets or row.asset_id in held_assets):
            test.append(i)
    for field in ("acquisition_id", "episode_id"):
        left = {getattr(rows[i], field) for i in train}
        right = {getattr(rows[i], field) for i in test}
        if (left & right) - {None}:
            raise ValueError(f"Cross-split overlap on {field}")
    return train, test
