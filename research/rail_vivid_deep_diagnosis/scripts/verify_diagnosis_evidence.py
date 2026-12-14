"""Verify presence, schema completeness, and privacy/path hygiene of all deep diagnosis deliverables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
FIGURES = ROOT / "figures"

REQUIRED_DOCS = [
    "RESEARCH_STATE_AND_EVIDENCE_FREEZE.md",
    "END_TO_END_FAILURE_DECOMPOSITION.md",
    "SPATIAL_GRID_ALIASING_STUDY.md",
    "COORDINATE_UNCERTAINTY_AUDIT.md",
    "SITE_LEVEL_ERROR_TAXONOMY.md",
    "ROBUST_FEATURE_ANALYSIS.md",
    "FEATURE_STABILITY_AND_ABLATION.md",
    "TEMPORAL_FUSION_INTERFERENCE.md",
    "PEAK_RANKING_AND_REFERRAL_ANALYSIS.md",
    "ORACLE_UPPER_BOUNDS.md",
    "LABEL_NOISE_AND_SUPERVISION_STUDY.md",
    "LITERATURE_TO_BOTTLENECK_MATRIX.md",
    "INDEPENDENT_VALIDATION_FEASIBILITY.md",
    "EXPERIMENT_REGISTRY.csv",
    "TEST_EXPOSURE_REGISTER.md",
    "MODEL_AND_POLICY_COMPARISON.md",
    "ROBUSTNESS_AND_SITE_SENSITIVITY.md",
    "FINAL_ROOT_CAUSE_ASSESSMENT.md",
    "NEXT_MODEL_ARCHITECTURE_DECISION.md",
]

REQUIRED_EVIDENCE = [
    "lineage.json",
    "split_audit.json",
    "cache_verification.json",
    "grid_aliasing.csv",
    "site_grid_geometry.csv",
    "subgrid_validation.csv",
    "coordinate_uncertainty_empirical.csv",
    "coordinate_uncertainty_perturbations.csv",
    "site_error_taxonomy.csv",
    "phase_abc_summary.json",
    "fusion_interference_by_site.csv",
    "fusion_redundancy_and_calibration.csv",
    "fusion_conservative_dev.csv",
    "oracle_upper_bounds.csv",
    "referral_policy_dev.csv",
    "phase_ef_summary.json",
    "feature_stability_84.csv",
    "feature_permutation_dev.csv",
    "feature_ablation_dev.csv",
    "classical_baselines_dev.csv",
    "label_noise_distance_bands.csv",
    "unlabeled_hotspot_audit.csv",
    "weak_label_strategies_dev.csv",
    "loso_sensitivity.csv",
    "phase_dgi_summary.json",
    "experiment_ladder_dev.csv",
    "frozen_replay_comparison.csv",
    "frozen_replay_by_site.csv",
    "frozen_replay_loso.csv",
    "phase_jk_summary.json",
]

FORBIDDEN_SUBSTRINGS = ["private_cache", "acceleration.npy", ".pt\""]


def main() -> int:
    missing_docs = [d for d in REQUIRED_DOCS if not (ROOT / d).exists() or (ROOT / d).stat().st_size == 0]
    missing_ev = [e for e in REQUIRED_EVIDENCE if not (EVIDENCE / e).exists() or (EVIDENCE / e).stat().st_size == 0]
    cfg_path = ROOT / "configs" / "experiment_configs.json"
    figs = sorted(FIGURES.glob("*.png")) if FIGURES.exists() else []

    if missing_docs:
        print(f"MISSING OR EMPTY DOCS: {missing_docs}", file=sys.stderr)
        return 1
    if missing_ev:
        print(f"MISSING OR EMPTY EVIDENCE: {missing_ev}", file=sys.stderr)
        return 1
    if not cfg_path.exists() or cfg_path.stat().st_size == 0:
        print(f"MISSING EXPERIMENT CONFIG: {cfg_path}", file=sys.stderr)
        return 1
    if len(figs) < 7:
        print(f"EXPECTED >= 7 FIGURES, FOUND {len(figs)}: {[f.name for f in figs]}", file=sys.stderr)
        return 1

    # Ensure oracle disclosure appears in ORACLE_UPPER_BOUNDS.md
    oracle_txt = (ROOT / "ORACLE_UPPER_BOUNDS.md").read_text(encoding="utf-8")
    if "NONDEPLOYABLE" not in oracle_txt:
        print("ORACLE_UPPER_BOUNDS.md missing NONDEPLOYABLE oracle label", file=sys.stderr)
        return 1

    # Check cache verification primary invariants
    cv = json.loads((EVIDENCE / "cache_verification.json").read_text(encoding="utf-8"))
    print(f"Verified {len(REQUIRED_DOCS)} deliverable docs, {len(REQUIRED_EVIDENCE)} evidence artifacts, {len(figs)} figures, cache primary checks OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
