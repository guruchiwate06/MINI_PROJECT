"""Verify completeness, integrity, and privacy/path hygiene of all PCMC campaign deliverables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "research" / "physics_calibrated_multiscale_consensus"
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
CONFIGS = ROOT / "configs"
FIGURES = ROOT / "figures"

REQUIRED_DELIVERABLES = [
    "PCMC_REFERENCE_REPRODUCTION.md",
    "PHYSICAL_SENSOR_REGISTRATION_AUDIT.md",
    "MULTICHANNEL_EVENT_TIMING.md",
    "REGISTRATION_CORRECTION_EXPERIMENTS.md",
    "RF_FEATURE_ORDER_FORENSICS.md",
    "DETECTOR_STABILITY_EXPERIMENTS.md",
    "ENSEMBLE_CONVERGENCE_ANALYSIS.md",
    "MULTISCALE_PEAK_CORRESPONDENCE.md",
    "PEAK_PERSISTENCE_AND_CONSENSUS.md",
    "CONSTRAINED_ORACLE_HEADROOM.md",
    "VEHICLE_DYNAMICS_LITERATURE_REVIEW.md",
    "PHYSICS_SIGNAL_RESPONSE_ANALYSIS.md",
    "CROSS_CHANNEL_CONSISTENCY_STUDY.md",
    "NUISANCE_RESPONSE_DIAGNOSTICS.md",
    "PHYSICALLY_JUSTIFIED_CANDIDATE_RANKING.md",
    "SELF_SUPERVISED_FEASIBILITY_AND_RESULTS.md",
    "PCMC_ARCHITECTURE_SPECIFICATION.md",
    "PCMC_CONSTRAINED_SELECTION_FORMULATION.md",
    "PCMC_EXPERIMENT_PROTOCOL.md",
    "PCMC_EXPERIMENT_REGISTRY.csv",
    "PCMC_LEAKAGE_AND_EXPOSURE_AUDIT.md",
    "PCMC_BASELINE_COMPARISON.md",
    "PCMC_SITE_LEVEL_GAIN_LOSS.md",
    "PCMC_ROBUSTNESS_ANALYSIS.md",
    "PCMC_COMPUTE_PROFILE.md",
    "PCMC_NOVELTY_ASSESSMENT.md",
    "PCMC_INDEPENDENT_VALIDATION_PROTOCOL.md",
    "PCMC_IEEE_PAPER_DECISION.md",
    "PCMC_FINAL_RESEARCH_REPORT.md",
]

REQUIRED_EVIDENCE = [
    "phase_a_reproduction.csv",
    "phase_b_gps_timestamp_audit.csv",
    "phase_b_multichannel_timing_summary.csv",
    "phase_b_directional_lag_estimates.csv",
    "phase_b_registration_interventions_dev.csv",
    "phase_b_summary.json",
    "phase_c_feature_order_dev.csv",
    "phase_c_ensemble_convergence_dev.csv",
    "phase_c_summary.json",
    "phase_d_oracle_headroom_dev.csv",
    "phase_d_correspondence_stats_dev.csv",
    "phase_d_consensus_dev.csv",
    "phase_e_physics_response_dev.csv",
    "phase_e_nuisance_speed_dev.csv",
    "phase_f_transparent_rules_dev.csv",
    "phase_ef_summary.json",
    "phase_j_dev_ladder.csv",
    "frozen_pcmc_replay.csv",
    "frozen_pcmc_by_site.csv",
    "frozen_pcmc_loso.csv",
    "frozen_pcmc_strata.csv",
    "frozen_pcmc_perturbations.csv",
    "frozen_pcmc_oracle_bounds.csv",
    "phase_k_replay_telemetry.json",
]

REQUIRED_CONFIGS = [
    "pcmc_reference_freeze.json",
    "pcmc_frozen_model.json",
]

FORBIDDEN_SUBSTRINGS = [
    "pcmc_private",
    "cprr_private",
    "private_cache",
    "acceleration.npy",
    ".pt\"",
    "C:\\Users\\",
    "E:\\Mini-Project\\data",
]


def main() -> int:
    missing_docs = [d for d in REQUIRED_DELIVERABLES if not (ROOT / d).exists() or (ROOT / d).stat().st_size == 0]
    missing_ev = [e for e in REQUIRED_EVIDENCE if not (EVIDENCE / e).exists() or (EVIDENCE / e).stat().st_size == 0]
    missing_cfg = [c for c in REQUIRED_CONFIGS if not (CONFIGS / c).exists() or (CONFIGS / c).stat().st_size == 0]
    figs = sorted(FIGURES.glob("*.png")) if FIGURES.exists() else []

    if missing_docs:
        print(f"MISSING OR EMPTY DELIVERABLES: {missing_docs}", file=sys.stderr)
        return 1
    if missing_ev:
        print(f"MISSING OR EMPTY EVIDENCE: {missing_ev}", file=sys.stderr)
        return 1
    if missing_cfg:
        print(f"MISSING OR EMPTY CONFIGS: {missing_cfg}", file=sys.stderr)
        return 1
    if len(figs) < 7:
        print(f"EXPECTED >= 7 FIGURES, FOUND {len(figs)}: {[f.name for f in figs]}", file=sys.stderr)
        return 1

    oracle_txt = (ROOT / "CONSTRAINED_ORACLE_HEADROOM.md").read_text(encoding="utf-8")
    if "NONDEPLOYABLE" not in oracle_txt.upper():
        print("CONSTRAINED_ORACLE_HEADROOM.md must explicitly disclose NONDEPLOYABLE oracle status", file=sys.stderr)
        return 1

    telem = json.loads((EVIDENCE / "phase_k_replay_telemetry.json").read_text(encoding="utf-8"))
    if int(telem.get("test_exposure_count", 0)) != 1:
        print(f"Expected test_exposure_count == 1, got {telem.get('test_exposure_count')}", file=sys.stderr)
        return 1

    text_files = list(ROOT.glob("*.md")) + list(ROOT.glob("*.csv")) + list(EVIDENCE.glob("*.csv")) + list(EVIDENCE.glob("*.json")) + list(CONFIGS.glob("*.json"))
    leaks = []
    for p in text_files:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for sub in FORBIDDEN_SUBSTRINGS:
            if sub in txt:
                leaks.append((p.name, sub))
    if leaks:
        print(f"PRIVACY/PATH HYGIENE VIOLATIONS: {leaks}", file=sys.stderr)
        return 1

    print(
        f"PCMC evidence verification PASSED: {len(REQUIRED_DELIVERABLES)} deliverables, "
        f"{len(REQUIRED_EVIDENCE)} evidence files, {len(REQUIRED_CONFIGS)} configs, "
        f"{len(figs)} figures, test_exposure_count={telem['test_exposure_count']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
