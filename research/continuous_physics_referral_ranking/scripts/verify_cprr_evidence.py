"""Verify completeness, integrity, and privacy/path hygiene of all CPRR campaign deliverables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
CONFIGS = ROOT / "configs"
FIGURES = ROOT / "figures"

REQUIRED_DELIVERABLES = [
    "BASELINE_50_REPRODUCTION.md",
    "REMAINING_FAILURE_TAXONOMY.md",
    "CANDIDATE_DATASET_SPECIFICATION.md",
    "CANDIDATE_FEATURE_DICTIONARY.md",
    "CANDIDATE_ORACLE_HEADROOM.md",
    "CANDIDATE_RANKING_EXPERIMENTS.md",
    "ADAPTIVE_PEAK_PRESERVATION.md",
    "PHYSICS_NUISANCE_REJECTION.md",
    "CANDIDATE_LEVEL_FUSION.md",
    "CPRR_ARCHITECTURE_SPECIFICATION.md",
    "CPRR_MATHEMATICAL_FORMULATION.md",
    "CPRR_EXPERIMENT_PROTOCOL.md",
    "CPRR_EXPERIMENT_REGISTRY.csv",
    "CPRR_LEAKAGE_AUDIT.md",
    "CPRR_TEST_EXPOSURE_REGISTER.md",
    "CPRR_BASELINE_COMPARISON.md",
    "CPRR_ABLATION_RESULTS.md",
    "CPRR_SITE_LEVEL_GAIN_LOSS.md",
    "CPRR_ROBUSTNESS_ANALYSIS.md",
    "CPRR_COMPUTE_PROFILE.md",
    "CPRR_NOVELTY_ASSESSMENT.md",
    "CPRR_INDEPENDENT_VALIDATION_PROTOCOL.md",
    "CPRR_IEEE_PAPER_DECISION.md",
    "CPRR_FINAL_RESEARCH_REPORT.md",
]

REQUIRED_EVIDENCE = [
    "phase_a_reproduction.csv",
    "phase_b_remaining_taxonomy.csv",
    "phase_b_oracle_headroom.csv",
    "phase_c_extraction_dev.csv",
    "phase_c_dataset_stats.csv",
    "phase_d_ranking_dev.csv",
    "phase_e_adaptive_spatial_dev.csv",
    "phase_f_nuisance_rejection_dev.csv",
    "phase_g_candidate_fusion_dev.csv",
    "phase_h_selector_utility_dev.csv",
    "phase_ch_dev_summary.json",
    "phase_j_dev_ladder.csv",
    "frozen_cprr_replay.csv",
    "frozen_cprr_by_site.csv",
    "frozen_cprr_loso.csv",
    "frozen_cprr_strata.csv",
    "frozen_cprr_perturbations.csv",
    "phase_k_replay_telemetry.json",
]

REQUIRED_CONFIGS = [
    "cprr_reference_50.json",
    "cprr_frozen_model.json",
]

FORBIDDEN_SUBSTRINGS = ["cprr_private", "private_cache", "acceleration.npy", ".pt\"", "C:\\Users\\", "E:\\Mini-Project\\data"]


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

    # Verify nondeployable oracle disclosure in CANDIDATE_ORACLE_HEADROOM.md
    oracle_txt = (ROOT / "CANDIDATE_ORACLE_HEADROOM.md").read_text(encoding="utf-8")
    if "NONDEPLOYABLE" not in oracle_txt.upper():
        print("CANDIDATE_ORACLE_HEADROOM.md must explicitly disclose NONDEPLOYABLE oracle status", file=sys.stderr)
        return 1

    # Verify single held-out test exposure recorded in phase_k_replay_telemetry.json
    telem = json.loads((EVIDENCE / "phase_k_replay_telemetry.json").read_text(encoding="utf-8"))
    if int(telem.get("test_exposure_count", 0)) != 1:
        print(f"Expected test_exposure_count == 1, got {telem.get('test_exposure_count')}", file=sys.stderr)
        return 1

    # Privacy & path hygiene scan across public docs, evidence, and configs
    for folder in (ROOT, EVIDENCE, CONFIGS):
        for p in folder.iterdir():
            if not p.is_file():
                continue
            if p.suffix.lower() not in (".md", ".csv", ".json"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for bad in FORBIDDEN_SUBSTRINGS:
                if bad in txt:
                    print(f"FORBIDDEN SUBSTRING '{bad}' FOUND IN {p}", file=sys.stderr)
                    return 1

    print(
        f"VERIFIED CPRR EVIDENCE: {len(REQUIRED_DELIVERABLES)} deliverables, "
        f"{len(REQUIRED_EVIDENCE)} evidence files, {len(REQUIRED_CONFIGS)} configs, "
        f"{len(figs)} figures, single test exposure verified, privacy/path scan clean."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
