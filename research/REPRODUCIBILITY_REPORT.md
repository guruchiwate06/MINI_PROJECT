# Reproducibility report

## Frozen inputs and public audit

The GitHub research branch retains historical sources and published comparison tables. Baseline commit `4bcb0bea7e510ba5aaa8bf054915b732f60fe27a` pins the parent research line. The score replay code was frozen at `7515dc54e4c1171f6284ed9ac661ed9039f7d819` before the two replay outputs were published from the RTX 5070 laptop at `57918da94968dd17588b213db8abad1179f4e0dd`. Per-list pairing was summarized separately at `8382bfc08c0c049ec4cb9850285f6f081a9704cb`, with the original per-list file hash pinned to the original protocol.

The text artifact verifier allows LF or CRLF forms only when one form matches the recorded hash. Input cohorts are also verified by exact IDs and numerically checked spatial support fields. The published result audit verifies 1,728 site rows and 192 aggregate cells, checks geometric and sample split metadata, and recomputes the reported site effects. Eight synthetic tests validate selection and matching, including exhaustive small-instance references, missing or nonfinite scores, gaps, duplicate predictions, tie rules and label independence. Exact additive and match objective comparisons use the paired outcomes. Trial resolutions and seeds are frozen in the protocols.

## Commands

Use Python 3.11 and install NumPy, pandas, scipy and scikit-learn in an isolated environment. The published laptop environment used Python 3.11.17, NumPy 2.4.6, scipy 1.17.1, pandas 3.1.1 and scikit-learn 1.9.1. The CPUs on the RTX 5070 host run the archived-score and physical replay commands. Keep distributed research data under the publisher's terms. Always use fresh output directories.

```powershell
python model_training/rail_care/audit_published_evidence.py
python -m unittest discover -s model_training/rail_care -p test_referral_selection.py
python model_training/rail_care/run_physics_baselines.py --output results_physics
python model_training/rail_care/run_referral_optimization.py --output results_referrals --random-draws 1000
python model_training/rail_care/run_frozen_workload.py --available-panel --output results_available_models
python research/figures/build_figures.py
```

Strict all-arm rerun requires locally recovering the missing ablation per-window scores. The camera-only fixed-list extension requires the original matched DINOv2 score trace. The retained score evidence is enough to recheck the core retrospective endpoints without the private caches. The audit reports unavailable data explicitly and does not infer efficacy from old DR-Train metrics. [Experiments](EXPERIMENT_REGISTRY.csv) · [Data provenance](DATASET_PROVENANCE_REPORT.md)

## Manuscript build

The working manuscript and author metadata are supplied locally in Word and Markdown. The public evidence branch provides the report, figures, and the table-verifying builder. [Builder](manuscript/build_manuscript.py) requires python-docx and the retained author template `Rail_VIVID_IEEE_Followup.docx` with SHA-256 `c749c1dcae41d1d4da611ff5a48529b9c3b6c5553fbe95a5d7ef2746c146b4c7`. The manuscript and supplementary figures use the publicly tracked aggregate data and image generation script. The local Word file uses editable paragraphs, tables and OMML equations, with the prior author layout. The official-looking format implies no venue approval. The venue, page limit, blinded submission rules and disclosure requirements are decision dependencies.

The [release smoke check](../model_training/rail_care/check_benchmark_release.py) verifies the published aggregate file digests, row counts and the paired selector report's trace hash. [GitHub Actions configuration](../.github/workflows/railvivid-replay-smoke.yml) runs the metadata audit and synthetic tests on the research branch without training. The nuisance replay runs with `python model_training/rail_care/run_nuisance_controls.py --output results_nuisance`. The 5070 laptop independently verified the nuisance score artifacts at `ca2bf678fb80e7ad829fafbbd38245440985c792` and the wider available panel at `a25481ab6631c95058b75742882fd4b784dec844`.

The review follow-up adds the clean 1,000-draw RAIL-CARE replay and the prospective validation protocol. The replay checks the first 20 historical draws before extending them. The historical station-anchor and external-vibration runners require separately checksum-verified publisher files. [Review response](REVIEW_FOLLOWUP.md) · [Prospective validation](PROSPECTIVE_PROTOCOL.md)

```powershell
python model_training/rail_care/run_clean_block_permutations.py --output results_clean_shuffles
python model_training/rail_care/run_dr_train_station_anchor_audit.py --data <pinned-gtfs-zips> --output results_historical_anchors
python model_training/rail_care/run_citef_interval_pilot.py --data <pinned-mat-files> --output results_citef
```
