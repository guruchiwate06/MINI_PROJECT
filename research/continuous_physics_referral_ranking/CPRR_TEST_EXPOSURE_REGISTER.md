# CPRR Historical Test Exposure Register (Phase I)

Full accounting of all historical evaluations touching the `9`-site Rail-VIVID test partitions prior to and during CPRR:

| Campaign / Phase | Dates | Evaluations Performed on Exposed `test` Cohort (`81` opps) | Independent Validation? | Disclosure Status |
| --- | --- | --- | --- | --- |
| **TRACK-OT++ v1 & RAIL-CARE** | Historical | `archive_full` (`10/81`), `archive_local_mean` (`42/81`), `archive_lts` (`44/81`) | No (repeated development) | Frozen reference baselines |
| **V2 & Temporal Repair (`7f66bbf`)** | Dec 2026 | `blend25_narrow` (`44/81`), `rf18_lts` (`47/81`), `rf66` (`42/81`), `rf84` (`41/81`) | No (corridor exposed) | Frozen reference baselines |
| **Deep Diagnosis (`ec20766`)** | Dec 2026 | Grid origin/res sweeps (`450` rows), 9-site taxonomy, nondeployable oracles (`61–68/81`), Exp G frozen replay (`rf18_softambig + cont_box10 = 50/81`) | No (corridor exposed; selected strictly on dev) | Retrospective benchmark |
| **CPRR Phases A–B** | Dec 2026 | Bit-exact `CPRR_REFERENCE_50` (`50/81`) reproduction & 31-miss + oracle headroom audit | No (`test` diagnostic only) | Read-only baseline audit |
| **CPRR Phases C–I** | Dec 2026 | **ZERO `test` evaluations** (`outer_val` + double-disjoint `train_inner_oof` only) | Dev-only | Clean unexposed dev |
| **CPRR Phases J–K** | Dec 2026 | **One single locked retrospective replay** (`test_exposure_count = 1` recorded in [`evidence/phase_k_replay_telemetry.json`](evidence/phase_k_replay_telemetry.json)) comparing dev-locked `CPRR-3f_res25_hgb_morph_det` + frozen ablations across `1, 2, 3` passes, `K∈{1,3,5}`, `tol∈{5,10,15} m`, LOSO, strata, and perturbations; minor post-run evaluator support-scaffold & component-bound clipping fix applied to `test` without altering any model weights, features, hyperparameters, or dev winner selection | Retrospective (`n <= 9` physical sites) | Pre-registered locked replay completed |

**Governing Disclosure:** Any metric reported on the `81` historical opportunities measures retrospective corridor performance across **nine repeated physical sites** (`n_eff <= 9`), never untouched external generalization.
