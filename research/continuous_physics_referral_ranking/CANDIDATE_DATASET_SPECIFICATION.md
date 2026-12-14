# Candidate-Level Dataset Specification (Phase C)

## 1. Shift from Window Classification to Candidate Ranking

Prior models (`rf18`, `rf18_softambig`, `TCN`) assigned binary defect scores independently to `1000`-sample sliding vibration windows (`0.50 s`, `500`-sample hop), leaving candidate generation and `K=3` prioritization to uniform spatial boxcar averaging. **CPRR** converts each traversal's continuous spatial score map (`0.5 m` resolution inside common observed support) into explicit **physical inspection candidates** and learns a **group-level ranking utility** constrained by `> 20 m` referral spacing.

---

## 2. Label-Blind Candidate Generation Rules (`C1`)

All candidate generation rules execute strictly **without target coordinates** ([candidates.py](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_cprr/model_training/cprr/candidates.py), [core.py](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_cprr/model_training/cprr/core.py)):

| Extractor Variant | Source Map | Peak Detection Rule | Deduplication / Refinement | Gap Behavior |
| --- | --- | --- | --- | --- |
| `box10_local_max` *(Primary)* | `cont_box10` (`r=10.0 m`) | Strict/plateau local maxima inside contiguous components | Plateau midpoint index | Splits cleanly across `support_components` (never interpolates gaps) |
| `box10_prominence` | `cont_box10` (`r=10.0 m`) | `scipy.signal.find_peaks` (`dist=3.0 m`, `prom>=0.005`) + monotone edges | Min separation `3.0 m` | Component-bounded |
| `box10_local_max_c25` | `cont_box10` (`r=10.0 m`) | Local maxima + quadratic energy-weighted centroid (`±2.5 m`) | Clipped inside `[cmin+0.05, cmax-0.05]` | Component-bounded |
| `multiscale_union_local_max` | `cont_box10` ∪ `cont_box5` | Local maxima on `box10` plus `box5` peaks `>= 3.0 m` from every `box10` peak in run | Greedy deduplication at `3.0 m` | Component-bounded |

---

## 3. Supervision & Incomplete Negative Handling (`C3`)

Candidate labels are constructed **exclusively against the active fold's training site subset** (`train_site_ids`):
1. **`cand_label = 1` (Positive Association):** Candidate lies within **`<= 5.0 m`** of a documented training site (matching the exact `5.0 m` operational localization gate).
2. **`cand_label = -1` (Ambiguity Buffer — Excluded from Hard Loss):** Candidate lies in **`(5.0 m, 18.0 m]`** around a training site; excluded from binary/pairwise/listwise positive-negative constraints because off-center vibration peaks (`±4–7 m`) commonly trigger here.
3. **`cand_label = 0` (Unlisted Background):** Candidate lies **`> 18.0 m`** from all training sites. Because Deep Diagnosis Phase G proved repeatable impulsive hotspots (`kurt > 17`) exist on unlisted track, **`cand_label = 0` is treated strictly as an "unlisted/competing candidate" rather than a confirmed defect-free rail segment** — motivating pairwise/listwise relative preference ("rank documented sites ahead of background") instead of confident clean-track classification!
4. **Test-Split Invariant:** Held-out `test` candidate caches contain **no** `cand_label`, `cand_nearest_site`, or `cand_site_dist_m` columns (`label_sids = None`).
