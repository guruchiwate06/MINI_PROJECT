# Peak Ranking, Candidate Quality & Referral Selection Analysis (Phase F)

## 1. Executive Summary
- **`local_then_smooth` is mandatory in the discrete `5 m` pipeline (`+14/81` over `local_mean`, `+16/81` over raw `mean`)**, because without smoothing `local_mean` misses half the corridor plateaus (`55/81` local peaks vs `61/81`) and fragments clutter.
- However, **`±10 m` box smoothing creates flat-top / near-tie plateaus** that break the legacy `exact_additive` MILP selector (`outer_val K=3 exact = 17/27`, picking adjacent `>20 m` flanks around a wide plateau instead of the plateau center!). Restricting referral candidates strictly to **strict local peaks (`peak_only_nms` / `peak_only_exact`)** immediately restores `outer_val K=3 exact` from **`17/27 -> 27/27` (`100%`)** without touching any model weights.
- On multi-site `train_inner_oof` (`585` opps), varying suppression spacing and peak policies reveals a sharp separation between `min_spacing = 10 m` (`250/585` vs `262/585`, `-12` from double-visiting a single broad site!) and prominence-ranked peaks (`264/585` at `K=3`, but drops to `377/585` at `K=5` when secondary flatter sites lack prominent dips).

---

## 2. Stage-by-Stage Causal Attribution of `34` Missed Opportunities (`rf18 lts`)

Synthesizing [oracle_upper_bounds.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/oracle_upper_bounds.csv) and [site_error_taxonomy.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/site_error_taxonomy.csv):

| Pipeline Transition | Loss / Gain (`rf18`, `81` Opps) | Loss / Gain (`blend25`, `81` Opps) | Mechanism |
| --- | --- | --- | --- |
| **Stage 0 (`5 m` grid oracle) -> Stage 2 (`±5 m` local peak exists)** | `-20` (`81 -> 61`) | `-17` (`81 -> 64`) | Broad smoothing merges weaker peaks (`Sites 4, 6, 9`) into flanking plateaus or `5 m` bin boundary aliasing puts max just `> 5 m`. |
| **Stage 2 -> Stage 3b (`Oracle Top-5 Peaks`, `[NONDEPLOYABLE]`)** | `0` (`61 -> 61`) | `+1` (`64 -> 65`) | Almost every site that forms a local peak within `5 m` is ALREADY ranked among the corridor's **Top-5 discrete local peaks**! (`Top-10` holds `65/81` `rf18`, `68/81` `blend25`). |
| **Stage 3b (`Top-5 Peaks`) -> Stage 5 (`Actual K=3`)** | **`-14` (`61 -> 47`)** | **`-21` (`65 -> 44`)** | **Pure ranking / budget bottleneck:** `3–4` corridor-wide background peaks (false track clutter / unlabeled joints) rank ahead of the true site at Ranks `1–3`, pushing valid physical peaks into Ranks `4–5` (`14` `rf18`, `21` `blend25`). |
| **Stage 4 (`No 20 m NMS`) -> Stage 5 (`> 20 m NMS`)** | **`+25` (`22 -> 47`)** | **`+26` (`18 -> 44`)** | Mandatory deduplication prevents a single wide turnout/joint from exhausting all `K=3` inspection visits. |

---

## 3. Referral Policy Benchmarks Strictly on Development (Phase F)

Source evidence: [referral_policy_dev.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/referral_policy_dev.csv).

| Policy (`rf18`, `local_then_smooth`, `5 m @ 0`) | `outer_val K=1` (`27`) | `outer_val K=3` Greedy (`27`) | `outer_val K=3` Exact (`27`) | `train_inner_oof K=3` (`585`) | `train_inner_oof K=5` (`585`) | OOF `K=3` MAE (m) | Mechanistic Interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `standard_greedy_min20` | `18/27` (`66.7%`) | `27/27` (`100%`) | — | `262/585` (`44.8%`) | `411/585` (`70.3%`) | `1.731` | Historical baseline; saturates greedy `outer_val K=3` (`27/27`) by accident of top-3 budget on 1-site val corridors! |
| `standard_exact_min20` | `18/27` (`66.7%`) | — | **`17/27` (`63.0%`)** | `260/585` (`44.4%`) | `408/585` (`69.7%`) | `1.726` | **Pathological:** linear programming splits one high `5 m` plateau (`Site 4`: drops from `9/9` greedy to `2/9` exact!) into two high-scoring `> 20 m`-separated shoulder bins (`sum = x_{-15} + x_{+15} > x_0`)! |
| `peak_only_nms_min20` | `18/27` | `27/27` | — | `260/585` (`44.4%`) | `411/585` (`70.3%`) | `1.726` | Restricting candidates to local maxima preserves greedy `K=1`, `K=3`, and OOF `K=5`. |
| **`peak_only_exact_min20`** | `18/27` | — | **`27/27` (`100%`)** | `260/585` (`44.4%`) | `411/585` (`70.3%`) | `1.726` | **Eliminates `exact_additive` shoulder splitting** (`17 -> 27/27`, `+10` on `outer_val K=3 exact` and matches `411/585` at `K=5`). |
| `standard_greedy_min10` | `18/27` | `27/27` | — | `250/585` (`42.7%`) | `358/585` (`61.2%`) | `1.705` | Shrinking NMS radius to `10 m` is harmful (`-12` at `K=3`, `-53` at `K=5`): wide smooth plateaus repeat-visit the same physical disturbance! |
| `standard_greedy_min30` | `18/27` | `27/27` | — | `261/585` (`44.6%`) | **`413/585` (`70.6%`)** | `1.727` | Slight `K=5` gain (`+2`) by forcing broader spatial exploration across the corridor. |
| `prominence_peak_min20` | `18/27` | `27/27` | — | **`264/585` (`45.1%`)** | `377/585` (`64.4%`) | `1.794` | Ranking by local peak prominence improves `OOF K=3` (`+2`), **but loses at `K=5` (`-34`)** because broad multi-sleeper zones (`Site 4/5`) have low sharp prominence over neighboring bins. |

### Why Exact MILP Fails on Smoothed Continuous Scores Unless Peak-Filtered
In [model_training/rail_care/run_spatial_benchmark.py](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/model_training/rail_care/run_spatial_benchmark.py), `exact_additive` solves `max sum_{i in S} score[i]` s.t. `|x_i - x_j| > 20 m`. Because `±10 m` smoothing creates positive score shoulders spanning `25–30 m` around a dominant peak (`Site 4`), two shoulder bins separated by `25 m` (`s = 0.55 + 0.52 = 1.07`) beat picking the center peak alone (`0.85` plus a weak distant peak `0.15 = 1.00`)! Requiring candidate eligibility `is_local_peak` eliminates shoulder-splitting by construction (`outer_val K=3 exact: 17/27 -> 27/27`).
