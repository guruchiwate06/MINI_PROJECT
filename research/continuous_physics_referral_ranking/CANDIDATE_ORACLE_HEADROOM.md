# Candidate Pool Oracle Headroom Analysis (Phase B)

> [!WARNING]
> **STRICT NONDEPLOYABLE DIAGNOSTIC DISCLOSURE:** Every oracle metric below uses true held-out site locations (`sites.csv`) solely to measure upper bounds inside a fixed candidate pool. Oracle numbers MUST NOT be cited as deployable model performance or used for hyperparameter/model selection.

Source evidence: [phase_b_oracle_headroom.csv](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_cprr/research/continuous_physics_referral_ranking/evidence/phase_b_oracle_headroom.csv).

---

## 1. Continuous Candidate Pool Oracle Upper Bounds (`81` Test Opportunities)

| Oracle Candidate Pool (`[NONDEPLOYABLE]`) | Oracle Max Recoverable (`81`) | Headroom Above `CPRR_REFERENCE_50` (`50/81`) | Interpretation |
| --- | --- | --- | --- |
| `ref50_cont_box10_nms_r3` (Deployable greedy `K=3` baseline) | `50/81` (`61.7%`) | `0` | Actual deployable operating point. |
| **`ref50_cont_box10_nms_r5`** (Oracle rerank within **Top-5 NMS Peaks**) | **`63/81` (`77.8%`)** | **`+13`** | **`13/31` misses sit directly at NMS Ranks `4–5`** (`Sites 4, 5, 7, 9`). |
| `ref50_cont_box10_nms_r10` (Oracle rerank within **Top-10 NMS Peaks**) | **`64/81` (`79.0%`)** | **`+14`** | Ranks `6–10` add only `+1` (`Site 8`). |
| `ref50_cont_box10_nms_all` (All greedy `box10` NMS peaks) | **`64/81` (`79.0%`)** | **`+14`** | Beyond Rank 10, zero additional greedy NMS peaks lie within `5 m` (flanking peaks blocked by `>20 m` NMS)! |
| `ref50_cont_box10_all_peaks` (All raw un-suppressed `box10` local maxima) | **`74/81` (`91.4%`)** | **`+24`** | Lifting `> 20 m` neighbor pre-suppression adds `+10` peaks masked by flanking ridges (`Sites 1, 2, 7, 8`). |
| **`multiscale_box0_5_10_all_peaks`** (`box0 ∪ box5 ∪ box10` raw peaks) | **`81/81` (`100.0%`)** | **`+31`** | **Every single test opportunity (`81/81`) has a continuous local peak within `<= 5.0 m` across `{r=0, 5, 10} m`!** Zero signal-absence ceiling. |
| `rf18_orig_cont_box10_all_peaks` (`hard binary rf18` raw peaks) | `74/81` (`91.4%`) | `+24` | Identical un-suppressed peak ceiling (`74/81`). |

---

## 2. Diagnostic Takeaway for CPRR Architecture

- **Pure ranking ceiling on fixed `box10` greedy NMS pool:** **`64/81` (`+14`)**, concentrated overwhelmingly in **`Ranks 4–5` (`+13`)**. To reach higher ceilings without relaxing the `> 20 m` operational spacing rule, CPRR must either (i) select among ALL continuous local peaks *before* NMS (`box10_all_peaks` -> `74/81` oracle ceiling), and/or (ii) preserve narrow spikes from **`box5` / `r=0`** (`multiscale` -> `81/81` oracle ceiling)!
- Because our deployable selectors (`greedy` and `exact` on the full continuous candidate pool) rank candidates **before** applying `> 20 m` NMS, changing candidate rank order can legitimately overturn `> 20 m` spacing blocks whenever the true site peak overtakes its flanking rival!
