# External Ground-Truth Reconstruction & Verification (Phase F)

## 1. Objective & Anti-Circularity Standard

Independent external validation requires ground-truth defect coordinates verified by visual/physical survey, geometry car measurement, or independent engineering logs — **never** derived back from the vibration peaks being evaluated. We audited reconstruction feasibility across all shortlisted Tier B/C corpora.

## 2. Reconstructed Ground-Truth Provenance by Corpus

| Corpus | Original Reference Record | What Can Be Verified Without Vibration-Derived Labels | Corridor Continuity Reconstruction | Residual Uncertainty |
|---|---|---|---|---|
| **OnboardEU (`16980643`)** | Visual inspection defect catalogue (`dataset_overview.csv`, DLR Closing Report) | **`25` independent physical locations** across 6 defect taxonomies (`14` corrugation, `4` joints, `3` broken rails, `2` squats, `1` worn frog, `1` slab-ballast transition), `>3,500` total passes across `1–2` light-rail vehicles per location | **4 overlapping corridor prefixes (`Y1066`, `Y841`, `Y596`, `Y27`)** proven via monotonic UNIX journey timestamp offsets (`e.g. Y1066`: `147->162->176` separated by `1.68 s` and `1.43 s` on the exact same train passes!). **`Y1066` reconstructs into a stitched multi-joint corridor span (`~130 m` covering 3 distinct joints spaced `~15 m` apart).** | `README.md` cautions *"inaccuracies in the positions can occur and that the observed defects might not be complete"*; hence negative flanks outside annotated spans are treated as **mixed-support background** rather than certified zero-defect track. |
| **CITEF (`16569018`)** | Photographed severe corrugation (`~28.5 mm` wavelength) | **2 localized intervals** (`A`: `4450–4465 m`, `B`: `5235–5255 m`) synchronized to chainage `Vi_pks` across 4 passes (`40/50/60/75 km/h`) | Continuous single corridor (`km 3.798–6.303`), zero negative inspection logs on flanks | Symptom-selected only; flank background uncertified. |
| **DR-Train (`5816232`)** | Operator weekly maintenance notices (`track_logs.csv`, `298` -> `180` notices) | **0 confirmed physical work events**; `3` GTFS picks verify coarse station locations (`~100 m`) | Region 4 (Beechview) directional CSV missing; Regions `1–3,5–8` lack work-completion/rail-side join | **Cannot reconstruct `<5 m` defect GT.** |

## 3. Reconstruction Strategy for Phase J–K Evaluation (`Tier B`)

Because OnboardEU excerpts contain real visual inspection defects centered near `d = 0 m` within `[-50, +50] m` tracks (`100 m` long), **naive accuracy vs `0 m` would suffer severe center-bias if detectors prefer segment midpoints.** Our reconstruction enforces two complementary **non-circular, center-bias-controlled external validation protocols**:

1. **Multi-Site Within-Excerpt Localization Contrast & Peak Enrichment (`N = 10` balanced Tier-B sites spanning all 6 defect classes):**
   - For every journey with valid continuous movement (`speed >= 1.5 m/s` on `>= 60 m` of track covering both annotated defect zone and flanking baseline), compute:
     - **Within-zone vs flanking enrichment (`AUC_within_excerpt` and `median_score(|d|<=tol) / median_score(|d|>=25m)`):** Completely immune to excerpt-boundary artifacts, testing whether frozen detectors rank true annotated defect windows above flanking track on external trams (`Graz/Hannover/Basel`).
     - **Top-1 Localization Hit (`|d_top1| <= 5.0 m` after NMS/smoothing) vs Strict Uniform-Chance & Edge-Matched Null (`p_uniform` over valid supported length):** Explicitly compares observed hit rate against randomized/uniform positional baseline on the EXACT same valid track support `[-50+guard, +50-guard]`!
2. **Stitched Continuous Multi-Joint Corridor Localization (`Y1066`: `147 / 162 / 176` shared journeys):**
   - Reconstructs a continuous stitched coordinate frame linking `Y1066_1475050`, `Y1066_1625050`, and `Y1066_1765050` via exact shared UNIX timestamps (`+0.00 s`, `+1.68 s`, `+3.11 s` — verified across 131 passes!), aligning the 3 independent rail joints onto one continuous corridor test without duplicate triviality.
