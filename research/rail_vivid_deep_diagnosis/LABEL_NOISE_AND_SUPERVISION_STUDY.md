# Label Noise, Proximity Proxies & Weak-Supervision Audit (Phase G)

## 1. Executive Summary
- **Location-proxy labels suffer from substantial impulse-to-midpoint offset and heavy unlabeled background impact clutter:**
  - Inside the `<= 6 m` positive corridor (`0_2m_core`: `288` windows, `2_6m_pos_edge`: `588` windows), median raw RMS (`0.269–0.270 g`) stands modestly above background (`0.247–0.257 g`), yet **raw peak kurtosis actually rises AWAY from documented sites (`11.81%` with `kurt > 10` at `0–2 m` vs. `30.22%` at `18–50 m` and `27.57%` beyond `50 m`)** ([label_noise_distance_bands.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/label_noise_distance_bands.csv)).
  - **Every fourth negative window far from documented sites contains sharp impulsive signatures (`p90 kurt = 13.52` vs `10.10` inside `0–2 m`),** and across `173` unlabeled `5 m` corridor bins (`> 18 m` from all 9 sites), **`4` repeatable track hotspots** exceed the `k95 = 16.994` kurtosis threshold in `>= 25%` of runs and **`1` persistent undocumented hotspot** spikes in `60%` of runs (`>= 50%` threshold) ([unlabeled_hotspot_audit.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/unlabeled_hotspot_audit.csv)).
- **Controlled weak-label alternatives improve multi-site `train_inner_oof` without breaking the primary outer ceiling:** Adding `6–10 m` ambiguity-border windows with Gaussian soft positive weight (`0.5`) raises `train_inner_oof` `K=3` from `262 -> 271/585` (`MAE 1.731 -> 1.573 m`) and `oof AUC` (`0.895 -> 0.902`), while leaving `outer_val K=1` flat (`18/27`) ([weak_label_strategies_dev.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/weak_label_strategies_dev.csv)).

---

## 2. Distance-Band Audit of Midpoint Proxy Labels vs. Raw Signal Physics

Source evidence: [label_noise_distance_bands.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/label_noise_distance_bands.csv) (`train + val` deduplicated across Folds `1–3`).

| Distance Band from Nearest Documented Site | Windows (`n`) | Supervised Label (`frac = 1`) | Supervised Eligible | Median Raw RMS | P90 Raw RMS | Median Raw Kurtosis | P90 Raw Kurtosis | Fraction Kurtosis `> 10` | Mean `energy_conc` | Mean `|peak_offset|` inside Window (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`0–2 m` (`core_pos`)** | `288` | `1.0` | `1.0` | `0.2694` | `0.3507` | `8.863` | `10.102` | `11.81%` | `4.95` | `0.878` |
| **`2–6 m` (`pos_edge`)** | `588` | `1.0` | `1.0` | **`0.2702`** | **`0.3525`** | `8.807` | `9.970` | `9.18%` | `4.96` | `0.879` |
| **`6–12 m` (`ambig_near`, excluded!)** | `882` | `0.0` | `0.0` (Buffer) | `0.2640` | `0.3547` | `8.905` | `10.450` | **`16.55%`** | `5.31` | `0.876` |
| **`12–18 m` (`ambig_far`, excluded!)** | `884` | `0.0` | `0.0` (Buffer) | `0.2514` | `0.3365` | `9.097` | `12.266` | **`23.19%`** | `5.64` | `0.884` |
| **`18–50 m` (`local_bg`, labeled `0`)** | `4,450` | `0.0` | `1.0` | `0.2469` | `0.3353` | `9.279` | **`13.537`** | **`30.22%`** | `5.68` | `0.886` |
| **`> 50 m` (`far_bg`, labeled `0`)** | `6,022` | `0.0` | `1.0` | `0.2574` | `0.3435` | `9.209` | **`13.524`** | **`27.57%`** | `5.65` | `0.867` |

### Three Key Supervision Findings
1. **Why documented joints & turnouts do NOT correspond uniquely to high kurtosis:** Peak `median_raw_rms` sits identically high in `0–2 m` (`0.2694`), `2–6 m` (`0.2702`), AND `6–12 m` (`0.2640` — all buffered out of training!), whereas high-kurtosis transient spikes are actually *more frequent* in the `18–50 m` (`30.2%`) and `> 50 m` (`27.6%`) segments labeled `0`! Documented Rail-VIVID targets (`7` joints + `2` switches) therefore represent **broadband energy / high-frequency spectral-shape anomalies** across multi-meter track structures rather than isolated single-sample impulsive ticks.
2. **Spillover into the `6–12 m` exclusion buffer:** Recall from Phase B3 that Sites `2` (`+3.43 m`), `6` (`+3.17 m`), and `9` (`-4.54 m`; `-7.07 m` in `AtoB`) peak near or beyond the `6.0 m` positive threshold. Hence **genuine site vibration windows fall directly inside `6–12 m`** (`rms = 0.2640` nearly matching `0–2 m` `0.2694`) and are thrown away by the hard `6 m / 18 m` buffer!
3. **Unlabeled corridor hotspots (`> 18 m`):** Out of `173` negative `5 m` bins in Fold 1 dev ([unlabeled_hotspot_audit.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/unlabeled_hotspot_audit.csv)), **`4` distinct bins exhibit repeatable extreme kurtosis spikes (`> 16.99`) across `>= 25%` of runs**, with `1` persistent hotspot firing in **`60%`** of traversals — proving negative labels cannot be assumed physically defect-free! This explains directly why `15/34` (`44.1%`) of `rf18` misses lose top-3 `K=3` slots to undocumented track clutter!

---

## 3. Why Earlier Localization-Aware Neural Objectives Failed

Evaluating the documented supervision geometry alongside Phases E4 and G resolves why prior V2 objectives (`site_bce`, `background_rank`, `local_rank`) failed (`36/81` greedy, `0.466` dev AUC, [track_ot_v2](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/track_ot_v2/V2_FINAL_RESEARCH_REPORT.md)):
1. **Window-center supervision noise (`±5–7 m` physical scatter):** Differentiable rank/ranking losses trying to sharpen single-window temporal spikes inside `0–6 m` push the neural network onto noise-corrupted single instances when peak energy sits at `3–7 m` or splits across directions (`AtoB` vs `BtoA`).
2. **Few distinct site archetypes (`4–5` train sites/fold):** Ranking loss cannot overcome only having `4` or `5` physical track objects per training split; deep encoders memorize those specific objects' multi-second waveforms (`outer_val = 0.928`, `train_inner_oof = 0.505–0.648`), and cannot tell documented joints apart from undocumented corridor hotspots (`kurt > 17`).

---

## 4. Controlled Weak-Label Training Alternatives Strictly on Development

Source evidence: [weak_label_strategies_dev.csv](file:///C:/Users/Thrill3r/Downloads/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/evidence/weak_label_strategies_dev.csv) (`rf_18`, `5 m @ 0.0 local_then_smooth`, DEV only).

| Strategy | `val AP` / `AUC` | `val K=1` (`27`) | `val K=3` Exact (`27`) | `oof AP` / `AUC` | `oof K=3` Greedy (`585`) | `oof K=3` Exact (`585`) | `oof MAE` (m) | Diagnosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hard_binary_baseline` | `0.469 / 0.905` | **`18`** | `17` | `0.548 / 0.895` | `262` (`44.8%`) | `260` | `1.731` | Standard `<=6 m` pos, `>18 m` neg. |
| **`include_ambig_soft_weight_gaussian4m`** | `0.469 / 0.910` | `18` | `15` | **`0.556 / 0.902`** | **`271` (`46.3%`)** | **`268`** | **`1.573`** | Recovers off-center site shoulders (`6–10 m`) with `w=0.5` positives (`+9` on `OOF K=3`, `-0.16 m` MAE), drops `val K=3` exact slightly (`17->15`). |
| `drop_low_kurt_positives_q25` | `0.434 / 0.911` | `17` | `17` | `0.551 / 0.893` | `269` (`46.0%`) | `266` | `1.637` | Downweighting quietest `25%` pos windows raises OOF (`+7`), slightly drops `val K=1` (`18->17`). |
| `downweight_unlabeled_kurt_top5_neg` | `0.465 / 0.905` | `16` | **`18`** | `0.538 / 0.891` | `268` (`45.8%`) | `267` | `1.717` | PU-like downweighting of unlabeled top-5% kurtosis negatives boosts `OOF K=3` (`+6`), drops `val K=1` (`18->16`). |
| `site_balanced_pos_weights` | `0.460 / 0.904` | `17` | **`18`** | `0.545 / 0.894` | `266` (`45.5%`) | `264` | `1.721` | Balanced across train sites (`+4` OOF), `-1 val K=1`. |
| `upweight_local_bg_hard_neg_2x` | `0.453 / 0.905` | `17` | **`18`** | `0.548 / 0.895` | `264` (`45.1%`) | `262` | `1.684` | Minimal effect (`+2` OOF, `-1 val K=1`). |

**Identifiability Boundary (Phase G conclusion):** Without independent synchronized survey labels confirming which unlabeled `k95 > 17` spikes are real undocumented track defects vs. bogie/suspension noise, positive-unlabeled reweighting or soft boundaries can gain `+6..+9 / 585` (`~1.0–1.5%`) on inner OOF, but **cannot resolve the core `K=3` ambiguity (`Site 8`, `Site 1`, `Site 7`)**.
