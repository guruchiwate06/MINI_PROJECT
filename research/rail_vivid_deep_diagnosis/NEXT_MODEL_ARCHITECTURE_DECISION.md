# Next Model Architecture Decision & Final Verdict (Phase J)

## 1. Systematic Decision Tree Application

Applying the Phase J diagnostic decision tree strictly to Phases A–I & Experiment Ladder A–G:

1. **Grid discretization dominant?** -> **YES (`33..47/81` origin swing; `cont_box10` eliminates swing cleanly).**
   - *Intervention verified:* Unquantized `±10 m` continuous evaluation over native window `_local_scores` (`0.5 m` inside common observed support intervals) replaces discrete `5 m` pre-binning. Zero added learned parameters; completely invariant across translational grid origins (`47/81` constant vs `33..47/81`).
2. **Candidate ranking / plateau policy dominant?** -> **YES (`+14` `rf18` hits in Peak Ranks 4–5; `exact_additive` broken `17->27/27`).**
   - *Intervention verified:* Strict local-maximum candidate filtering (`peak_filter_table`) before constrained `> 20 m` exact/greedy selection eliminates plateau shoulder-splitting without losing sparse peaks.
3. **Fusion interference dominant?** -> **YES (`-3` hits in `blend25_narrow` from pre-logit compression + TCN multi-site `OOF AUC = 0.505–0.648`).**
   - *Intervention verified:* When fused with TCN, `logit_blend25 + cont_box10` (`49/81`, `60/81` in `2` passes) repairs the `-5`-hit interference loss, while proving TCN contributes `<= 1.1%` incremental pseudo-`R^2` beyond physics features (`Phase E4`). Retaining a TCN is unnecessary for `1`-pass robustness.
4. **Feature stability & weak supervision contributing?** -> **YES (`Ch2` drift `rho=-0.814`, `6–12 m` spillover + `30%` background `kurt>10`).**
   - *Intervention verified:* Dropping `IQR` (`p_hgb12 + cont_box10`) dominates multi-site dev (`24/27 val K=1, 276/585 OOF K=3 -> 48/81` retro at `7.9x` fewer nodes), while `6–10 m` soft ambiguity weighting on `rf18` (`dev_winner_p_rf18_softambig_cont_box10`) achieves **`50/81`** (`48/81` exact, `56/81` `2`-pass), **`0` origin swing (`50..50/81`)**, and **`LOSO [0, +7]`** across all `9` omitted sites!
5. **Larger neural representation justified?** -> **NO (Stopped by Stopping Rules 1, 2, 5, 6).**
   - `4–5` distinct physical sites per training split cannot identify a generalizable temporal convolution/transformer signature without overfitting corridor quirks (`inner_oof AUC = 0.505–0.648` for TCN, `229/585` for `shallow_mlp_18`).

---

## 2. Final Verdict Selection

> [!IMPORTANT]
> **GOVERNING SCIENTIFIC VERDICT: D — Independent evidence required.**
>
> **Accompanied by Verified Spatial/Supervision Operational Upgrade (`B` & `A` subset):** Before collecting external data, replace legacy `5 m` discrete pre-binning + unfiltered exact MILP with **unquantized `±10 m` continuous scoring + strict local-peak filtering** (and, as the lightweight single-model physical detector, `rf18_softambig` or `hgb12_cont_box10`), which removes the `14/81` grid-origin artifact (`50/81` constant, `LOSO [0, +7]`).

### Why Verdict **D** Governs Further Research
1. **The corridor inventory ceiling is reached:** Every missed `rf18` opportunity (`34/81`) is already traced either to unmodeled background track roughness (`15/34` competing unlabeled peaks where `30.2%` of negatives have `kurt > 10`), multi-meter physical excitation offsets (`±4.8–6.7 m` scatter, `-4.54 m` static shift at `Site 9`), or discrete grid binning (`14/81` swing).
2. **All `14` screened public datasets are blocked** for end-to-end fixed-workload validation ([INDEPENDENT_VALIDATION_FEASIBILITY.md](file:///E:/Mini-Project/code/worktrees/MINI_PROJECT_deep_diagnosis/research/rail_vivid_deep_diagnosis/INDEPENDENT_VALIDATION_FEASIBILITY.md)).
3. **Further optimization on the same `9` repeated physical sites (`n_eff <= 9`) violates IEEE anti-overfitting discipline:** Tuning loss functions, neural backbones, or feature interactions beyond `cont_box10 + peak_only + soft_6_10m` would memorize corridor background clutter rather than defect physics.

### Concrete Next Engineering Step
Acquire or partner on an independently surveyed multi-corridor vibration dataset (`>= 30` disjoint physical turnout/joint structures with hardware-synchronized `<= 0.5 m` spatial reference and verified negative track coverage) to test whether **unquantized `cont_box10` + `rf18_softambig` / `hgb12`** generalizes out-of-corridor.
