# CPRR Experimental Protocol & Pre-Registered Selection Gate (Phase I)

## 1. Strict Partition Separation

1. **Base Training (`outer_train`):** Fits `rf18_softambig`, `fit_speed_nuisance_model`, and inner cross-fitted `rf18` / `tcn_narrow_e8`.
2. **Candidate Ranker Nested Development (`inner_oof`, `585` opps):** Double-disjoint (`runs` + `sites`) out-of-fold validation evaluating `K=3` & `K=5` recovery, `Recall@3/5/10`, `MRR`, localization `MAE`, speed (`20` vs `>20` km/h), and direction (`AtoB` vs `BtoA`) stability.
3. **Outer Validation (`outer_val`, `27` opps across 3 single-site folds):** Evaluates **`K=1` greedy** (`21/27` baseline — NOT saturated!), `K=3` greedy (`27/27`), and `K=3` exact (`27/27`).
4. **Historical Exposed Replay (`Phase K`, `81` opps):** Frozen **once** from legitimate development evidence; zero tuning allowed after test replay runs.
5. **Independent External Confirmation (`Phase M`):** Explicitly isolated for future multi-corridor data (`blocked` on current public inventory).

---

## 2. Pre-Registered Development Selection Rule (Locked Before Opening Phase J Replay)

A CPRR mechanism (`extractor + ranking model + adaptive smoothing + fusion/nuisance config`) is promoted to the **single locked retrospective replay (`Phase K`)** alongside historical baselines **if and only if** it meets ALL dev gates on non-test splits:
1. **`train_inner_oof K=3` greedy** beats `CPRR_REFERENCE_50` (`> 274/585`), **OR** raises candidate `Recall@3` (`> ref50`) cleanly without regression in `oof K=3`.
2. **Non-regression on `outer_val K=1`:** retains `>= 21/27` (`rf18_softambig` ref) and `outer_val K=3 exact >= 26/27`.
3. **Balanced physical site breadth & stability:** maintains multi-site balance across `oof_per_site` (not driven by one single training site) and across slow/fast speed strata.
4. **Stopping Criterion:** If no learned CPRR configuration consistently satisfies Gates 1–3, conclude transparently that learned candidate ranking does not reliably beat `CPRR_REFERENCE_50` and document exact negative findings rather than p-hacking `K=3` hyperparameters against exposed test targets.
