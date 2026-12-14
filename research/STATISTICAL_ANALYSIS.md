# Statistical analysis of the published inspection benchmark

Rail-VIVID’s retrospective fixed-budget replay shows that changing the score-to-referral rule can change site recovery. The locally adjusted RF + TCN recovered 42 of 81 opportunities in the primary replay. Its lead over the unadjusted RF + TCN survived dropping any one physical site. The 10 m moving average recovered 41 of 81, and their ordering changed across sites, folds, and grid origins. This is evidence for reporting the operational endpoint and sensitivity to the referral policy. [Protocol](INSPECTION_BENCHMARK_PROTOCOL.md) · [Archived replay](../model_training/rail_care/evidence/spatial_benchmark/protocol.json)

## Population and paired unit

The primary setting is one surveyed traversal per list, three referrals, 5 m localization tolerance, 5 m grid and zero grid origin. The common coverage set contains nine physical sites from one corridor. In each fold, three available test traversals crossed with three model fits produce nine opportunities per site. There are 27 lists, 81 referral slots and 81 common-site opportunities at this setting. The list budget and shared coverage make the two totals of 81 equal here. The assay matches referrals to inventoried features under a one-to-one rule. Windows, fits, traversals and grid offsets are repeated measurements. Fold-level comparisons also share the same three test traversals across different sectors. [Benchmark results](INSPECTION_BENCHMARK_RESULTS.md) · [Split audit](LEAKAGE_AUDIT.md) · [Scoring and aggregation](../model_training/rail_care/run_spatial_benchmark.py)

## Outcomes by site and fold

Within each row, the eight rules were evaluated on the same nine opportunities. Fold subtotal rows each have 27 opportunities.

| Fold | Site | RF | Local RF | RF + TCN | Local RF + TCN | Moving average | Contrast only | RAIL-CARE | TRACK-OT++ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0 | 2 | 0 | 1 | 6 | 1 | 0 | 1 |
| 1 | 2 | 5 | 5 | 5 | 6 | 0 | 6 | 5 | 3 |
| 1 | 3 | 3 | 4 | 5 | 7 | 9 | 7 | 1 | 2 |
| **1** | **Subtotal** | **8** | **11** | **10** | **14** | **15** | **14** | **6** | **6** |
| 2 | 4 | 3 | 5 | 3 | 5 | 3 | 3 | 1 | 1 |
| 2 | 5 | 4 | 5 | 4 | 6 | 5 | 5 | 3 | 0 |
| 2 | 6 | 8 | 9 | 6 | 6 | 3 | 5 | 9 | 0 |
| **2** | **Subtotal** | **15** | **19** | **13** | **17** | **11** | **13** | **13** | **1** |
| 3 | 7 | 3 | 5 | 4 | 2 | 1 | 2 | 4 | 0 |
| 3 | 8 | 0 | 0 | 2 | 1 | 5 | 0 | 1 | 2 |
| 3 | 9 | 2 | 0 | 7 | 8 | 9 | 7 | 4 | 1 |
| **3** | **Subtotal** | **5** | **5** | **13** | **11** | **15** | **9** | **9** | **3** |
| **All** | **Total** | **28** | **35** | **36** | **42** | **41** | **36** | **28** | **10** |

Local adjustment is the published blend of the original score and local-background contrast. Moving average smooths the validation-selected RF + TCN scores within the observed support. Contrast only uses the published pure local-contrast rule on those same scores. [Per-site replay](../model_training/rail_care/evidence/spatial_benchmark/by_site.csv) · [Protocol](INSPECTION_BENCHMARK_PROTOCOL.md)

## Paired effects and influence

Effects are local RF + TCN minus the named comparator. The absolute estimate is the difference divided by 81 opportunities. Relative change divides by the comparator’s observed match count. The standard deviation is across nine site-level match-count differences and describes between-site variation. For each deletion sensitivity, drop all archived outcomes for one site or fold and recompute the aggregate difference. Existing referral lists remain fixed in this calculation, so this estimates the influence of the observed site on the aggregate rather than a new policy or refit.

| Comparator | Δ matches | Δ percentage points | Relative change | Site wins/losses/ties | Site Δ SD | Fold Δ (1/2/3) | Drop one site Δ range (/72) | Drop one fold Δ range (/54) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| RF | +14 | +17.28 | +50.00% | 7/2/0 | 2.40 | +6 / +2 / +6 | +8 to +16 | +8 to +12 |
| RF + TCN | +6 | +7.41 | +16.67% | 6/2/1 | 1.41 | +4 / +4 / −2 | +4 to +8 | +2 to +8 |
| Moving average | +1 | +1.23 | +2.44% | 5/4/0 | 3.48 | −1 / +6 / −4 | −5 to +6 | −5 to +5 |
| RAIL-CARE | +14 | +17.28 | +50.00% | 6/2/1 | 2.96 | +8 / +4 / +2 | +8 to +17 | +6 to +12 |
| Full TRACK-OT++ | +32 | +39.51 | +320.00% | 7/1/1 | 2.79 | +8 / +16 / +8 | +25 to +33 | +16 to +24 |

The drop-one-site effect versus RF + TCN is +5.56 to +11.11 percentage points. Versus the moving average it is −6.94 to +8.33 points. Dropping site 2 reverses the one-match lead to a five-match deficit. Site 2 makes the largest contribution to the apparent advantage over the moving average. [Per-site replay](../model_training/rail_care/evidence/spatial_benchmark/by_site.csv)

## Grid origin and inspection workload

These are paired comparisons on the common 81 opportunities across all ten origins at a budget of three and a 5 m tolerance. The minimum paired lead is computed at the same origin for both methods. It can differ from the difference of each arm’s separate minimum.

| Comparator | Matches across origins | Local RF + TCN wins/losses/ties | Minimum paired lead |
| --- | ---: | ---: | ---: |
| RF | 22–29 | 10/0/0 | +5 |
| Local RF | 25–37 | 10/0/0 | +1 |
| RF + TCN | 31–37 | 9/1/0 | −3 |
| Local RF + TCN | 34–42 | — | — |
| Moving average | 33–41 | 5/5/0 | −5 |
| Contrast only | 23–40 | 10/0/0 | +2 |
| RAIL-CARE | 19–28 | 10/0/0 | +10 |
| Full TRACK-OT++ | 7–14 | 10/0/0 | +20 |

The local adjustment and moving average each ranked first at five origins. The median rank correlation with the zero-origin eight-arm ordering was 0.939 across the nine other origins, with a minimum of 0.771. This describes overall ordering despite frequent swaps at the top. Other budget/tolerance combinations in the committed replay use origin zero. [Spatial results](../model_training/rail_care/evidence/spatial_benchmark/summary.csv)

| Referral budget | 5 m leader | 10 m leader | 15 m leader |
| --- | --- | --- | --- |
| 1 | Moving average | Local RF + TCN | Local RF + TCN |
| 2 | Moving average | Local RF + TCN | Local RF + TCN |
| 3 | Local RF + TCN | Local RF + TCN and contrast only | Local RF + TCN and contrast only |
| 5 | Moving average | Local RF + TCN | Local RF + TCN |
| 10 | Moving average | Local RF + TCN | RF + TCN |

## AP and physical recovery rank

This comparison joins the 25 archived fusion and standalone arms by partner and arm code. Rankings use tied mean ranks. Recovery is mean physical matches per three-referral list. Window AP is the original guarded window-classification metric. Segment AP is the corresponding distance-grid metric from the separate fixed-referral replay. Different pass counts recombine already archived traversal predictions. [Window AP table](../model_training/followup/rf_complementarity_evidence/summary.csv) · [Matched archive](../model_training/followup/fixed_referral_complementarity_evidence/protocol.json) · [Fixed-referral table](../model_training/followup/fixed_referral_complementarity_evidence/summary.csv)

| Passes | Tolerance | Window AP vs. recovery Spearman ρ | Segment AP vs. recovery Spearman ρ | Recovery rank of window-AP leader |
| --- | ---: | ---: | ---: | ---: |
| 1 | 5 m | 0.694 | 0.908 | 10 |
| 1 | 10 m | 0.784 | 0.920 | 2 (three-way tie for first) |
| 2 | 5 m | 0.711 | 0.725 | 9 |
| 2 | 10 m | 0.918 | 0.795 | 1 |
| 3 | 5 m | 0.676 | 0.675 | 10 |
| 3 | 10 m | 0.706 | 0.876 | 1.5 (tie for first) |

The highest window AP belonged to the 50/50 RF and TRACK-OT no-drift blend (0.4474). Under one-pass 5 m evaluation that arm recovered 0.926 sites per list, and the validation-selected RF + TCN led at 1.333. Under three-pass 5 m evaluation the highest window-AP arm recovered 1.111, and the 50/50 RF and generic OT blend led at 1.444. A positive rank association can coexist with an operationally important ordering change. The 25 arms share model predictions and experimental units, so these coefficients describe the archive and carry no arm-independent significance claim. [Fixed-referral table](../model_training/followup/fixed_referral_complementarity_evidence/summary.csv)

## RAIL-CARE block permutation control

The archival analysis swaps alignment reliability weights only among eligible equal-size blocks within the same traversal, with 20 m block width. This keeps traversal identity and availability fixed, preserves each eligible group’s weight marginal and alters its local correspondence. It does not establish that the blocks are exchangeable. The Monte Carlo standard error is sample SD across the 20 draws divided by the square root of 20 and measures the precision of the simulated mean conditional on this archive. [Control protocol](RAIL_CARE_CONTROL_PROTOCOL.md) · [Block control code](../model_training/rail_care/reliability_controls.py) · [Draws](../model_training/rail_care/evidence/v01_controls/permutation_outcomes.csv)

| Camera condition | Original matches | Shuffled mean | Shuffled range | SD | Monte Carlo mean SE | Draws below/tied/above original |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 28 | 28.40 | 27–32 | 1.31 | 0.29 | 4/10/6 |
| Removed | 28 | 28.00 | 28–28 | 0.00 | 0.00 | 0/20/0 |
| Shift −10 m | 25 | 25.65 | 23–28 | 1.23 | 0.27 | 3/6/11 |
| Shift +10 m | 29 | 29.00 | 27–32 | 1.52 | 0.34 | 7/5/8 |

Removing vision yields a degenerate control because no eligible weights remain. The clean gate is close to the shuffled average and below the frozen development mean-weight control (29). The clean-condition 1,000-draw follow-up below reduces Monte Carlo variability using the same physical sites. The current evidence supports a descriptive conclusion about the implemented gate and this archive. [Control results](RAIL_CARE_CONTROL_RESULTS.md)

## Interpretation and independent validation

The physical support is nine sites on one corridor. Inspection of the historical test results preceded this analysis. There is no independent corridor-level variance estimate, probability sampling frame, untouched confirmatory outcome or justified exchangeability model for the headline comparison. Treat all tabulated effects, site deletions, ranks and permutation summaries as descriptive. The report gives no significance test or confidence interval that treats 81 opportunities as independent. [Leakage audit](LEAKAGE_AUDIT.md)

For an independent study, register an eligible route and targeted feature definition, fixed collection effort, an invariant evaluation distance, one primary K/tolerance/pass setting, and a baseline before any outcomes are revealed. Select a practical minimum detectable difference and keep every prediction blind to independent surveyed targets. Use paired site recovery and design inference around corridors, with predesignated sites clustered within each corridor. Repeated acquisition can estimate within-site reliability. A design simulation should vary attainable effect, discordance, sites per corridor, within-corridor correlation and off-diagonal matching near adjacent targets.

One planning illustration uses a two-sided 5% error rate, 80% power, a 10-point paired site recovery improvement, and 30% discordance under the paired-binary alternative. The normal approximation uses `(1.96 + 0.84)^2 × 0.30 / 0.10^2`, about 236 independent site pairs after rounding. At ten sites per corridor and assumed within-corridor correlation of 0.10, the simple design effect `1 + (10 − 1) × 0.10 = 1.9` gives approximately 450 site pairs, or 45 corridors of ten. These are illustrative assumptions. A separate pilot should inform discordance and intraclass correlation, followed by corridor-clustered power simulation and a feasible field-study target.

## Reproduce this audit

Run `python model_training/rail_care/audit_published_evidence.py` with Python 3.10 or newer. It verifies published SHA-256 hashes and reconciles 1,728 per-site rows with 192 aggregate rows before reporting the derived statistics, including individual deletions. It uses committed aggregates and public split metadata. The verification ran without a training or inference job. [Audit code](../model_training/rail_care/audit_published_evidence.py)

## Clean reliability sensitivity with 1,000 draws

The RTX 5070 replay checked all 20 historical clean draws against their saved match counts and moved-window totals. With 1,000 deterministic within-traversal block shuffles, the clean gate recovered 28/81 and the shuffled mean was 28.229 (range 25–33, Monte Carlo SE 0.043). There were 303 outcomes below the gate, 307 ties and 390 above it. The mean uses the same nine physical sites and improves simulation precision for this diagnostic. It supplies no independent sample or p-value. The prior camera removal and signed-shift experiments retain 20 draws each. [Protocol and output checksum](../model_training/rail_care/evidence/clean_block_permutations/protocol.json) · [All clean draws](../model_training/rail_care/evidence/clean_block_permutations/clean_draws.csv)
