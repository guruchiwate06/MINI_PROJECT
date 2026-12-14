# Paired Site-Level Statistical Audit (`N = 9` Physical Sites, Phase I)

**Script:** `research/independent_railway_validation/scripts/run_historical_audit.py`  
**Evidence:** `research/independent_railway_validation/evidence/historical_audit_summary.json`

## 1. Methodology: Respecting Physical Clustering (`N = 9`)

In the Rail-VIVID combined benchmark, the `81` evaluation rows cluster strictly into **`N = 9` documented physical defect sites** (`3` test traversals × `3` seeds = `9` repeated evaluations per site). Treating `81` rows as independent Bernoulli trials vastly overstates effective sample size. We evaluate every key model comparison using the site-level paired hit vector $\Delta_s \in [-9, +9]$ (`mean_delta_hits_per_9opps` $= \frac{1}{9}\sum_{s=1}^9 \Delta_s$), with:
1. Exact two-sided **sign-flip permutation test** over all $2^9 = 512$ possible site-sign flips,
2. Site-cluster bootstrap **95% confidence interval** (`50,000` resamples with replacement over `N = 9` sites), and
3. Per-site **Win / Tie / Loss** counts.

## 2. Exact Paired Site-Level Statistical Results

| Comparison (A vs B) | $\Delta$ Total `/81` | Mean $\Delta$ Hits `/9 opps` | Mean $\Delta$ Rate (`pp`) | Site SD (`hits/9`) | 95% Site-Cluster Bootstrap CI (`pp`) | Exact Sign-Flip $p$ | Site W/T/L |
|---|---:|---:|---:|---:|---|---:|---|
| `PCMC-2_perm5_base` vs `PCMC-0b_ref50_c25` | +3 | +0.3333 | +3.70 | 1.3229 | `[-4.94, +12.35]` | 0.62500 | `3 / 3 / 3` |
| `PCMC-3_ens9_reg_b1` vs `PCMC-0b_ref50_c25` | +4 | +0.4444 | +4.94 | 1.2360 | `[-3.70, +13.58]` | 0.43750 | `4 / 4 / 1` |
| `PCMC-2_perm5_base` vs `rf18_local_then_smooth` | +6 | +0.6667 | +7.41 | 2.0616 | `[-6.17, +22.22]` | 0.50000 | `5 / 1 / 3` |
| `PCMC-3_ens9_reg_b1` vs `rf18_local_then_smooth` | +7 | +0.7778 | +8.64 | 2.4889 | `[-7.41, +25.93]` | 0.46875 | `4 / 2 / 3` |
| `PCMC-2_perm5_base` vs `archive_local_then_smooth` | +9 | +1.0000 | +11.11 | 2.9155 | `[-7.41, +32.10]` | 0.42188 | `4 / 2 / 3` |
| `PCMC-3_ens9_reg_b1` vs `archive_local_then_smooth` | +10 | +1.1111 | +12.35 | 2.9345 | `[-7.41, +33.33]` | 0.37500 | `5 / 2 / 2` |
| `rf18_local_then_smooth` vs `archive_local_then_smooth` | +3 | +0.3333 | +3.70 | 2.7386 | `[-13.58, +23.46]` | 0.81250 | `3 / 1 / 5` |
| `CPRR-0_ref50` vs `rf18_local_then_smooth` | +3 | +0.3333 | +3.70 | 2.5495 | `[-14.81, +19.75]` | 0.78906 | `5 / 1 / 3` |
| `blend25_18_narrow_weighted_e8` vs `archive_local_then_smooth` | 0 | 0.0000 | 0.00 | 2.7839 | `[-18.52, +19.75]` | 1.00000 | `3 / 1 / 5` |

## 3. Forensic Interpretation for Manuscript Positioning

1. **Statistical Non-Significance at $N = 9$ Sites:** Even the largest head-to-head physical gain (`+10/81` hits = `+12.35 pp` for `PCMC-3_ens9_reg_b1` over `archive_local_then_smooth`, and `+9/81` = `+11.11 pp` for development-frozen `PCMC-2_perm5_base`) has exact permutation $p = 0.375$ and $p = 0.422$, with site-cluster bootstrap 95% CIs comfortably crossing zero (`[-7.41, +32.10] pp`).
2. **Structural Variance Across Sites:** Between-site SD in hit rate is `22%–38%`, and **single-site trade-offs remain sizable**: `archive_local_then_smooth` achieves `14/18` (`77.8%`) on turnouts (`S4, S5`) while failing on `S2` (`0/9`) and `S7` (`1/9`); `PCMC-2_perm5_base` recovers `S6` (`9/9`) and raises overall recovery to `53/81` (`65.43%`) with lower seed variance (`SD = 1.155/27`), yet trades `S4`/`S5` (`12/18`) and remains `4/2/3` across sites vs `archive_local_then_smooth`.
3. **Why Independent External Data Is Non-Negotiable:** No purely algorithmic tweak within the single 9-site Rail-VIVID corridor can establish $p < 0.05$ cross-site statistical significance under $N = 9$ clusters (even a monotonic `9/0/0` sign flip on 9 sites can reach at best $2^{-8} = 0.0039$, whereas real railway defect heterogeneities across joints/turnouts typically flip signs on 2–3 sites, capping two-sided $p$ near `0.3–0.6`). Strengthening the IEEE paper therefore depends directly on independent multi-site physical evidence from external corridors.
