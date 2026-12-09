# Mathematical framework for workload-constrained railway inspection

## Route support and eligible decisions

Let \(r\) identify a traversal and \(H_r\) be the union of closed chainage intervals supported by retained windows. Distances, segment widths and tolerances are in metres. A segment is eligible on a traversal when it is fully contained in an observed support component and has at least one retained prediction. Adjacent eligible segments form a connected route component. Unsupported gaps stay open.

For the retrospective Rail-VIVID replay, the common candidate set \(C\) contains the centres of segments eligible on all three guarded test traversals in a fold. Let \(S\) be the subset of traversals actually used to score a list. The common route mask depends on the entire recorded pool. The score of a candidate for that list uses only predictions from \(S\). A prospective acquisition study needs an independently fixed route eligibility policy and must rebuild eligibility from information available at each decision.

Let \(q_{ri}\) denote the average frozen window score within segment \(i\) on traversal \(r\). Repeated-pass raw scoring uses the mean of \(q_{ri}\) for \(r\in S\). Local contrast adjusts scores within the same connected support component. RF and TCN fusion uses weights selected on development data. The frozen holdouts and model fits have been inspected during research. This study estimates retrospective performance on those cohorts.

## Referral and matching objectives

At budget \(K\) and exclusion distance \(d\), a feasible list \(A\) is a subset of \(C\) with \(|A|\le K\) such that \(|a-a'|>d\) for different referrals. The published greedy policy takes candidates in descending score order, breaks ties toward smaller chainage, then suppresses candidates at distance \(d\) or less from any selection. A greedy list may contain fewer than \(K\) referrals even when a full list exists. Record actual size.

Let \(G\) be documented physical target coordinates in the evaluated fold. Let \(G_H\) be those in the union of eligible segments. For tolerance \(\delta\), form edges \((a,g)\) with \(a\in A\), \(g\in G_H\) and \(|a-g|\le\delta\). A matching uses each target and referral at most once. Its first objective is maximum cardinality \(m\). Its second objective, restricted to matchings with cardinality \(m\), is minimum total absolute localization error \(e\).

The independent one-dimensional matching recurrence compares prefixes of two sorted coordinate lists. For each pair of prefixes, skip the last referral, skip the last target, or match the last pair when it is within tolerance. States are ordered by larger \(m\), then smaller \(e\). The restriction to noncrossing matchings preserves the two objectives. For \(a\le b\) and \(g\le h\), when \((a,h)\) and \((b,g)\) are feasible, \((a,g)\) and \((b,h)\) are also feasible and satisfy \(|a-g|+|b-h|\le |a-h|+|b-g|\). Uncrossing therefore cannot decrease cardinality or increase error. The reference event scorer is cross-checked on both objective values. Distinct assignments can have the same objectives. Per-site assignments retain the historical scorer's convention.

## Interpretations and denominators

| Quantity | Definition |
| --- | --- |
| Conditional site recovery | \(m / |G_H|\). Undefined for an empty covered target set. |
| Referral match rate | \(m / |A|\). Undefined for an empty list. |
| Recovery against requested budget | \(m/K\). Counts empty slots against the requested workload. |
| Target coverage | \(|G_H|/|G|\), when an independently documented denominator exists. |
| End-to-end documented recovery | \(m/|G|\), when the full eligible target inventory is known. Unsupported documented targets contribute no match. |
| Matched localization mean error | \(e/m\), defined only when a match exists. |
| Acquisition-normalized yield | \(m/D\), where \(D\) is total acquired traversal distance in kilometres. Multiplying common route length by pass count gives a retrospective support-distance proxy. |
| Workload curve | Plot \(m\), \(m/|G_H|\) or \(m/|A|\) against declared values of \(K\), with actual referral count and coverage alongside. |
| Area under the recovery–budget curve | Trapezoidal integral over a declared common interval, divided by interval length when reporting a normalized area. Use a fixed aggregation and points for all methods. |

An unmatched referral lacks a documented-site match at the declared tolerance. Negative labels and unrecorded physical conditions require independent adjudication before estimating true false detections. False alerts per kilometre in the earlier event protocol refer to unmatched alert clusters against the documented inventory. Joints and turnouts are documented track features with characteristic responses. Their condition needs separate survey evidence to classify damage.

Holding support and lists fixed, maximum-cardinality recovery cannot decrease when tolerance increases or when a nested list gains referrals. A separately optimized top-\(K\) list can replace earlier referrals, so its cardinality curve has no such guarantee. The secondary localization mean may rise as larger tolerances admit additional matches. Moving the grid can change the score and the eligibility of a target. Cross-grid comparisons report coverage and consider the common covered sites. Metric verification uses synthetic boundary and gap cases. Repeated traversals, folds, model seeds and grid offsets reuse the same nine physical sites.

## Additive optimizer and geometry controls

Given scores \(q_i\), maximize \(\sum_{i\in A}q_i\) among lists of size \(K\) satisfying the exclusion rule. If \(K\) is infeasible, use the largest feasible smaller size and record the shortfall. Order candidates by chainage, then let \(p(i)\) be the number of earlier candidates strictly more than \(d\) away from candidate \(i\). For the first \(i\) candidates and list size \(k\), the recurrence is

\[
D(i,k)=\max \big\{D(i-1,k),\, D(p(i),k-1)+q_i\big\}.
\]

The empty-set value is zero; unreachable positive-cardinality states are excluded. A feasible set either omits candidate \(i\) or includes it with previous candidates restricted to the prefix of length \(p(i)\). Optimal substructure establishes exactness for additive utilities on ordered one-dimensional coordinates. Prefix lookup costs \(O(N\log N)\), and the recurrence has \(O(NK)\) states. The implementation stores tuples for deterministic lexicographic ties. Tuple copying adds a worst-case factor of \(K\) in time and uses \(O(NK)\) entries in the retained rows. The exact score gap is reported only between equal-cardinality lists. Maximizing an uncalibrated score does not imply maximizing physical-site recovery.

The uniform baseline places referrals near midpoint quantiles of cumulative observed support length. It uses the same separation rule and minimizes additive absolute displacement from the ordered quantile locations. Unsupported gaps contribute zero observed length. The random baseline samples uniformly from separated sets of maximum feasible size up to the budget. A suffix recurrence counts the sets after taking or skipping each candidate, and deterministic integer unranking selects one set per draw. The replay uses at least 1,000 draws per geometry and keeps seed-invariant geometry controls at one row per fold and geometry. The random standard error measures Monte Carlo precision for that fixed geometry.

The coverage heuristic starts with no referrals and repeatedly selects the feasible centre covering the largest still-uncovered score mass within 15 m and within the same support component. It counts each covered candidate score once and uses the same exclusion rule. This greedy heuristic can stop short of the budget and carries no optimality guarantee. It uses no site labels or measured physical alignment uncertainty. The additive optimum and coverage heuristic serve as separately specified decision rules.

## Reproduction

Run the synthetic verification from the repository root with the project's scientific Python environment.

```powershell
python model_training/rail_care/test_referral_selection.py
```

Run the score-only replay on the RTX 5070 laptop using a fresh output directory.

```powershell
python model_training/rail_care/run_referral_optimization.py --output "$env:TEMP/rail-bench-referrals"
```

The study first checks archived one-pass totals for seven score arms and the three-pass equal RF and TRACK-OT++ result. It then publishes matched greedy, additive exact and coverage results over the original route masks. Its staged factorial uses all one-, two- and three-pass subsets, budgets 1, 2, 3, 5 and 10, and tolerances 5, 10 and 15 m at the original grid. The primary three-referral setting additionally varies grid offset, exclusion distance and segment width one at a time. The 10 m grid recomputes eligibility and is reported with its own coverage. Timing measures selection only and does not characterize device inference or physical inspection time.

[Guarded Rail-VIVID scorer](../model_training/followup/bounded_source/railvivid/events.py) · [Published spatial benchmark](INSPECTION_BENCHMARK_RESULTS.md) · [Scorer and selector tests](../model_training/rail_care/test_referral_selection.py)
