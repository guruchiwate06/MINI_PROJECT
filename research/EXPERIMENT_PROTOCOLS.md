# Experiment protocols

The frozen primary setting is one traversal, three referrals, five-metre matching tolerance, a five-metre grid at zero origin, and strict separation greater than twenty metres. The replay retains the common eligible intersection of the three original test traversals. It reports the achieved list size, observed route kilometres, covered documented-site denominator, and one-to-one event matches. We use unmatched documented-site referrals as the residual category because site ground truth is incomplete.

| Study | Inputs | Settings and decision rule |
| --- | --- | --- |
| Historical matched scores | Archived fold, seed, manifest, metrics and prediction hashes | Preserve published primary point, all nine fits and the original validation weights. Report comparisons to unadjusted fusion and moving average. |
| Physical controls | Frozen 66-channel-feature columns, the exact same scored windows, and seed-42 RF | One fit per fold. Six fixed high-tail scalar rules, train-only monotonic scoring, plus prespecified standardized balanced logistic regression. All seven pass subsets, K = 1, 2, 3, 5, 10 and tolerances 5, 10, 15 m. |
| Selector controls | Frozen RF, TCN fusion, TRACK-OT++ and adaptive-gate scores | Greedy, exact additive and marginal score coverage. Also report deterministic spatially uniform and 1,000 uniform feasible random lists per geometry. Geometry-only controls are invariant to model seed. |
| Robustness | Published matched clean and stressed predictions | Keep calibration and archived inputs fixed while testing missing modalities and signed shifts. Match availability and observation rows before comparing models. |
| Repeated acquisition | Common support across the same three recorded traversals | Enumerate every one-, two- and three-pass subset. Report pass count and pass × eligible route km as a proxy. Simultaneous physical acquisition costs also need boarding time, deadheading and crew time. |
| Prospective | Untouched corridors, independent survey, data permission and registration | Freeze a route mask, code and model revision, point matching, operating budget, calendar splits, access, and bounds on calibrated localization. The existing Rail-VIVID set serves as development evidence for this study. |

Sensitivity replays use 5, 10 and 15 m match tolerance, ten grid origins at 0.5 m increments, 10/20/30 m separation, and an alternate 10 m grid. The staged design varies factors around the existing endpoint. It does not treat each cell as an independent replication or select a favorable primary endpoint afterward. [Mathematical specification](MATHEMATICAL_FRAMEWORK.md)
