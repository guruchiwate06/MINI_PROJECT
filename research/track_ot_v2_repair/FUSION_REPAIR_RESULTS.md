# Fusion repair

The main factorial applies fixed temporal weights of 25% and 50% to forest scores. Prior-adjusted temporal probabilities do not use validation-fitted calibration. The separate OOF diagnostic holds out traversals and site sectors jointly inside outer training, purges the 20 m boundary guard and fits weights, ridge residual and logistic stack on eligible OOF data. The agreement gate has a fixed formula. All spatial processors and referral policies are shared.

The OOF check is a secondary validation experiment. Its scores do not change the separately frozen retrospective candidate. Probability metrics describe window scores. The same metrics after local contrast or smoothing describe an ordinal score transformation whose units can change.

| Development fusion with local then smooth | Greedy | Exact |
| --- | ---: | ---: |
| RF only | 27/27 | 17/27 |
| Frozen 25% temporal contribution | 27/27 | 18/27 |
| Equal contribution | 27/27 | 17/27 |
| OOF-selected weight | 27/27 | 17/27 |
| OOF logistic stack | 27/27 | 21/27 |
| OOF ridge residual | 27/27 | 17/27 |
| Fixed agreement gate | 27/27 | 19/27 |

The stack fitted 5,606, 3,586 and 2,821 eligible OOF observations per seed in folds 1–3. Its mean temporal coefficients are +1.104, −0.432 and −1.171. The OOF-selected mean RF weights are 0.750, 0.917 and 1.000. This variation and the saturated greedy comparison limit the case for one fixed temporal contribution. For the frozen retrospective fusion, window Brier improved from 0.1116 to 0.0909 versus its matched RF. The ranking after postprocessing and the physical hits declined on the primary matched comparison. The OOF alternatives remain development-only. [OOF tables](evidence/fusion/) · [Retrospective classification](evidence/heldout/window_metrics.csv)
