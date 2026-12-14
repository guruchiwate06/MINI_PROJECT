# Temporal factorial ablation

Use the compact and historical models crossed with unweighted and weighted BCE at eight epochs. Pair fold and seed before calculating differences. For each endpoint, compute the main weighting effect as the mean of its two within-architecture differences. Compute the encoder effect as the mean of its two within-loss differences. The interaction is the change in the weighting effect when moving from compact to historical. Report fold-level estimates alongside the pooled, correlated summaries.

| Eight-epoch encoder | BCE validation AP / AUC | Weighted BCE validation AP / AUC |
| --- | --- | --- |
| Compact | 0.1185 / 0.4663 | 0.2305 / 0.6168 |
| Historical residual | 0.5745 / 0.9365 | 0.5529 / 0.9173 |

The mean AUC encoder effect is +0.3854, compared with a +0.0657 mean weighting effect and a −0.1697 interaction. The within-fold mean AUC encoder effects are +0.3863, +0.3789 and +0.3911. The paired AP calculations give +0.3892 for the encoder, +0.0452 for weighting and −0.1336 for the interaction.

The residual architecture bundle is the dominant measured lever. Weighting is useful under the compact design, with a weaker or adverse change under the full residual model. [Underlying metrics](evidence/development/learning_curves.csv)
