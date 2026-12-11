# Temporal factorial ablation

Use the compact and historical models crossed with unweighted and weighted BCE at eight epochs. Pair fold and seed before calculating differences. For each endpoint, compute the main weighting effect as the mean of its two within-architecture differences. Compute the encoder effect as the mean of its two within-loss differences. The interaction is the change in the weighting effect when moving from compact to historical. Report fold-level estimates alongside the pooled, correlated summaries.
