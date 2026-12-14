# Class weighting experiment

Compare unweighted BCE, positive-weighted BCE and balanced resampling with the compact model. In weighted BCE the positive multiplier is the ratio of eligible negative and positive training windows. Balanced resampling draws the same number of examples per epoch with equal expected class counts and leaves the BCE multipliers at one.

Use prevalence, validation AUC, AP and physical recovery to distinguish a useful ranking change from an operating-threshold change. For example, class weighting may lift the raw probability of nearly every window. The exported confusion counts use logit zero and should be read separately from the fixed-budget referral metric. For comparable fusion, subtract the imposed prior shift from the weighted or resampled logit before applying sigmoid.

| Compact model, eight epochs | Training AUC | Development AP | Development AUC |
| --- | ---: | ---: | ---: |
| Unweighted BCE | 0.596 | 0.118 | 0.466 |
| Weighted BCE | 0.709 | 0.231 | 0.617 |
| Balanced sampling | 0.774 | 0.226 | 0.648 |

Weighting improves the compact model’s ranking. In the full residual architecture, weighting reduces mean eight-epoch development AUC from 0.937 to 0.917. It increases positive hits at the raw probability threshold along with false positives. [Learning metrics](evidence/development/learning_curves.csv)
