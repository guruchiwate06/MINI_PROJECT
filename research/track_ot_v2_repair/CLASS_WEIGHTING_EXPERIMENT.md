# Class weighting experiment

Compare unweighted BCE, positive-weighted BCE and balanced resampling with the compact model. In weighted BCE the positive multiplier is the ratio of eligible negative and positive training windows. Balanced resampling draws the same number of examples per epoch with equal expected class counts and leaves the BCE multipliers at one.

Use prevalence, validation AUC, AP and physical recovery to distinguish a useful ranking change from an operating-threshold change. For example, class weighting may lift the raw probability of nearly every window. The exported confusion counts use logit zero and should be read separately from the fixed-budget referral metric. For comparable fusion, subtract the imposed prior shift from the weighted or resampled logit before applying sigmoid.
