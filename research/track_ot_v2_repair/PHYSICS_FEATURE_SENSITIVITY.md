# Physics feature sensitivity

Compare the original 66 pinned features, 18 additional robust and spectral features alone, and their union at 84. The reduced feature set includes IQR, median absolute deviation and normalized Welch spectral entropy for each of the six channels. The RF uses the same split, depth, leaf limit, tree count and seed across representations. Each feature is calculated inside its own native sample window.

The previous validation study reported 20/27 greedy and 22/27 exact for the raw 18-feature arm, versus 12/27 under either policy for the 66-feature arm. Its raw greedy lists submitted 78 versus 81 referrals. Exact results share 81 referrals, and the per-arm counts matter when interpreting greedy changes.

[Parent sensitivity table](../track_ot_v2/evidence/physics_development/physics_development.csv)
