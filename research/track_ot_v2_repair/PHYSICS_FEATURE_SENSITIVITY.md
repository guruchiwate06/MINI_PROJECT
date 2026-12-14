# Physics feature sensitivity

Compare the original 66 pinned features, 18 additional robust and spectral features alone, and their union at 84. The reduced feature set includes IQR, median absolute deviation and normalized Welch spectral entropy for each of the six channels. The RF uses the same split, depth, leaf limit, tree count and seed across representations. Each feature is calculated inside its own native sample window.

The previous validation study reported 20/27 greedy and 22/27 exact for the raw 18-feature arm, versus 12/27 under either policy for the 66-feature arm. Its raw greedy lists submitted 78 versus 81 referrals. Exact results share 81 referrals, and the per-arm counts matter when interpreting greedy changes.

[Parent sensitivity table](../track_ot_v2/evidence/physics_development/physics_development.csv)

The raw 18-feature development RF result reproduced. Under the same local-then-smooth pipeline in the retrospective replay, the 18-, 66- and 84-feature forests recovered 47, 42 and 41 of 81 opportunities under both selectors. Within the 18-feature forest, raw scores recovered 31/81, local adjustment 33/81, smoothing alone 36/81 greedy and 34/81 exact, smoothing then local 40/81, and local then smoothing 47/81. Feature choice and spatial ordering both mattered. Across archived and new RF controls, the raw and alternative ordering results prevent attributing the gain to reducing feature count alone. [Matched sensitivity](evidence/heldout/summary.csv)
