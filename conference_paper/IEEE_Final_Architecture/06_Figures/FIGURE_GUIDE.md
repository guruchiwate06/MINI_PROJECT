# Figure placement and author caption notes

| Asset | Placement | Factual details for author-written caption |
| --- | --- | --- |
| `fig1_architecture` | Full width in methodology | Onboard observations, frozen detector scores, shared eligible cells, separated referrals, one-to-one matching and operational counts. Target inventory feeds matching only. Diagram represents a workflow rather than observed performance |
| `fig2_ap_recovery` | Full width near first results paragraph | Panel a plots 25 related arms, common workload at one traversal, three referrals and 5 m tolerance. Diamond marks AP leader, triangle marks highest site recovery. Panel b compares the AP leader's recovery against the best set across both tolerances and three pass counts. Symbols overlap when the leader joins the best set. Rank association is descriptive |
| `fig3_sensitivity` | One column near Table I or supporting material | Panel a shows the separate spatial replay across listed budgets, fixed τ=5 m and zero origin. Panel b shows the local-minus-moving-average paired count by grid origin at K=3. Neither panel supplies independent uncertainty. Exact comparison appears in Table I |
| Optional CITEF and DR-Train | Supporting artifacts | [Phase V figure index](../../../research/submission/FIGURE_AND_TABLE_INDEX.md), measured CITEF ratios and duplicate split crossing. Prefer the shorter article unless the venue allots supplemental space |

Source SVG keeps geometry and labels editable. Portable PDF embeds TrueType fonts. Full-width exports use 7.08 inch nominal canvas and single-column sensitivity uses 3.42 inch. Reproduce the assets from the pinned CSVs with `python conference_paper/IEEE_Final_Architecture/05_Verified_Results/build_package.py --check --figures`.
