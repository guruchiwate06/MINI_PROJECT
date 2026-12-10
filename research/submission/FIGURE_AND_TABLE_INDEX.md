# Figure and table inventory

Eight figures export as vector PDF and 600 dpi PNG. The [figure source map](FIGURE_PROVENANCE.csv) supplies captions and numeric inputs. Journal artwork numbering follows the document callouts.

| Asset | Main or supplement callout | Content |
| --- | --- | --- |
| Fig1 | Main Fig. 1 | Inspection workflow from score windows to matched referrals |
| Fig2 | Main Fig. 2 | AP and fixed-workload recovery across 25 frozen arms |
| Fig3 | Supplement Fig. S1 | Six score-rule counts, exact versus greedy |
| Fig4 | Main Fig. 3 | Budget, tolerance and grid-origin sensitivity |
| Fig5 | Supplement Fig. S2 | CITEF wavelength versus broadband paired ratios |
| Fig6 | Supplement Fig. S3 | DR-Train eligibility and route support |
| Fig7 | Supplement Fig. S4 | Distributions of known-pair crossing under randomized policies |
| Fig8 | Supplement Fig. S5 | Empirical evidence boundaries |

[Editable CSVs](tables/) provide primary workload, physical baselines, AP recovery arms and sensitivity, grid origin, budget/tolerance, paired site deletion, paired CITEF contrasts, DR-Train cohort and duplicate split crossings. Main Table 1 is also editable in the DOCX. The supplement anatomy uses callout IDs distinct from asset IDs. Generate journal-preferred vector EPS when needed with `python research/submission/reproduction/build_figures.py --format eps --output <scratch>` and rename assets to match main article callouts. Public binaries are linked in the [delivery manifest](evidence/DELIVERY_MANIFEST.json).
