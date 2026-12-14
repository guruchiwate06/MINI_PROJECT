# IEEE paper architecture and human-author package

**Recommendation** — Build the paper around the audited 25-arm AP-to-site-recovery comparison and its tolerance dependence. Treat the two simple spatial rules as tied under exact selection. Keep the current limits, nine sites on one retrospective corridor, visible next to the primary results.

| Deliverable | File |
| --- | --- |
| Original five-page forensic audit and old-versus-new assessment | [Original audit](01_Original_Paper_Audit/FORENSIC_AUDIT.md) · [Comparison matrix](01_Original_Paper_Audit/OLD_VERSUS_NEW.md) |
| Narrative, novelty and provisional page allocation | [Narrative and novelty](02_New_Paper_Architecture/NARRATIVE_AND_NOVELTY.md) · [Five-page plan](02_New_Paper_Architecture/PAGE_PLAN.md) |
| Writing and reviewer guidance | [Section guide](03_Human_Writing_Guide/SECTION_BY_SECTION.md) · [Five reviews and competitiveness](09_Reviewer_Assessment/IEEE_HOSTILE_REVIEW.md) |
| Mathematics and experimental evidence | [Method specification](04_Mathematical_Framework/METHOD_SPECIFICATION.md) · [Evidence notes](05_Verified_Results/EVIDENCE_NOTES.md) · [Source manifest](05_Verified_Results/SOURCE_MANIFEST.json) · [Visual export hashes](05_Verified_Results/EXPORT_DIGESTS.json) |
| Editable figures and verified tables | [Figure notes](06_Figures/FIGURE_GUIDE.md) · [Figures](06_Figures/) · [Tables](07_Tables/) |
| Bibliography | [Citation map](08_References/CITATION_MAP.md) · [Verified BibTeX](08_References/VERIFIED_REFERENCES.bib) |
| Actual venue status and official format | [IEEE requirements](11_Submission_Checklist/IEEE_REQUIREMENTS.md) · [LaTeX scaffold](10_IEEE_Template/ieee_author_template.tex) · [Layout preview](10_IEEE_Template/ieee_layout_preview.pdf) · [Template notes](10_IEEE_Template/TEMPLATE_NOTES.md) |
| Remaining scientific blockers and human actions | [Conditional experiment](09_Reviewer_Assessment/CONDITIONAL_EXPERIMENTS.md) · [Authorship and AI](11_Submission_Checklist/HUMAN_AUTHORSHIP_AND_AI.md) · [Coauthor gates](11_Submission_Checklist/COAUTHOR_REVIEW.md) |

The package is anchored at Phase V `4d4ccacce28f16b77c994435eb9e4f88095e4c90` and Phase IV `5ae6e45346c4b93ed34f8560e25f1c6d367dade0`. It draws on the exact local five-page PDF rather than a same-year near match. Build verifies all pinned archive inputs and compares direct historical arms to the derived results.

```text
python conference_paper/IEEE_Final_Architecture/05_Verified_Results/build_package.py --check --figures
```

Check the delivered binary and editable visual exports with `--check --exports`. The figure and PDF scaffold renders were visually inspected. The placeholder preview is two pages and the editorial allocation remains five pages.

**Status** — Ready for author drafting and conference confirmation. The final prose, actual venue compliance and five-author approval remain author actions.
