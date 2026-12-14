# Rail-VIVID Phase II

The research report links completed results, papers, data gates and cited evidence. The parent five-page paper is preserved in the original workspace. This directory adds a technical supplement whose tables and figures are generated from the linked numerical archive.

- [Master report](PHASE_II_MASTER_REPORT.md)
- [Publication verdict and scope](FINAL_PUBLICATION_VERDICT.md)
- [Experiment registry](EXPERIMENT_REGISTRY.csv) and [claim evidence](CLAIM_EVIDENCE_MATRIX.csv)
- [Independent CITEF component results](EXTERNAL_VALIDATION_RESULTS.md)
- [Technical supplement source](TECHNICAL_SUPPLEMENT.md)
- [Reproduction instructions](INDEPENDENT_REPRODUCTION_REPORT.md)

From the repository root, verify the release and regenerate its analysis tables with `python research/phase2/summarize_evidence.py --tables`. To make the supplement PDF and vector figures, install the render requirements in an isolated environment, then use `python research/phase2/render_supplement.py --output <folder>`. The bounded laptop experiments used the separately recorded runtime in the reproduction report. No private annotation images or raw waveform archives are part of this package.
