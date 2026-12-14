# Reproduction commands

Clone the repository into a fresh checkout, switch to `research/rail-bench-submission`, and verify the version reported in the package master report. Keep full Git history on this branch so the Phase IV baseline and per-file source commits are reachable. Fetch Git LFS when opening committed binary figures or generate the figures from public tables. Follow [requirements](requirements.txt).

```text
python research/submission/reproduction/run_public_checks.py --output <scratch>/test_summary.json
python research/submission/reproduction/verify_evidence.py --check
python research/submission/reproduction/build_figures.py --format png pdf
python research/submission/reproduction/build_manuscripts.py
```

The source digest is SHA-256 after normalizing text newlines to LF. PDF and DOCX paths and their raw delivered hashes are in the artifact manifest. Binary PDF export includes Word/rendering metadata, so verifying a binary hash authenticates a delivered file. Regeneration verifies contents and can vary with rendering engine and font versions.

The Word PDFs were exported from the actual editable manuscript and supplement by Microsoft Word through `export_word_pdf.ps1`, with no author changes entered during export. The editable LaTeX versions can be built from their own directories with XeLaTeX or Tectonic. Source-relative paths point at the vector figures. The release provides the same analysis artifacts through either format.

For the separate raw-read verification on the RTX 5070, use the authenticated archive and ordered operations in the [Phase IV reproduction guide](../../phase4/REPRODUCTION.md). The historical score archive uses the inputs identified in the main spatial protocol; preserve provider and local artifact access rights.
