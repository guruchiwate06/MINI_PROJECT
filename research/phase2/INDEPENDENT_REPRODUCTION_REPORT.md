# Independent reproduction report

At the preserved parent, the published-evidence audit passes and regenerates core manuscript counts from archived predictions and derived tables. Phase II has a second execution path: the original numerical work ran on the 5070 laptop; the local evidence checker independently recomputes 60 objective and 30 synthetic aggregate cells, verifies the CSV content digests and resolves 49 of 81 archived prediction pins. GitHub's Ubuntu runner independently checks the historical evidence and deterministic matching fixtures. The audit accepts matching LF or CRLF content only if one form matches the expected SHA-256. This independent check is a score/evidence replay. The raw field-to-prediction and camera lineage remain incomplete.

- Parent evidence freeze: `6aa0317999dbce3411c469cca811c91c83d2ef7f`.
- Development-run freeze: `092b0c8f893dac88a431874915cb4dcae957a402`.
- Bounded RTX execution evidence: `9d38e15bebba51fce659c85ed3a6ce694f5fa0ba`.
- The exact CITEF first-two-file component output was published at c6a2a1e827b68d814fbe947c51788f9a81b6443c and repeats the first-file checkpoint (19b9f85b40e18c70aec11507767948cae69e2777) exactly. The camera packet staging audit was published at 34d4d5a. Frozen files link to their exact publisher bytes.

Canonical runtime was Windows Python 3.11.17, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.1 and scikit-learn 1.9.1, with h5py 3.14.0 for CITEF. The release's CI smoke dependencies are pinned separately in YAML. The H01 runner verifies test AP for the two historical reference arms at absolute tolerance 1e−12 and verifies all 15 discrete referral summaries per reference arm exactly. Synthetic matching fixtures independently check cardinality against the archived dynamic program. The resulting artifacts do not prove deep-model reproduction.

From the repository root, run `python research/phase2/summarize_evidence.py`, `python -m unittest discover -s model_training/rail_care -p test_phase2_uncertainty.py` and `python model_training/rail_care/check_benchmark_release.py`. To regenerate derived CSVs, run the first command with `--tables` in a checkout containing the parent commit. The separate experiment scripts and preflight document the original-run dependencies. The CITEF source data can be obtained from the publisher and the original pilot script verifies each size and hash before loading. Use a fresh output directory.

[Frozen tests](FROZEN_DEVELOPMENT_TESTS.md) · [Verified Ubuntu baseline run](https://github.com/guruchiwate06/MINI_PROJECT/actions/runs/48273750239) · [CITEF release](https://zenodo.org/records/16569018)
