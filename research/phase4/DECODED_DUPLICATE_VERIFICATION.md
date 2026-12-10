# Independent decoded duplication verification

**`COMPLETE_POSITIVE_RESULT`** for exact array repetition in all 35 pinned Phase III candidate pairs. Across 175 paired acceleration channels, sample values, native dtype, shape, length and byte-order interpretation agreed. All paired acceleration source members had distinct MAT hashes. All 35 corresponding GPS members also had distinct MAT hashes and exactly equal decoded arrays. All 70 record keys are distinct. Thirty-four pairs have different published calendar dates and acquisition groups. The pair counts cluster in two unordered key-date groups with multiplicities 34 and 1.

The independent SciPy/MAT v5 and HDF5 reader checked source hashes and used native same-kind, same-width comparisons. It avoided the original verifier and floating-point promotion. Repacking the same array can change serialized bytes. Different hashes and equal arrays do not identify how the files were produced. [Verifier](../../model_training/rail_care/run_phase4_duplicate_verify.py) · [RTX 5070 aggregate](evidence/duplicate_verify.json)

## Calendar provenance

The follow-up read 70 GPS files and zero acceleration files. Across all 35 pairs, neither key date fell within the decoded GPS serial date span under either UTC or Pittsburgh local interpretation. GPS duration p05/median/p95 were 12.60/196.99/600.45 s. These comparisons demonstrate record-date discrepancies in the exported fields and are insufficient to adjudicate actual acquisition dates. Use “published key date” for grouping, and avoid inferring an undocumented mechanism. [GPS evidence](evidence/duplicate_recorded_dates.json)

## Taxonomy and scope

| Pattern | What this audit establishes |
| --- | --- |
| Byte-identical MATs | Distinct hashes in the implicated set |
| Identical re-encoded data | Equal arrays across all five ordered native acceleration channels and GPS |
| Partial reuse | Phase III bounded equal-length, same-vehicle/same-mount normalized-prefix screen found 34 pairs, all among the confirmed full duplicates |
| Shifted, truncated or reversed reuse | Full search outside verified pairs remains unmeasured |
| Near-duplicate signals | Unmeasured at full-cohort scale. Nearby waveforms can be physically similar |
| Legitimately repeated acquisition | Repeated traversals are expected. Exact decoded equality in six arrays merits a provenance flag |

The independent readback verifies a pinned candidate set. Its scope cannot rule out undetected partial or approximate repeats elsewhere. Full re-screening would require a separately scoped candidate generator and reporting of adjudicated false positives. The audit read 420 members, 806.6 MB compressed, with 32.35 s timed inside the readback on the RTX 5070. It publishes only aggregates.
