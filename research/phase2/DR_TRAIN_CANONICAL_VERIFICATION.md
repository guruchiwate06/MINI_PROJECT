# DR-Train canonical archive verification

## Status at 22:13:39 IST on 9 December 2026

**FAILED_INTEGRITY_CHECK.** The RTX 5070 laptop confirmed that the download reached the publisher's exact size of **138,788,359,897 bytes** at 21:39:20 IST. After an initial interruption, the laptop completed a single sequential read for whole-file MD5. The file failed the expected publisher digest `4162d8050b97c3b0a9618676d87e2e6e`. The verifier stopped before canonical inventory or downstream data checks. Its first run did not print the observed digest.

The earlier drive interruption and logged delayed-write error give a concrete area to inspect. They do not determine the location or number of differences. The transfer's later byte-range checks validated response position and length. They did not replicate the publisher's whole-file integrity check.

## Read-only diagnosis

Compare narrowly bounded byte windows around the recorded exact resume offsets with official publisher responses validated by status, range and length. Record local and source SHA-256 for each inspected window. Inspect local and publisher ZIP structures and validate individual ZIP member payloads as needed. A ZIP member CRC covers its uncompressed data. Matching member CRCs alone cannot establish that archive metadata, compressed bytes and headers match the official archive.

A recovery candidate should be assembled separately from the original. The benchmark gate remains the exact byte count and publisher MD5 after recovery, followed by independent data-cohort checks.

## Waveform and label gates

The existing numeric QC records trace 46 previous decode or integrity flags to channel 8 on LRV4313, with channels 1–7 and GPS passing the original checks. The publisher identifies channel 8 as the rear triaxial accelerometer's vertical axis. The affected records span 18 August through 10 December 2015. The canonical-member recheck confirmed the reported shape or length failures after full archive recovery.

Maintenance prioritization requires historically verified work-to-track linkage and eligible negative follow-up independently of the archive digest.

[Publisher release and checksum](https://zenodo.org/records/5816232) · [Canonical cohort audit](../../model_training/rail_care/audit_dr_train_publisher_cohort.py) · [Targeted waveform recheck](../../model_training/rail_care/recheck_dr_train_channel_eight.py) · [Maintenance gate](DR_TRAIN_FINAL_BENCHMARK.md)

### Targeted comparisons on the RTX 5070

Twelve of thirteen windows matched the publisher bytes. The mismatched 8 MiB window crosses resume byte 89,447,334,404. Differences lie in the half-open span [89,445,466,628, 89,447,334,404), covering 1,867,776 bytes. All 1,862,401 differing local bytes were zero. The sampled window around the 103.8 GB drive incident and the ZIP64 tail both matched. These results identify an actual affected span and do not establish the state of unsampled ranges.

| Compared 8 MiB window | SHA-256 |
| --- | --- |
| Local | `026b5b33a882d0f10ad7b23efdacd25ca09a7771d002bc601d61aca469584391` |
| Publisher | `8cd928bd9b841af5c49c5adefa852ab023d51a11229afd766cb9c5d298a0dde8` |

The laptop started a read-only whole-archive scan using the 49,242 entries in the local central directory. It records failed member regions and computes the original MD5 in the same pass. If it finds failures only within the diagnosed region, the staged repair copies the original into a separate file and substitutes the publisher's verified bytes at the affected span. The candidate must pass the publisher MD5 during assembly and again from the persisted file before any downstream work.

[Staged copy reconstruction](../../model_training/rail_care/rebuild_dr_train_candidate.py)

### Recovery outcome on 10 December 2026

The archive scan checked 49,242 ZIP entries. One member failed CRC-32 and its byte range contained the previously diagnosed zero-filled span. The laptop rebuilt a separate archive, then independently verified its full on-disk size and publisher MD5. The original remains available as diagnosed evidence. The canonical inventory found 6,318 eligible entries grouped as distinct candidate traversals out of 6,873. Membership eligibility does not imply waveform quality.

All 46 previously flagged LRV4313 channel-8 waveforms were present but had fewer than 256 samples in the checksum-verified publisher archive. The narrow failure is present in the release bytes, independently of the original local corruption. The original numeric subset of 1,334 remains documented.

[Published recovery and canonical evidence](../../model_training/rail_care/evidence/dr_train_phase2_archive/) · [Full-cohort numeric protocol](DR_TRAIN_CANONICAL_NUMERIC_QC.md)
