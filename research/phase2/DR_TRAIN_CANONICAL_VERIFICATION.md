# DR-Train canonical archive verification

## Status at 22:13:39 IST on 9 December 2026

**FAILED_INTEGRITY_CHECK.** The RTX 5070 laptop confirmed that the download reached the publisher's exact size of **138,788,359,897 bytes** at 21:39:20 IST. After an initial interruption, the laptop completed a single sequential read for whole-file MD5. The file failed the expected publisher digest `4162d8050b97c3b0a9618676d87e2e6e`. The verifier stopped before canonical inventory or downstream data checks. Its first run did not print the observed digest.

The earlier drive interruption and logged delayed-write error give a concrete area to inspect. They do not determine the location or number of differences. The transfer's later byte-range checks validated response position and length. They did not replicate the publisher's whole-file integrity check.

## Read-only diagnosis

Compare narrowly bounded byte windows around the recorded exact resume offsets with official publisher responses validated by status, range and length. Record local and source SHA-256 for each inspected window. Inspect local and publisher ZIP structures and validate individual ZIP member payloads as needed. A ZIP member CRC covers its uncompressed data. Matching member CRCs alone cannot establish that archive metadata, compressed bytes and headers match the official archive.

A recovery candidate should be assembled separately from the original. The benchmark gate remains the exact byte count and publisher MD5 after recovery, followed by independent data-cohort checks.

## Waveform and label gates

The existing numeric QC records trace 46 previous decode or integrity flags to channel 8 on LRV4313, with channels 1–7 and GPS passing the original checks. The publisher identifies channel 8 as the rear triaxial accelerometer's vertical axis. The affected records span 18 August through 10 December 2015. The canonical-member recheck is pending a verified archive.

Maintenance prioritization requires historically verified work-to-track linkage and eligible negative follow-up independently of the archive digest.

[Publisher release and checksum](https://zenodo.org/records/5816232) · [Canonical cohort audit](../../model_training/rail_care/audit_dr_train_publisher_cohort.py) · [Targeted waveform recheck](../../model_training/rail_care/recheck_dr_train_channel_eight.py) · [Maintenance gate](DR_TRAIN_FINAL_BENCHMARK.md)
