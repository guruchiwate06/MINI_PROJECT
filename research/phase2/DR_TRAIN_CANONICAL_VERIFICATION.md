# DR-Train canonical archive verification

The RTX 5070 laptop completed the transfer on 9 December 2026 at 21:39:20 IST. A live check at 21:41:26 IST found **138,788,359,897 bytes** on disk, matching the published byte count, with zero active transfer writers. The scheduled full-file verifier started at 21:40:01 IST and was reading the archive. Its observed publisher MD5 result is pending. The published target MD5 is `4162d8050b97c3b0a9618676d87e2e6e`.

The existing numeric QC records identified all 46 previous decode or integrity flags as channel 8 on LRV4313, with channels 1–7 and GPS passing the original checks. These records are from 18 August through 10 December 2015. The publisher identifies channel 8 as the rear triaxial accelerometer's vertical axis. The exact canonical-member payload and cause are pending recheck. The follow-up first inventories exact channel/GPS membership in the verified ZIP directory. It then reads only the affected original channel members from the verified archive and checks numeric kind, finite samples, shape and length. The central-directory cohort counts do not assert numeric validity.

Full archive integrity permits reproducible waveform reconstruction. The maintenance benchmark still requires a date-effective work-to-track join and eligible negative follow-up. Preserve the previous label and split gates.

[Publisher release and checksum](https://zenodo.org/records/5816232) · [Canonical cohort audit](../../model_training/rail_care/audit_dr_train_publisher_cohort.py) · [Targeted waveform recheck](../../model_training/rail_care/recheck_dr_train_channel_eight.py) · [Maintenance gate](DR_TRAIN_FINAL_BENCHMARK.md)

The initial scheduled process exited with an interrupted status. The laptop confirmed that process had stopped, then started a single replacement verifier. It measured roughly 120 MiB/s at startup. The existing verifier reads the file once for the recorded MD5 and again while generating the canonical inventory. The replacement task chains the canonical membership inventory, channel-eight recheck and maintenance-metadata audit after a matching checksum and stages only the resulting aggregates for GitHub.
