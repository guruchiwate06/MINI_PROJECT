# Independent Validation Protocol & Technical Data Request (`Phase M`)

## 1. Why Independent External Validation Is Strictly Required
All evaluations in the Rail-VIVID testbed repeat **`9` physical corridor sites across `20` runs** (`81` opportunity slots across 3 outer splits on a single `1.4 km` East Broad Top Railroad segment). Neither `50/81` nor incremental `DEV` improvements prove cross-corridor generalization, physical calibration accuracy better than GNSS repeatability (`< 0.8 m`), or causal defect-repair tracking without:
1. Surveyed ground-truth chainages independent of nominal GNSS traces,
2. Exact physical accelerometer/GNSS antenna station offsets & hardware sync specs,
3. Multi-corridor / multi-vehicle holdout acquisitions (including repaired-vs-unrepaired before/after runs).

---

## 2. Independent Prospective Validation Design
A credible prospective validation protocol should require:
- **Geographic & Rolling-Stock Holdout:** At least `>= 2` distinct rail corridors/turnouts not seen in parameter fitting, traversing both switches and insulated/bolted joints across `15–60 km/h` using both similar primary-bogie and clean-axle sensors.
- **Blind Physical Referral Logging:** Run locked PCMC Stage 1–5 (`perm5`/`ens9` + speed-normalized clean-channel coincidence + `>20 m` NMS) on streaming traversals *before* ground crew inspection; evaluate **matched hit precision/recall @ `K` referrals**, **common-matched MAE**, and **unlisted impulsive anomaly field verification** (checking whether consistent track peaks at unlisted coordinates correspond to undocumented minor fasteners/welds/joints!).
- **Calibrated Coordinate Uncertainty Verification:** Record GNSS lock/RTK status (`RTK-fixed` vs float/DGPS), hardware PPS timestamp skew, and wheel-encoder odometer ticks cleanly so physical localization error budgets do not stall at sample-and-hold plateaus (`0.7 s`).

---

## 3. Draft Technical Inquiry to Original Rail-VIVID Authors (HOLD — Human Approval Required)

> **[DO NOT SEND AUTOMATICALLY — DRAFT FOR HUMAN REVIEW ONLY]**

**Subject:** Technical metadata inquiry regarding Rail-VIVID sensor coordinates & GNSS/DAQ timing (`Scientific Data` DOI `10.1038/s41597-026-07555-y`)

Dear Prof. Flanigan / Mr. Ma / Prof. Bergés,

Thank you for making the Rail-VIVID multimodal benchmark openly available. While conducting a reproducibility and physical registration sensitivity study on the Class 230 dataset, we documented several physical instrumentation questions whose exact metadata are not tabulated in Table 1 or Figure 2:

1. **Exact Longitudinal Mounting Coordinates:** Could you share the exact longitudinal station distances (in meters, and sign relative to `AtoB` travel direction) between the roof Columbus P-7 Pro GNSS antenna and each of the six Silicon Designs 2012 accelerometers (`Channel 1` Front Bogie through `Channel 6` Middle Body), as well as the bogie center-to-center spacing (`~7–12 m` vs `18.36 m` vehicle length)?
2. **GNSS & DAQ Clock Alignment:** Our audit of the raw acquisition script (`Acquisition.py`) indicates blocking `2.0 s` (`4000`-sample) NI cDAQ buffer timestamps interleaved with `COM3` GNSS polling rather than hardware PPS synchronization. Was a post-processing Kalman/interpolation alignment offset applied before releasing the `2000 Hz` CSVs, and is the `500 Hz` 4th-order Butterworth post-filter single-pass causal or zero-phase (`filtfilt`)?
3. **Inspection Reference Coordinates (`Table 2`):** Were the published `Latitude`/`Longitude` coordinates of the `9` documented sites surveyed via static RTK-GNSS at the rail head, or read from a reference track pass?

We greatly appreciate any technical clarification you can share to support rigorous benchmark interpretation.

Sincerely,  
`[Research Team / Investigator Name]`
