# External Test Exposure Register (Phase J)

| Timestamp (IST) | Script & Mode | Exposure Type | Targets Read | Lock Digest (Protocol / Script) | Notes |
|---|---|---|---|---|---|
| `2026-12-14 10:53` | `inspect_onboardeu_h5.py` | Schema Dev Calibration Only | `Y617_3285050.h5` (`2` journeys), `16368240` (`0` labels) | Pre-freeze | Verified `4000 Hz`, `m/s^2`, `+9.81 m/s^2` gravity offset, `speed >= 1.5 m/s` gate need. Excluded from held-out `9`-site summary. |
| `2026-12-14 11:06` | `run_external_validation.py --mode freeze` | Pre-Execution Protocol & Model Freeze (`0` held-out targets read) | `0` of `9` held-out OnboardEU Tier-B `.h5` files (`Y617` schema-dev only) | Script `02ca14e6...`, Pickle `d834a460...` | All `45` `Arm A1` + `9` `Arm A2` RFs fitted purely on Rail-VIVID outer-train folds (`Ch4 dev AUC=0.6567`); `Y617` dev `Arm_B AUC=0.8442`. |
| `2026-12-14 12:08` | `run_external_validation.py --mode execute` | **Single Locked Held-Out Execution** (`477.76 s`) | All `9` held-out OnboardEU `.h5` files (`685` valid journeys across `9` sites + `47` stitched `Y1066` corridors) | Script `02ca14e6...`, Pickle `d834a460...` verified unchanged | Exact 1-shot execution logged in `evidence/external_validation_results.json`; zero post-execution tuning. |
