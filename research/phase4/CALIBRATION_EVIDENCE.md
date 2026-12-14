# Sensor calibration evidence

| What is known | What must be obtained or independently checked |
| --- | --- |
| Publisher documents piezoelectric sensors, acquisition hardware and nominal capture cadence | Configuration revisions by vehicle, acquisition clock/divisor, actual time tags and event logs |
| Public MATLAB plots use both g and m/s² labels, including cross-use within an example | Per-channel traceable conversion, gain, sign, units, orientation, saturation and effective analog passband |
| Phase III preserves vehicle-dependent mount mappings | Sensor swaps, mounting dates, recording configuration and lab/field calibration trace |
| GPS serials provide a duration and exported coordinates | UTC definition, synchronization, sensor lever arms, track direction, historical geometry and independently measured speed |

Amplitude range alone cannot identify scale, mounting or physical units. Report native waveform magnitudes as native units. Within-vehicle ranks and dimensionless feature sensitivity are viable. Between-vehicle amplitude equivalence and 24–34 mm inference remain **`BLOCKED_DATA`**. The CITEF track records have a separate documented axle-box and alignment lineage. [Timebase audit](SENSOR_TIMEBASE_AUDIT.md) · [Publisher descriptor](https://doi.org/10.1038/s41597-019-0148-9) · [CITEF report](../phase2/CITEF_WAVELENGTH_RESULTS.md)
