# Stage 3 — Leakage-Free Soil-Moisture Forecasting Dataset

## Scope and reproducibility

Built by `src/ml/build_forecasting_dataset.py` from
`data/raw/precision_irrigation/raw_sensor/MEASUREMENT_all.csv` using pandas
chunked reads of 100,000 rows. The raw CSV was read-only. Only actual
sensor observations are used; no observations, target values, or missing
measurements were fabricated or imputed. No model was trained.

The request says SUT000001–SUT000005, but the verified source identifiers are
**SUT00001–SUT00005** (five digits after `SUT`). The six-digit spelling does
not occur in the source. SUT00006 is excluded. Soil moisture is read from
`humidity_percentage`; the generic `value` field is not used for these probes.

The target is the nearest valid observation within **24 hours ±30 minutes**
after the feature timestamp. Target timestamps must be strictly later. To
avoid assigning the same sensor observation to multiple origins, each target
observation is assigned at most once per probe; ties are resolved by minimum
absolute time offset and then earlier target timestamp. This leaves some
origins unmatched and is reflected in the coverage counts.

## Quality decisions

- Candidate moisture range is inclusive **0–100%**. Non-finite/missing values,
  values below 0 (including −20), and values above 100 are excluded from both
  features and targets. Valid observations are never clipped or imputed.
- SUT00001 contains 2,579 exact −20 readings (2,584 negative readings total);
  exact −20 and all other negative values are excluded as invalid percentage
  readings. Their repeated plateau is reported by the source audit; no
  replacement value is created.
- Repeated identical timestamps with the same moisture value are reduced to
  one deterministic record (lowest `pk_measurement`); extra rows are counted.
  If a timestamp has conflicting moisture values, all rows at that timestamp
  are excluded as ambiguous.
- A feature origin requires three previous valid readings within the prior
  24 hours. Those three lags are not filled. Origins without sufficient recent
  history are excluded and counted.
- Zero lies within the candidate sensor range. **Zero readings are retained**
  as observations and targets, and a `current_moisture_is_zero` flag is
  included. The flag does not certify that a probe is healthy. Long zero
  plateaus are highlighted below for sensor-owner review rather than silently
  deleted.
- Rolling statistics use valid readings in the trailing six hours **up to and
  including the current feature observation**. No reading after the feature
  timestamp is used. Trend is the current-minus-previous valid value divided
  by elapsed hours.
- No pH, EC, weather, actuator, or other sensor fields are used because their
  mapping/units/availability at prediction time have not been verified.

### Per-probe source quality

| Probe | Raw rows | Missing timestamp | Identical duplicate rows removed | Conflicting duplicate groups | Rows excluded for timestamp conflict | Missing/nonfinite moisture | Raw negative readings | Raw exact −20 readings | Unique readings below 0% excluded | Unique readings above 100% excluded | Valid observations | Raw zero readings | In-range zero observations retained | Longest zero run (observations) | Longest zero run (hours) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SUT00001 | 10750 | 0 | 0 | 1 | 2 | 0 | 2584 | 2579 | 2584 | 0 | 8164 | 1 | 1 | 1 | 0.00 |
| SUT00002 | 10487 | 0 | 0 | 2 | 4 | 0 | 3 | 0 | 3 | 0 | 10480 | 1 | 1 | 1 | 0.00 |
| SUT00003 | 10110 | 0 | 0 | 1 | 2 | 0 | 3 | 0 | 3 | 167 | 9938 | 8541 | 8541 | 1390 | 238.21 |
| SUT00004 | 10936 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 2 | 154 | 10780 | 3 | 3 | 2 | 0.17 |
| SUT00005 | 12170 | 0 | 0 | 1 | 2 | 0 | 243 | 0 | 243 | 63 | 11862 | 556 | 556 | 110 | 18.68 |

Zero-run detection treats sequential zero readings as one run only when they
are adjacent in the sorted probe stream and at most 15
minutes apart. The source indicates sustained zeros on SUT00003 and SUT00005;
their validity cannot be decided from this extract alone. All in-range zeros
remain in the dataset, so the modeler must compare results with a predeclared
plateau sensitivity analysis after sensor-owner review.

- **SUT00001:** 1 zero readings; longest run 1 readings (0.00 hours), from 2025-02-10 14:00:34 to 2025-02-10 14:00:34.
- **SUT00002:** 1 zero readings; longest run 1 readings (0.00 hours), from 2025-02-10 13:58:41 to 2025-02-10 13:58:41.
- **SUT00003:** 8,541 zero readings; longest run 1,390 readings (238.21 hours), from 2025-08-21 13:51:58 to 2025-08-31 12:04:22.
- **SUT00004:** 3 zero readings; longest run 2 readings (0.17 hours), from 2025-02-10 13:58:38 to 2025-02-10 14:08:54.
- **SUT00005:** 556 zero readings; longest run 110 readings (18.68 hours), from 2025-09-19 14:51:08 to 2025-09-20 09:32:10.

### Exclusions

Range-exclusion counts are calculated after timestamp and duplicate handling;
conflicting-timestamp rows are counted separately and not double-counted as
range exclusions. Counts below are mutually distinct source-row exclusions for raw data-quality
steps, plus origin-level/sample-level exclusions for feature readiness,
matching, and temporal purging. An invalid source observation can prevent a
valid origin from finding a target; that origin is separately counted as an
invalid/ambiguous-target case.

| Exclusion reason | Count |
| --- | --- |
| Source rows with missing timestamp | 0 |
| Identical duplicate rows removed | 0 |
| Rows in conflicting duplicate timestamp groups | 10 |
| Missing/nonfinite moisture readings | 0 |
| Readings below 0% | 2835 |
| Readings above 100% | 384 |
| Valid observations lacking 3 recent prior readings | 302 |
| Origins with only invalid/ambiguous target in window | 245 |
| Origins with no valid target within ±30 minutes | 5170 |
| Origins without an unused target observation | 1245 |
| Matched train samples purged at validation boundary | 700 |
| Matched validation samples purged at test boundary | 701 |

## Features, target and leakage controls

The CSV includes metadata, features, and a label. Only these columns are
model inputs:

`soil_moisture_current_pct`, `soil_moisture_lag_1_pct`, `soil_moisture_lag_2_pct`, `soil_moisture_lag_3_pct`, `soil_moisture_rolling_6h_mean_pct`, `soil_moisture_rolling_6h_min_pct`, `soil_moisture_rolling_6h_max_pct`, `soil_moisture_trend_pct_points_per_hour`, `hours_since_previous_observation`, `time_of_day_hour`, `time_of_day_sin`, `time_of_day_cos`, `day_of_week`, `day_of_week_sin`, `day_of_week_cos`, `current_moisture_is_zero`.

The label is `target_soil_moisture_pct`. `probe_id`, timestamps, source measurement IDs,
`target_horizon_minutes`, `target_offset_from_24h_minutes`,
`target_is_zero`, and `split` are audit/split metadata, not model features.
In particular, never pass `target_timestamp`, target source ID, target-zero
flag, or any target-derived field to a model.

### Target availability after quality filtering

Matching coverage is unique valid targets divided by valid feature origins
that had the required three recent prior readings. It is measured before
chronological-boundary purging. The final sample and per-partition counts
follow purging.

| Probe | Valid origins with required recent history | Unique valid 24h targets | Post-quality matching coverage | Final samples | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SUT00001 | 8078 | 6851 | 84.81% | 6569 | 4328 | 870 | 1371 |
| SUT00002 | 10430 | 9001 | 86.30% | 8722 | 4101 | 864 | 3757 |
| SUT00003 | 9887 | 8678 | 87.77% | 8398 | 3742 | 869 | 3787 |
| SUT00004 | 10714 | 9454 | 88.24% | 9174 | 4387 | 868 | 3919 |
| SUT00005 | 11813 | 10278 | 87.01% | 9998 | 5593 | 852 | 3553 |

## Chronological partitions

Unique feature timestamps across all probes define shared chronological cut
points. The initial cut points are 70% and 85% of unique prediction timestamps.
The test boundary is moved earlier if needed so it is no later than the 80th
percentile timestamp of every probe with matched samples; this avoids a probe
being entirely absent from the temporal test set. If this moves the test
boundary earlier than 85%, the validation boundary is moved to no later than
82% of the adjusted test timestamp index, preserving a validation interval.
Rows from the same feature timestamp across probes always share one partition.
Any train sample whose target timestamp reaches the validation start, and any
validation sample whose target reaches the test start, is purged. This ensures
a target window does not cross into the next partition.

| Partition | Final sample count | Feature-time boundary |
| --- | --- | --- |
| train | 22151 | Before validation boundary |
| validation | 4323 | 2025-08-19 02:11:34 |
| test | 16387 | 2025-08-26 07:17:29 |

Validation starts at **2025-08-19 02:11:34**; test starts at
**2025-08-26 07:17:29**. Per-probe counts above are final usable
sample counts after purging. Counts are not a 70/15/15 row ratio: sampling
density is uneven, the test boundary is adjusted for per-probe representation,
and boundary purging removes additional examples. The CSV is sorted by feature
timestamp then probe.

Forecast windows within a partition can overlap because the source sensors
sample much more often than once per day. Target observations are unique, and
cross-partition target windows are purged, but the rows are not statistically
independent. The adjacent-window counts below make that dependence explicit;
future evaluation should also report a non-overlapping daily-origin sensitivity
analysis.

| Probe | Adjacent matched forecast windows that overlap in time |
| --- | --- |
| SUT00001 | 6538 |
| SUT00002 | 8709 |
| SUT00003 | 8371 |
| SUT00004 | 9150 |
| SUT00005 | 9977 |

## Generalization and remaining limitations

The time-based partitions preserve all five probes and keep equal feature
timestamps together; they evaluate future-time performance on these observed
probes, not transfer to unseen probes or farms. Per-probe counts are reported
so later model results can be inspected separately. A leave-one-probe-out
experiment should be a separate, secondary generalization test, not confused
with this chronological holdout.

Remaining limitations:

1. The 0–100 bounds are inferred from the percentage field name and are not
   backed by a supplied calibration dictionary. The repeated −20 readings,
   other out-of-range values, and long zero plateaus need sensor-owner review.
2. The dataset has no verified timezone, probe calibration, soil/field
   metadata, or installation/season description in the supplied raw tree.
3. Unique-target assignment and temporal purging reduce usable counts. The
   fixed tolerance describes an approximate horizon, not an exact 24-hour
   measurement.
4. No model has been fitted and no predictive performance is claimed.
5. This supervised target is future soil moisture, not irrigation demand or
   actual water volume.

## Artifacts

- Dataset: `data/processed/soil_moisture_forecasting.csv`
- Rebuild: `python src/ml/build_forecasting_dataset.py`
- Automated checks: `python -m unittest discover -s tests -p test_forecasting_dataset.py`
