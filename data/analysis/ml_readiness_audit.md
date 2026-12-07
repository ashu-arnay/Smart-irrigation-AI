# Stage 3.5 — Final Dataset and Leakage Audit

Audit date: 2026-12-07

This is an audit-only report. No model was trained. No original CSV, existing
forecasting dataset, dashboard, fuzzy logic code, or source data was modified.

## Final verdict: NOT READY FOR MODEL TRAINING

The target construction and chronological partition implementation are
leakage-safe, and the CSV is reproducible. However, two unresolved scientific
validation issues prevent approval:

1. The raw export does not contain a unit or data dictionary, so
   `humidity_percentage` being genuine soil moisture is inferred rather than
   verified.
2. SUT00003 has an extreme sustained-zero pattern: 8,541 of 10,110 source
   observations are zero, with 22 separate runs and a longest run lasting
   238.207 hours. SUT00005 also has repeated short-to-medium zero plateaus.

Model training should stop until the sensor owner/provider confirms the probe
semantics, units, calibration, and whether these zero plateaus represent real
soil conditions or sensor/error-state readings.

## 1. Sensor identity and target semantics

The original `MEASUREMENT_all.csv` and `MEASUREMENT_sut.csv` both contain:

- SUT00001: 10,750 raw rows
- SUT00002: 10,487 raw rows
- SUT00003: 10,110 raw rows
- SUT00004: 10,936 raw rows
- SUT00005: 12,170 raw rows
- SUT00006: 819 raw rows

No `SUT000001`, `SUT000002`, `SUT000003`, `SUT000004`, or `SUT000005` IDs exist
in either original CSV. The Stage 3 dataset correctly uses five-digit IDs
`SUT00001`–`SUT00005`; the extra-zero spelling was a naming discrepancy in the
plan, not a source identifier.

All 55,272 rows in the combined SUT stream report `humidity_percentage`.
`unit_of_measure` is missing for all SUT rows in both source files. There is no
data dictionary or README in the supplied raw tree. Therefore:

- `humidity_percentage` is the only available column for constructing the
  current and future soil-moisture variables.
- The column name and the existing node-prefix convention justify an
  operational interpretation as soil moisture percentage.
- They do not independently prove calibration, units, sensor suitability, or
  physical meaning. That requires provider/sensor documentation.
- The generic `value` field is not used for SUT probes.
- All five selected probes use the same source field and schema, but the audit
  cannot confirm that their calibration or physical response are consistent.

The target is `humidity_percentage` at the nearest valid observation between
23.5 and 24.5 hours after the feature timestamp. It is never forward-filled
or constructed from a synthetic label.

## 2. Zero-reading investigation

The audit treats a run as consecutive sorted zero observations where adjacent
readings are no more than 15 minutes apart.

### SUT00003

- Raw zero observations: 8,541 of 10,110 (84.48%).
- Zero runs: 22.
- Longest run:
  - Start: 2025-08-21 13:51:58
  - End: 2025-08-31 12:04:22
  - Duration: 238.207 hours
  - Observations: 1,390
  - Median sampling interval: approximately 10.28 minutes
- Other run durations include 134.104, 119.869, 118.447, 114.566, and 108.376
  hours.
- The readings remain exact repeated zeros.
- For the longest run, the surrounding five-record windows in the source stream
  are also zero, so this plateau is not caused by a single isolated reading.
- One July run changes from high values of 89, 86, 68, 77 and 85 immediately
  before the run to repeated zeros, followed by zeros. This step-like transition
  can be a genuine saturation response or a sensor fault; the data alone cannot
  distinguish between them.

The exported targets contain 7,866 SUT00003 zero targets (93.67% of the probe's
42,861-dataset contribution). Thus SUT00003 can strongly influence
classification-like behavior and distributional results despite the dataset
being a regression target.

### SUT00005

- Raw zero observations: 556 of 12,170 (4.57%).
- Zero runs: 22.
- Longest run:
  - Start: 2025-09-19 14:51:08
  - End: 2025-09-20 09:32:10
  - Duration: 18.684 hours
  - Observations: 110
  - Median sampling interval: approximately 10.28 minutes
- Other notable runs range from 2.568 to 13.222 hours.
- The longest run begins after readings around 1 and remains zero, with nearby
  measurements also dropping into negative values, zero, and small positive
  values around the plateau period.
- SUT00005 also has 243 negative readings and 63 readings above 100.

Zero readings are retained as in-range observations and targets. They are
flagged by `current_moisture_is_zero` and `target_is_zero`. The audit does not
silently remove legitimate zeros and does not label any plateau as validated
bad data.

## 3. Temporal leakage audit

### Feature generation

The implementation in `src/ml/build_forecasting_dataset.py` is consistent with
past-only feature construction:

- `_make_feature_candidates` sorts observations by probe timestamp.
- `soil_moisture_lag_1_pct` is the index immediately before the origin.
- Lag 2 and lag 3 are the second and third prior observations.
- The six-hour rolling window starts at `origin - 6 hours` and ends at the
  origin, using `values[window_start:index + 1]`.
- The trend uses current minus immediately previous valid value divided by
  elapsed time. Both values are at or before the origin.
- Time of day and day of week are derived from the origin timestamp.
- `hours_since_previous_observation` uses the immediately previous timestamp.
- Candidate features require three prior valid readings within the previous
  24 hours.
- No pH, EC, weather, actuator, target, or future sensor feature is included.

The rolling data includes the current feature observation. This is not forward
leakage because the current observation is known at prediction time.

### Target matching

- The target search begins at origin + 23.5 hours and ends at origin + 24.5
  hours.
- The minimum and maximum observed target offsets are 1410.017 and 1470.000
  minutes, exactly the ±30-minute window.
- The target index must be strictly later than the origin timestamp.
- An independent audit found zero feature observations occurring at or after
  their target timestamps.
- Each target timestamp is assigned at most once per probe. No target
  observation is assigned twice by the export.
- Duplicate target assignment is prevented by an in-memory assigned-index set.

### Partition boundaries

The shared chronological boundaries are:

- Validation start: 2025-08-19 02:11:34
- Test start: 2025-08-26 07:17:29

The implementation:

- Places all probes with the same feature timestamp in the same partition.
- Purges every train row whose target reaches the validation boundary.
- Purges every validation row whose target reaches the test boundary.
- The post-purge audit found zero cross-boundary target violations.

This prevents target windows that overlap a later partition, but it does not
make adjacent forecast origins independent.

### Overlapping-window risk

The source probes are sampled roughly every 10 minutes, while the target horizon
is 24 hours. Consecutive feature windows therefore overlap heavily. The export
contains:

- SUT00001: 6,538 adjacent-window overlaps
- SUT00002: 8,709
- SUT00003: 8,371
- SUT00004: 9,150
- SUT00005: 9,977

A non-overlapping feasibility calculation that greedily selects feature origins
at least 24 hours apart found:

| Probe | Export rows | Greedy non-overlapping origins | Approx. share |
|---|---:|---:|---:|
| SUT00001 | 6,569 | 129 | 1.96% |
| SUT00002 | 8,722 | 167 | 1.91% |
| SUT00003 | 8,398 | 168 | 2.00% |
| SUT00004 | 9,174 | 161 | 1.75% |
| SUT00005 | 9,998 | 170 | 1.70% |

By partition, the approximate non-overlapping counts are 634 train origins,
35 validation origins, and 126 test origins. These counts demonstrate that
random row validation would overstate independent coverage. They are not model
performance estimates.

For future model experiments, a robust recommendation is a chronological
holdout plus one-origin-per-day or greater-than-24-hour-origin thinning.
The 24-hour target horizon means feature origins separated by at least 24 hours
do not overlap the same target interval. Non-overlapping probes and partition
boundaries must still be checked together.

## 4. Probe-wise validation

Final per-probe statistics:

| Probe | Final samples | Train | Validation | Test | Dataset share | Target mean | Target std | Target availability before split |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SUT00001 | 6,569 | 4,328 | 870 | 1,371 | 15.326% | 27.68 | 13.75 | 84.81% |
| SUT00002 | 8,722 | 4,101 | 864 | 3,757 | 20.350% | 20.76 | 10.04 | 86.30% |
| SUT00003 | 8,398 | 3,742 | 869 | 3,787 | 19.594% | 4.76 | 18.92 | 87.77% |
| SUT00004 | 9,174 | 4,387 | 868 | 3,919 | 21.404% | 73.38 | 11.20 | 88.24% |
| SUT00005 | 9,998 | 5,593 | 852 | 3,553 | 23.327% | 53.11 | 30.90 | 87.01% |

All five probes appear in all three partitions, so probe-specific test metrics
are structurally possible. SUT00005 is the largest contributor at 23.327%;
SUT00001 is the smallest at 15.326%. No probe is overwhelmingly dominant, but
pooling all probes could allow probe identity and local sensor behavior to
dominate pooled feature relationships.

SUT00003 has 93.67% zero targets and can make probe-specific MAE, calibration,
and per-probe error distributions misleading unless sensor health is resolved.
SUT00005 also has substantial negative/suspicious readings and 527 zero targets
(5.27% of that probe's export rows).

Future validation should report:

- Pooled chronological test metrics.
- Per-probe MAE, RMSE and R².
- Per-probe residual distributions and target prevalence.
- A sensitivity run excluding SUT00003 if the zeros are confirmed invalid.
- A leave-one-probe-out result if transfer between these specific probes is
  scientifically meaningful, with the caveat that only five installed probes
  cannot demonstrate farm-to-farm generalization.

## 5. Reproducibility audit

A temporary rebuild used `build_forecasting_dataset()` and
`write_dataset_artifacts()` in a fresh `tempfile.TemporaryDirectory`.

Results:

- Rebuilt shape: 42,861 rows × 26 columns.
- Existing shape: 42,861 rows × 26 columns.
- Rebuilt and existing schemas match.
- `pandas.testing.assert_frame_equal` passed with floating-point tolerance.
- Temporary and existing CSV byte sizes both match at 12,034,539 bytes.
- Target matching, duplicate-target checks, feature completeness, and partition
  checks passed.
- The temporary rebuild was byte-comparable to the existing dataset.
- Running the builder repeatedly produced identical final CSV/report hashes.

Existing artifact SHA-256 values:

- `data/processed/soil_moisture_forecasting.csv`:
  `2D6A890257536D211A1A32099CCA4D83CAD6FA08282107E86944156ADB7C1E45`
- `data/analysis/forecasting_dataset_report.md`:
  `427C3AB3E2D0254E78099DDC6D0CA4AE7076237C16A37A72FA406C4DD396C766`

The dataset was rebuilt in memory and only written to a temporary location
during the reproducibility comparison. No existing artifact was rewritten
during the audit.

## 6. Tests and commands

Relevant test command:

```powershell
python -m unittest discover -s tests -p test_forecasting_dataset.py
```

Result: **8 Stage 3 dataset tests passed**.

Additional checks included direct original-CSV identity scans, zero-run
investigation, target/timestamp invariants, partition cross-boundary checks,
probe-dominance calculations, temporary rebuilding, frame comparison, SHA-256
hash collection, and non-overlapping-origin feasibility counts.

No model training command was run.

## Remaining gating actions before model approval

1. Obtain or verify a data dictionary and confirmed unit/calibration for
   `humidity_percentage`.
2. Confirm whether SUT00003's repeated zero plateaus are genuine soil readings,
   sensor saturations, or placeholder/error states.
3. Confirm whether SUT00005's negative readings and repeated zero plateaus are
   sensor faults or calibration artifacts.
4. Explicitly approve whether SUT00003/SUT00005 suspicious readings should be
   retained, excluded, or sensitivity-tested in a future correction stage.
5. If training is approved, use a chronological split and report
   non-overlapping-origin sensitivity metrics in addition to pooled row metrics.

Because these issues affect target validity rather than a simple code syntax or
schema problem, the current evidence supports **NOT READY FOR MODEL TRAINING**.
