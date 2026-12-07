# Soil-Moisture Model Training Preparation

## Status

The dedicated forecasting trainer has now been run on the prepared splits.
The forecasting data is structurally usable, but the prior
[readiness audit](./ml_readiness_audit.md) concluded **NOT READY FOR MODEL
TRAINING** until the sensor units/calibration and long zero plateaus are
confirmed. The run requested after that audit does not resolve those
unaddressed scientific data-validity concerns; metrics below describe this
dataset only.

## Dataset and split paths

The prepared dataset is one CSV with a `split` column; there are no separate
train, validation, and test CSV files:

- Dataset: `data/processed/soil_moisture_forecasting.csv`
- Train rows: `split == "train"` — 22,151 rows
- Validation rows: `split == "validation"` — 4,323 rows
- Test rows: `split == "test"` — 16,387 rows

The CSV has 42,861 rows and 26 columns. All five probes occur in all three
partitions. For per-probe partition counts and exact boundaries, see the
dataset audit report at `data/analysis/forecasting_dataset_report.md`.

## Model input and target schema

Use only these 16 input features:

1. `soil_moisture_current_pct`
2. `soil_moisture_lag_1_pct`
3. `soil_moisture_lag_2_pct`
4. `soil_moisture_lag_3_pct`
5. `soil_moisture_rolling_6h_mean_pct`
6. `soil_moisture_rolling_6h_min_pct`
7. `soil_moisture_rolling_6h_max_pct`
8. `soil_moisture_trend_pct_points_per_hour`
9. `hours_since_previous_observation`
10. `time_of_day_hour`
11. `time_of_day_sin`
12. `time_of_day_cos`
13. `day_of_week`
14. `day_of_week_sin`
15. `day_of_week_cos`
16. `current_moisture_is_zero`

Target: **`target_soil_moisture_pct`**.

The target is a real sensor observation from the same probe, selected 23.5–24.5
hours after `feature_timestamp`. The verified target intervals are 1,410.017
to 1,470 minutes, and all target timestamps are strictly later than feature
timestamps. Each target measurement is assigned at most once per probe.

Do not pass metadata columns such as `target_timestamp`, `target_measurement_id`,
`target_horizon_minutes`, `target_offset_from_24h_minutes`, `target_is_zero`,
`probe_id`, source IDs, or `split` as model inputs. Select the input and target
columns explicitly rather than passing all CSV columns.

## Data checks

- Missing values: **0** in all 26 columns.
- Infinite numeric values: **0**.
- Soil-moisture inputs and target: all within the construction range 0–100.
- Target horizon: all within the required ±30-minute tolerance.
- Duplicate `(probe_id, target_timestamp)` assignments: **0**.
- All equal feature timestamps remain in a single partition.
- Existing split boundaries are chronological and target-crossing rows were
  purged by the dataset builder.

These are structural and leakage checks, not confirmation of probe calibration
or physical units. Long zero plateaus, especially SUT00003, remain a scientific
data-quality limitation.

## Recommended experiment

- **Primary model:** `RandomForestRegressor`, starting with a modest,
  reproducible configuration (for example `n_estimators=200`,
  `random_state=42`, `n_jobs=1`).
- **Baseline:** persistence forecast, `prediction = soil_moisture_current_pct`.
  This directly tests whether the forest improves on carrying the latest
  observation forward by approximately one day. Report metrics separately for
  each probe as well as pooled metrics.
- Keep the prepared chronological train/validation/test assignment. Use
  validation only for model/configuration decisions and evaluate the test set
  once after decisions are fixed. Include a non-overlapping-origin sensitivity
  analysis because the approximately 10-minute observations create heavily
  overlapping 24-hour forecast windows.
- Report MAE, RMSE, and R² in sensor percentage-point units. Do not describe
  these as validated field performance while unit/calibration and zero-run
  semantics remain unverified.

## Training module and command

The dedicated training entry point is `src/train_forecasting_model.py`.
It reads the stored `split` column, fits the Random Forest on train only,
selects between Random Forest and persistence using validation MAE, then
evaluates both candidates on the untouched test split. It refuses to overwrite
existing artifacts. The existing `src/ml_model.py` remains for the different
irrigation-demand schema and is not used.

Run from the repository root:

```powershell
python src/train_forecasting_model.py
```

Artifacts:

- Model and feature metadata: `models/soil_moisture_forecaster.joblib`
- Validation/test metrics and run metadata: `models/evaluation_results.json`

Actual test metrics from this run:

| Candidate | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 4.178 | 9.089 | 0.880 |
| Persistence | 1.165 | 3.806 | 0.979 |

Validation selected the persistence baseline (validation MAE 1.727 versus
Random Forest MAE 1.912). The Random Forest model is saved and its results are
reported for comparison, but the selected predictor in the artifact is
persistence. These figures are not validated field performance; sensor
calibration, units, zero plateaus, and overlapping target windows remain
limitations.

The existing dataset-generation command remains:

```powershell
python src/ml/build_forecasting_dataset.py
```

It rebuilds data and is not a training command.
