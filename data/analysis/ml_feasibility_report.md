# ML Feasibility Assessment — Raw Precision-Irrigation Data

## Executive recommendation

**Best candidate, conditional on data-quality review: 24-hour soil-moisture
forecasting on SUT00001–SUT00005, with 30-minute and 1-hour horizons as
secondary experiments.** This has a direct sensor-measured continuous target,
and the observed native samples yield many candidate targets under the
specified tolerance. A ±30-minute window means the target is near 24 hours,
not exactly 24 hours; freeze that definition before modeling. Do not begin
implementation until node calibration, invalid readings, timestamp/timezone,
and target-matching rules are reviewed. SUT00006 is too sparse for the same
initial pooled evaluation.

There is not enough verified metadata to claim broad agricultural
generalization or a validated one-to-one SUT/AIRR sector mapping.

## A. Soil-moisture forecasting

- **Potential features:** past native soil-moisture readings and lags;
  optionally same-node pH/EC after validity filtering; air temperature and
  relative humidity where timestamps and units are verified; past-only
  actuator state only after mapping and provenance are verified.
- **Target:** the native `humidity_percentage` of the same SUT node at
  `t + 30m`, `t + 1h`, or `t + 24h`, with a predeclared tolerance. Require an
  actual later sensor observation (prefer a verified raw observation), never
  copy the current value forward as the target.
- **Target construction:** order readings per node; for each origin choose the
  nearest future native observation within a declared horizon tolerance;
  document unmatched origins and do not interpolate across long gaps. A
  fixed-grid target is an alternative only with explicit missing-data policy.
- **Leakage:** future sensor values, centered rolling statistics, future
  actuator events, or minute-stream carried-forward values used as labels
  contaminate the experiment. Fit imputers/scalers on training data only.
- **Limitations:** moisture probes contain negative and over-range values
  (including repeated −20 on SUT00001 and extreme readings on other nodes);
  missing periods are irregular; units/calibration documentation is absent;
  the six probe IDs are not independent farms, and site/season provenance is
  not documented in the supplied tree. The exact eligible target counts are
  in the horizon table above.
- **Feasibility:** supervised regression is genuinely possible for SUT00001–
  SUT00005 if targets pass raw-value QC. Target availability is high under
  the exploratory matching windows, but adjacent origins overlap heavily;
  report effective time coverage and purge the horizon across split
  boundaries. Start per-probe with a persistence baseline; do not pool blindly.

## B. Future irrigation-valve activation

- **Potential features:** only information available at prediction time:
  recent sensor history, past valve state, time-of-day/calendar features, and
  verified past weather.
- **Target:** binary valve state at a stated future time (e.g. ON at `t+30m`),
  or a separate event-within-horizon target. Construct from ordered
  `AIRR` state records and use the latest state at/before the target time;
  distinguish unknown gaps and non-raw/inferred records.
- **Leakage:** using a state transition at or after the target time as a
  feature; aligning a future valve event to an earlier sensor row; random
  splitting adjacent minute samples; or allowing the same timestamp/irrigation
  episode across train and test.
- **Limitations:** `is_raw` provenance is not documented in this extraction;
  non-raw-flagged state changes must be investigated. The state stream has
  unknown gaps and no explicit probe-to-valve mapping. Row-count imbalance is
  not time-duration class balance. Validate target prevalence by valve and
  time after defining an acceptable state timeline.
- **Feasibility:** technically constructible from actuator timestamps, but
  **not ready for sensor-driven supervised learning** until mappings and
  label trust are verified. A valve-only temporal baseline could be studied
  separately, with the same label provenance caveat.

## C. Irrigation water-volume estimation

- **Potential features:** verified past sensor conditions, past valve state,
  and irrigation plan information available before the event.
- **Possible target:** integrate ON duration over a future interval and
  multiply by a device-specific flow rate, or use independent flow-meter
  totals if such a source is supplied.
- **Leakage:** future valve states/durations are the target itself; using
  future duration as an input leaks the answer. When target volume is computed
  as duration × nominal flow, a model may only approximate that formula.
- **Limitations:** current raw data includes nominal flow metadata, not
  measured flow totals. Actual hydraulic delivery can differ from nominal
  rates, and valve-state provenance/gaps require resolution. Fertigation
  channels and field valves must not be conflated.
- **Feasibility:** **not scientifically defensible as actual-volume regression**
  without independent metered volume labels. A formula-derived nominal-volume
  proxy can be an engineering calculation, not evidence that ML predicts real
  water delivery.

## Model and evaluation plan (no training performed)

1. Establish probe/valve mapping, sensor calibration/ranges, timezone, and
   actuator `is_raw` semantics with authoritative metadata.
2. Freeze a target definition and horizon; build only rows with valid observed
   targets and prediction-time-only features. Keep an audit trail for excluded
   values and gaps; no fabricated/imputed targets.
3. Use a chronological holdout shared across all nodes. For the selected
   horizon, purge at least that horizon at the split boundary so labels do not
   overlap across train/test. Use rolling-origin validation within training;
   never random-split adjacent time samples.
4. Report per-node/sector metrics and an aggregate with clearly stated
   weighting. A leave-one-node-out test may probe transfer, but six probes
   cannot establish generalization to other farms.
5. Compare a persistence baseline, **Decision Tree Regressor**, and
   **Random Forest Regressor**. Tune/select only inside chronological
   training folds. Regression metrics: **MAE**, **RMSE**, and **R²**, with
   MAE/RMSE in sensor percentage-point units and R² allowed to be negative.
6. If valve activation becomes viable, use chronological splits and report
   **Precision, Recall, F1, and PR-AUC**; set thresholds using validation data,
   report per-valve and prevalence, and compare against a no-skill/majority
   baseline. Do not report accuracy alone for imbalanced labels.

## Decision

Proceed first with data-quality resolution and, after approval, a **24-hour
soil-moisture forecast using a clearly stated ±30-minute target window** for
the five better-covered probes. Evaluate 30-minute/1-hour horizons separately.
Keep the existing fuzzy engine as an independent decision-support baseline;
do not reinterpret future soil moisture as irrigation demand. Valve activation
is a potential later classification task, contingent on verified mapping and
provenance. Defer ML water-volume estimation until measured flow labels exist.

No model was trained, no result metrics are claimed, and no original data was
modified.
