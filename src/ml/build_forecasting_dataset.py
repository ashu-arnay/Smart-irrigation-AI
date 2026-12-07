"""Build a leakage-aware soil-moisture forecasting dataset from raw readings.

Run from the repository root with:
    python src/ml/build_forecasting_dataset.py

The script reads the original sensor CSV and writes only to data/processed and
data/analysis. It does not impute observations or train a model.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = (
    ROOT
    / "data"
    / "raw"
    / "precision_irrigation"
    / "raw_sensor"
    / "MEASUREMENT_all.csv"
)
PROCESSED_FILE = ROOT / "data" / "processed" / "soil_moisture_forecasting.csv"
REPORT_FILE = ROOT / "data" / "analysis" / "forecasting_dataset_report.md"

# The source uses five digits after "SUT"; SUT000001 is not an observed ID.
PROBE_IDS = tuple("SUT{:05d}".format(number) for number in range(1, 6))
VALUE_MIN = 0.0
VALUE_MAX = 100.0
HORIZON_MINUTES = 24 * 60
TARGET_TOLERANCE_MINUTES = 30
MAX_LAG_AGE_HOURS = 24.0
ROLLING_WINDOW_HOURS = 6.0
MIN_PREVIOUS_READINGS = 3
MAX_ZERO_RUN_GAP_MINUTES = 15
CHUNK_SIZE = 100_000
NS_PER_MINUTE = 60_000_000_000

FEATURE_COLUMNS = (
    "soil_moisture_current_pct",
    "soil_moisture_lag_1_pct",
    "soil_moisture_lag_2_pct",
    "soil_moisture_lag_3_pct",
    "soil_moisture_rolling_6h_mean_pct",
    "soil_moisture_rolling_6h_min_pct",
    "soil_moisture_rolling_6h_max_pct",
    "soil_moisture_trend_pct_points_per_hour",
    "hours_since_previous_observation",
    "time_of_day_hour",
    "time_of_day_sin",
    "time_of_day_cos",
    "day_of_week",
    "day_of_week_sin",
    "day_of_week_cos",
    "current_moisture_is_zero",
)
TARGET_COLUMN = "target_soil_moisture_pct"


@dataclass
class DatasetBuildResult:
    """In-memory result and audit details from one reproducible build."""

    dataset: pd.DataFrame
    sensor_quality: list[dict[str, Any]]
    exclusion_totals: Counter[str]
    split_summary: dict[str, Any]
    report: str


def _read_candidate_rows(source_path: Path) -> pd.DataFrame:
    required = {
        "pk_measurement",
        "humidity_percentage",
        "measurement_date",
        "fk_iot_node",
    }
    columns = set(pd.read_csv(source_path, nrows=0).columns)
    missing = required - columns
    if missing:
        raise ValueError(
            "Raw sensor CSV is missing required columns: {}".format(
                ", ".join(sorted(missing))
            )
        )

    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        source_path,
        usecols=sorted(required),
        chunksize=CHUNK_SIZE,
        dtype={"fk_iot_node": str, "pk_measurement": str},
    ):
        selected = chunk[chunk["fk_iot_node"].isin(PROBE_IDS)].copy()
        if selected.empty:
            continue
        selected["measurement_timestamp"] = pd.to_datetime(
            selected["measurement_date"], errors="coerce"
        )
        selected["moisture_pct"] = pd.to_numeric(
            selected["humidity_percentage"], errors="coerce"
        )
        parts.append(
            selected[
                [
                    "fk_iot_node",
                    "pk_measurement",
                    "measurement_timestamp",
                    "moisture_pct",
                ]
            ]
        )
    if not parts:
        raise ValueError(
            "No candidate probe rows found. Expected one or more of: {}".format(
                ", ".join(PROBE_IDS)
            )
        )
    return pd.concat(parts, ignore_index=True)


def _zero_run_summary(frame: pd.DataFrame) -> dict[str, Any]:
    zero_rows = frame[
        frame["measurement_timestamp"].notna()
        & frame["moisture_pct"].eq(0)
    ].sort_values(["measurement_timestamp", "pk_measurement"], kind="stable")
    if zero_rows.empty:
        return {
            "raw_zero_count": int(frame["moisture_pct"].eq(0).sum()),
            "zero_runs": 0,
            "longest_zero_run_observations": 0,
            "longest_zero_run_start": None,
            "longest_zero_run_end": None,
            "longest_zero_run_hours": 0.0,
        }

    all_times = frame.sort_values(
        ["measurement_timestamp", "pk_measurement"], kind="stable"
    )["measurement_timestamp"].to_numpy(dtype="datetime64[ns]")
    all_values = frame.sort_values(
        ["measurement_timestamp", "pk_measurement"], kind="stable"
    )["moisture_pct"].to_numpy(dtype=float)

    runs: list[list[int]] = []
    for index, value in enumerate(all_values):
        if value != 0 or np.isnat(all_times[index]):
            continue
        if not runs:
            runs.append([index])
            continue
        previous = runs[-1][-1]
        gap_minutes = (all_times[index] - all_times[previous]) / np.timedelta64(1, "m")
        if (
            index == previous + 1
            and gap_minutes <= MAX_ZERO_RUN_GAP_MINUTES
        ):
            runs[-1].append(index)
        else:
            runs.append([index])

    longest = max(runs, key=len)
    start = pd.Timestamp(all_times[longest[0]])
    end = pd.Timestamp(all_times[longest[-1]])
    return {
        "raw_zero_count": int(frame["moisture_pct"].eq(0).sum()),
        "zero_runs": len(runs),
        "longest_zero_run_observations": len(longest),
        "longest_zero_run_start": start,
        "longest_zero_run_end": end,
        "longest_zero_run_hours": float((end - start).total_seconds() / 3600),
    }


def _deduplicate_observations(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray]:
    timestamp_missing = int(frame["measurement_timestamp"].isna().sum())
    timestamped = frame[frame["measurement_timestamp"].notna()].copy()
    duplicate_rows = timestamped[
        timestamped.duplicated("measurement_timestamp", keep=False)
    ]

    keep_indices: list[int] = []
    conflict_times: list[pd.Timestamp] = []
    same_value_rows_removed = 0
    conflict_rows_excluded = 0
    duplicate_groups = duplicate_rows.groupby("measurement_timestamp", sort=True)
    duplicate_indices = set(duplicate_rows.index)

    for timestamp, group in duplicate_groups:
        values = group["moisture_pct"]
        if values.nunique(dropna=False) == 1:
            chosen = group.sort_values("pk_measurement", kind="stable").index[0]
            keep_indices.append(int(chosen))
            same_value_rows_removed += len(group) - 1
        else:
            conflict_times.append(pd.Timestamp(timestamp))
            conflict_rows_excluded += len(group)

    nonduplicate_indices = [
        int(index) for index in timestamped.index if index not in duplicate_indices
    ]
    keep_indices.extend(nonduplicate_indices)
    deduplicated = timestamped.loc[keep_indices].copy()

    excluded = {
        "missing_timestamp_rows": timestamp_missing,
        "identical_duplicate_rows_removed": same_value_rows_removed,
        "conflicting_duplicate_timestamp_groups": len(conflict_times),
        "conflicting_duplicate_rows_excluded": conflict_rows_excluded,
    }
    invalid_target_times = deduplicated.loc[
        ~np.isfinite(deduplicated["moisture_pct"])
        | (deduplicated["moisture_pct"] < VALUE_MIN)
        | (deduplicated["moisture_pct"] > VALUE_MAX),
        "measurement_timestamp",
    ].to_numpy(dtype="datetime64[ns]")
    if conflict_times:
        invalid_target_times = np.concatenate(
            [
                invalid_target_times,
                np.asarray(conflict_times, dtype="datetime64[ns]"),
            ]
        )
    invalid_target_times = np.unique(invalid_target_times)
    return deduplicated, excluded, invalid_target_times


def _make_feature_candidates(
    observations: pd.DataFrame,
) -> tuple[list[dict[str, Any]], int]:
    ordered = observations.sort_values(
        ["measurement_timestamp", "pk_measurement"], kind="stable"
    ).reset_index(drop=True)
    times = ordered["measurement_timestamp"].to_numpy(dtype="datetime64[ns]")
    times_ns = times.astype("int64")
    values = ordered["moisture_pct"].to_numpy(dtype=float)
    source_ids = ordered["pk_measurement"].astype(str).to_numpy()
    max_lag_age_ns = int(MAX_LAG_AGE_HOURS * 60 * 60 * 1_000_000_000)
    rolling_window_ns = int(ROLLING_WINDOW_HOURS * 60 * 60 * 1_000_000_000)
    candidates: list[dict[str, Any]] = []
    insufficient_history = 0

    for index, current_time_ns in enumerate(times_ns):
        if (
            index < MIN_PREVIOUS_READINGS
            or current_time_ns - times_ns[index - MIN_PREVIOUS_READINGS]
            > max_lag_age_ns
        ):
            insufficient_history += 1
            continue

        previous_values = values[index - MIN_PREVIOUS_READINGS : index][::-1]
        previous_time_ns = times_ns[index - 1]
        elapsed_hours = (current_time_ns - previous_time_ns) / 3_600_000_000_000
        window_start = np.searchsorted(
            times_ns, current_time_ns - rolling_window_ns, side="left"
        )
        rolling_values = values[window_start : index + 1]
        stamp = pd.Timestamp(times[index])
        hour = (
            stamp.hour
            + stamp.minute / 60
            + stamp.second / 3600
            + stamp.microsecond / 3_600_000_000
        )
        weekday = stamp.dayofweek
        candidates.append(
            {
                "feature_timestamp": stamp,
                "feature_measurement_id": source_ids[index],
                "soil_moisture_current_pct": values[index],
                "soil_moisture_lag_1_pct": previous_values[0],
                "soil_moisture_lag_2_pct": previous_values[1],
                "soil_moisture_lag_3_pct": previous_values[2],
                "soil_moisture_rolling_6h_mean_pct": float(
                    np.mean(rolling_values)
                ),
                "soil_moisture_rolling_6h_min_pct": float(
                    np.min(rolling_values)
                ),
                "soil_moisture_rolling_6h_max_pct": float(
                    np.max(rolling_values)
                ),
                "soil_moisture_trend_pct_points_per_hour": float(
                    (values[index] - values[index - 1]) / elapsed_hours
                ),
                "hours_since_previous_observation": float(elapsed_hours),
                "time_of_day_hour": float(hour),
                "time_of_day_sin": float(
                    np.sin(2 * np.pi * hour / 24)
                ),
                "time_of_day_cos": float(
                    np.cos(2 * np.pi * hour / 24)
                ),
                "day_of_week": int(weekday),
                "day_of_week_sin": float(
                    np.sin(2 * np.pi * weekday / 7)
                ),
                "day_of_week_cos": float(
                    np.cos(2 * np.pi * weekday / 7)
                ),
                "current_moisture_is_zero": bool(values[index] == 0),
            }
        )
    return candidates, insufficient_history


def _match_targets(
    candidates: list[dict[str, Any]],
    valid_observations: pd.DataFrame,
    invalid_target_times: np.ndarray,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    ordered = valid_observations.sort_values(
        ["measurement_timestamp", "pk_measurement"], kind="stable"
    ).reset_index(drop=True)
    target_times = ordered["measurement_timestamp"].to_numpy(
        dtype="datetime64[ns]"
    )
    target_times_ns = target_times.astype("int64")
    target_values = ordered["moisture_pct"].to_numpy(dtype=float)
    target_ids = ordered["pk_measurement"].astype(str).to_numpy()
    invalid_times_ns = invalid_target_times.astype("datetime64[ns]").astype("int64")
    horizon_ns = HORIZON_MINUTES * NS_PER_MINUTE
    tolerance_ns = TARGET_TOLERANCE_MINUTES * NS_PER_MINUTE
    assigned_target_indices: set[int] = set()
    matched: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()

    for candidate in candidates:
        origin = candidate["feature_timestamp"]
        origin_ns = origin.value
        lower = origin_ns + horizon_ns - tolerance_ns
        upper = origin_ns + horizon_ns + tolerance_ns
        first = int(np.searchsorted(target_times_ns, lower, side="left"))
        last = int(np.searchsorted(target_times_ns, upper, side="right"))
        available = [
            index
            for index in range(first, last)
            if index not in assigned_target_indices
            and target_times_ns[index] > origin_ns
        ]
        if not available:
            if first < last:
                exclusions["target_candidates_already_assigned"] += 1
            else:
                invalid_first = int(
                    np.searchsorted(invalid_times_ns, lower, side="left")
                )
                invalid_last = int(
                    np.searchsorted(invalid_times_ns, upper, side="right")
                )
                if invalid_first < invalid_last:
                    exclusions["only_invalid_or_ambiguous_target_in_window"] += 1
                else:
                    exclusions["no_valid_target_within_tolerance"] += 1
            continue

        chosen = min(
            available,
            key=lambda index: (
                abs(target_times_ns[index] - (origin_ns + horizon_ns)),
                target_times_ns[index],
            ),
        )
        target_time = pd.Timestamp(target_times[chosen])
        actual_horizon = (target_times_ns[chosen] - origin_ns) / NS_PER_MINUTE
        row = dict(candidate)
        row.update(
            {
                "target_timestamp": target_time,
                "target_horizon_minutes": float(actual_horizon),
                "target_offset_from_24h_minutes": float(
                    actual_horizon - HORIZON_MINUTES
                ),
                "target_measurement_id": target_ids[chosen],
                TARGET_COLUMN: float(target_values[chosen]),
                "target_is_zero": bool(target_values[chosen] == 0),
            }
        )
        matched.append(row)
        assigned_target_indices.add(chosen)
    return matched, exclusions


def _assign_chronological_splits(
    dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any], Counter[str]]:
    if dataset.empty:
        raise ValueError(
            "No valid future target pairs remain after data-quality filtering."
        )
    unique_times = np.sort(dataset["feature_timestamp"].unique())
    if len(unique_times) < 3:
        raise ValueError(
            "At least three distinct prediction timestamps are required for "
            "chronological train/validation/test partitions."
        )
    nominal_validation_index = int(np.floor(len(unique_times) * 0.70))
    nominal_test_index = int(np.floor(len(unique_times) * 0.85))
    per_probe_test_indices = []
    for probe in PROBE_IDS:
        probe_times = np.sort(
            dataset.loc[
                dataset["probe_id"] == probe, "feature_timestamp"
            ].unique()
        )
        if len(probe_times):
            probe_test_time = probe_times[
                min(int(np.floor(len(probe_times) * 0.80)), len(probe_times) - 1)
            ]
            per_probe_test_indices.append(
                int(np.searchsorted(unique_times, probe_test_time, side="left"))
            )
    test_index = min([nominal_test_index] + per_probe_test_indices)
    test_index = min(max(test_index, 2), len(unique_times) - 1)
    validation_index = min(
        nominal_validation_index,
        max(int(np.floor(test_index * 0.82)), 1),
        test_index - 1,
    )
    validation_start = pd.Timestamp(unique_times[validation_index])
    test_start = pd.Timestamp(unique_times[test_index])

    result = dataset.copy()
    feature_times = result["feature_timestamp"]
    result["split"] = np.where(
        feature_times < validation_start,
        "train",
        np.where(feature_times < test_start, "validation", "test"),
    )
    train_purge_mask = (
        result["split"].eq("train")
        & (result["target_timestamp"] >= validation_start)
    )
    validation_purge_mask = (
        result["split"].eq("validation")
        & (result["target_timestamp"] >= test_start)
    )
    purged = Counter(
        {
            "train_target_window_crossed_validation_boundary": int(
                train_purge_mask.sum()
            ),
            "validation_target_window_crossed_test_boundary": int(
                validation_purge_mask.sum()
            ),
        }
    )
    result = result.loc[~(train_purge_mask | validation_purge_mask)].copy()
    result = result.sort_values(
        ["feature_timestamp", "probe_id"], kind="stable"
    ).reset_index(drop=True)

    split_summary: dict[str, Any] = {
        "unique_prediction_timestamps": int(len(unique_times)),
        "nominal_validation_timestamp_index": nominal_validation_index,
        "nominal_test_timestamp_index": nominal_test_index,
        "test_boundary_adjusted_for_probe_coverage": test_index < nominal_test_index,
        "validation_start": validation_start,
        "test_start": test_start,
        "counts": {
            split: int(result["split"].eq(split).sum())
            for split in ("train", "validation", "test")
        },
        "per_probe": {
            probe: {
                split: int(
                    ((result["probe_id"] == probe) & (result["split"] == split)).sum()
                )
                for split in ("train", "validation", "test")
            }
            for probe in PROBE_IDS
        },
    }
    return result, split_summary, purged


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(item).replace("|", "\\|") for item in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(item).replace("|", "\\|") for item in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def _format_number(value: Any, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:,.{digits}f}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return str(value)


def _build_report(
    dataset: pd.DataFrame,
    sensor_quality: list[dict[str, Any]],
    exclusions: Counter[str],
    split_summary: dict[str, Any],
    purged: Counter[str],
) -> str:
    quality_rows: list[list[Any]] = []
    for item in sensor_quality:
        quality_rows.append(
            [
                item["probe_id"],
                item["raw_rows"],
                item["invalid_timestamp_rows"],
                item["identical_duplicate_rows_removed"],
                item["conflicting_duplicate_timestamp_groups"],
                item["conflicting_duplicate_rows_excluded"],
                item["invalid_missing_or_nonfinite"],
                item["raw_negative_readings"],
                item["raw_exact_minus_20_readings"],
                item["invalid_below_0"],
                item["invalid_above_100"],
                item["valid_observations"],
                item["raw_zero_readings"],
                item["retained_zero_observations"],
                item["longest_zero_run_observations"],
                _format_number(item["longest_zero_run_hours"]),
            ]
        )
    quality_table = _markdown_table(
        [
            "Probe",
            "Raw rows",
            "Missing timestamp",
            "Identical duplicate rows removed",
            "Conflicting duplicate groups",
            "Rows excluded for timestamp conflict",
            "Missing/nonfinite moisture",
            "Raw negative readings",
            "Raw exact −20 readings",
            "Unique readings below 0% excluded",
            "Unique readings above 100% excluded",
            "Valid observations",
            "Raw zero readings",
            "In-range zero observations retained",
            "Longest zero run (observations)",
            "Longest zero run (hours)",
        ],
        quality_rows,
    )

    availability_rows: list[list[Any]] = []
    for item in sensor_quality:
        matched = item["matched_before_split"]
        eligible = item["feature_ready_origins"]
        availability_rows.append(
            [
                item["probe_id"],
                eligible,
                matched,
                "{}%".format(
                    _format_number(100 * matched / eligible if eligible else 0)
                ),
                item["final_samples"],
                item["train_samples"],
                item["validation_samples"],
                item["test_samples"],
            ]
        )
    availability_table = _markdown_table(
        [
            "Probe",
            "Valid origins with required recent history",
            "Unique valid 24h targets",
            "Post-quality matching coverage",
            "Final samples",
            "Train",
            "Validation",
            "Test",
        ],
        availability_rows,
    )

    exclusion_rows = [
        ["Source rows with missing timestamp", exclusions["missing_timestamp_rows"]],
        ["Identical duplicate rows removed", exclusions["identical_duplicate_rows_removed"]],
        ["Rows in conflicting duplicate timestamp groups", exclusions["conflicting_duplicate_rows_excluded"]],
        ["Missing/nonfinite moisture readings", exclusions["invalid_missing_or_nonfinite"]],
        ["Readings below 0%", exclusions["invalid_below_0"]],
        ["Readings above 100%", exclusions["invalid_above_100"]],
        ["Valid observations lacking 3 recent prior readings", exclusions["insufficient_recent_history"]],
        ["Origins with only invalid/ambiguous target in window", exclusions["only_invalid_or_ambiguous_target_in_window"]],
        ["Origins with no valid target within ±30 minutes", exclusions["no_valid_target_within_tolerance"]],
        ["Origins without an unused target observation", exclusions["target_candidates_already_assigned"]],
        ["Matched train samples purged at validation boundary", purged["train_target_window_crossed_validation_boundary"]],
        ["Matched validation samples purged at test boundary", purged["validation_target_window_crossed_test_boundary"]],
    ]
    exclusion_table = _markdown_table(["Exclusion reason", "Count"], exclusion_rows)

    split_counts = split_summary["counts"]
    split_rows = [
        [
            split,
            split_counts[split],
            split_summary["validation_start"]
            if split == "validation"
            else split_summary["test_start"]
            if split == "test"
            else "Before validation boundary",
        ]
        for split in ("train", "validation", "test")
    ]
    split_table = _markdown_table(
        ["Partition", "Final sample count", "Feature-time boundary"],
        split_rows,
    )

    zero_notes = []
    for item in sensor_quality:
        if item["raw_zero_readings"]:
            zero_notes.append(
                "- **{}:** {:,} zero readings; longest run {:,} readings "
                "({} hours), from {} to {}.".format(
                    item["probe_id"],
                    item["raw_zero_readings"],
                    item["longest_zero_run_observations"],
                    _format_number(item["longest_zero_run_hours"]),
                    item["longest_zero_run_start"] or "not available",
                    item["longest_zero_run_end"] or "not available",
                )
            )
    zero_text = "\n".join(zero_notes) if zero_notes else "No zero readings found."

    overlap_rows = []
    for probe in PROBE_IDS:
        probe_data = dataset[dataset["probe_id"] == probe].sort_values(
            "feature_timestamp"
        )
        if len(probe_data) < 2:
            overlap_count = 0
        else:
            next_features = probe_data["feature_timestamp"].iloc[1:].to_numpy()
            previous_targets = probe_data["target_timestamp"].iloc[:-1].to_numpy()
            overlap_count = int(np.sum(next_features < previous_targets))
        overlap_rows.append([probe, overlap_count])
    overlap_table = _markdown_table(
        ["Probe", "Adjacent matched forecast windows that overlap in time"],
        overlap_rows,
    )

    return f"""# Stage 3 — Leakage-Free Soil-Moisture Forecasting Dataset

## Scope and reproducibility

Built by `src/ml/build_forecasting_dataset.py` from
`data/raw/precision_irrigation/raw_sensor/MEASUREMENT_all.csv` using pandas
chunked reads of {CHUNK_SIZE:,} rows. The raw CSV was read-only. Only actual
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

{quality_table}

Zero-run detection treats sequential zero readings as one run only when they
are adjacent in the sorted probe stream and at most {MAX_ZERO_RUN_GAP_MINUTES}
minutes apart. The source indicates sustained zeros on SUT00003 and SUT00005;
their validity cannot be decided from this extract alone. All in-range zeros
remain in the dataset, so the modeler must compare results with a predeclared
plateau sensitivity analysis after sensor-owner review.

{zero_text}

### Exclusions

Range-exclusion counts are calculated after timestamp and duplicate handling;
conflicting-timestamp rows are counted separately and not double-counted as
range exclusions. Counts below are mutually distinct source-row exclusions for raw data-quality
steps, plus origin-level/sample-level exclusions for feature readiness,
matching, and temporal purging. An invalid source observation can prevent a
valid origin from finding a target; that origin is separately counted as an
invalid/ambiguous-target case.

{exclusion_table}

## Features, target and leakage controls

The CSV includes metadata, features, and a label. Only these columns are
model inputs:

{", ".join("`" + column + "`" for column in FEATURE_COLUMNS)}.

The label is `{TARGET_COLUMN}`. `probe_id`, timestamps, source measurement IDs,
`target_horizon_minutes`, `target_offset_from_24h_minutes`,
`target_is_zero`, and `split` are audit/split metadata, not model features.
In particular, never pass `target_timestamp`, target source ID, target-zero
flag, or any target-derived field to a model.

### Target availability after quality filtering

Matching coverage is unique valid targets divided by valid feature origins
that had the required three recent prior readings. It is measured before
chronological-boundary purging. The final sample and per-partition counts
follow purging.

{availability_table}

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

{split_table}

Validation starts at **{split_summary["validation_start"]}**; test starts at
**{split_summary["test_start"]}**. Per-probe counts above are final usable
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

{overlap_table}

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
"""


def build_forecasting_dataset(
    source_path: Path = RAW_FILE,
) -> DatasetBuildResult:
    """Build the dataset in memory without writing or modifying source files."""
    source = _read_candidate_rows(Path(source_path))
    quality_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()

    for probe in PROBE_IDS:
        raw_probe = source[source["fk_iot_node"] == probe].copy()
        if raw_probe.empty:
            quality_rows.append(
                {
                    "probe_id": probe,
                    "raw_rows": 0,
                    "invalid_timestamp_rows": 0,
                    "identical_duplicate_rows_removed": 0,
                    "conflicting_duplicate_timestamp_groups": 0,
                    "conflicting_duplicate_rows_excluded": 0,
                    "invalid_missing_or_nonfinite": 0,
                    "invalid_below_0": 0,
                    "invalid_above_100": 0,
                    "valid_observations": 0,
                    "raw_negative_readings": 0,
                    "raw_exact_minus_20_readings": 0,
                    "raw_above_100_readings": 0,
                    "feature_ready_origins": 0,
                    "insufficient_recent_history": 0,
                    "matched_before_split": 0,
                    "raw_zero_readings": 0,
                    "retained_zero_observations": 0,
                    "longest_zero_run_observations": 0,
                    "longest_zero_run_start": None,
                    "longest_zero_run_end": None,
                    "longest_zero_run_hours": 0.0,
                }
            )
            continue

        zero_summary = _zero_run_summary(raw_probe)
        deduplicated, duplicate_exclusions, invalid_target_times = (
            _deduplicate_observations(raw_probe)
        )
        values = deduplicated["moisture_pct"]
        missing_or_nonfinite = int((~np.isfinite(values)).sum())
        below_zero = int((values < VALUE_MIN).sum())
        above_hundred = int((values > VALUE_MAX).sum())
        valid_mask = (
            np.isfinite(values)
            & (values >= VALUE_MIN)
            & (values <= VALUE_MAX)
        )
        valid = deduplicated.loc[valid_mask].copy().sort_values(
            ["measurement_timestamp", "pk_measurement"], kind="stable"
        )
        candidates, insufficient_history = _make_feature_candidates(valid)
        matched, match_exclusions = _match_targets(
            candidates, valid, invalid_target_times
        )
        for item in matched:
            item["probe_id"] = probe
        sample_rows.extend(matched)

        raw_negative = int((raw_probe["moisture_pct"] < VALUE_MIN).sum())
        raw_above = int((raw_probe["moisture_pct"] > VALUE_MAX).sum())
        sensor_row = {
            "probe_id": probe,
            "raw_rows": len(raw_probe),
            "invalid_timestamp_rows": duplicate_exclusions["missing_timestamp_rows"],
            "identical_duplicate_rows_removed": duplicate_exclusions[
                "identical_duplicate_rows_removed"
            ],
            "conflicting_duplicate_timestamp_groups": duplicate_exclusions[
                "conflicting_duplicate_timestamp_groups"
            ],
            "conflicting_duplicate_rows_excluded": duplicate_exclusions[
                "conflicting_duplicate_rows_excluded"
            ],
            "invalid_missing_or_nonfinite": missing_or_nonfinite,
            "invalid_below_0": below_zero,
            "invalid_above_100": above_hundred,
            "valid_observations": len(valid),
            "raw_negative_readings": raw_negative,
            "raw_exact_minus_20_readings": int(
                (raw_probe["moisture_pct"] == -20).sum()
            ),
            "raw_above_100_readings": raw_above,
            "feature_ready_origins": len(candidates),
            "insufficient_recent_history": insufficient_history,
            "matched_before_split": len(matched),
            "raw_zero_readings": zero_summary["raw_zero_count"],
            "retained_zero_observations": int(valid["moisture_pct"].eq(0).sum()),
            "zero_runs": zero_summary["zero_runs"],
            "longest_zero_run_observations": zero_summary[
                "longest_zero_run_observations"
            ],
            "longest_zero_run_start": zero_summary["longest_zero_run_start"],
            "longest_zero_run_end": zero_summary["longest_zero_run_end"],
            "longest_zero_run_hours": zero_summary["longest_zero_run_hours"],
        }
        quality_rows.append(sensor_row)

        exclusions["missing_timestamp_rows"] += duplicate_exclusions[
            "missing_timestamp_rows"
        ]
        exclusions["identical_duplicate_rows_removed"] += duplicate_exclusions[
            "identical_duplicate_rows_removed"
        ]
        exclusions["conflicting_duplicate_timestamp_groups"] += (
            duplicate_exclusions["conflicting_duplicate_timestamp_groups"]
        )
        exclusions["conflicting_duplicate_rows_excluded"] += (
            duplicate_exclusions["conflicting_duplicate_rows_excluded"]
        )
        exclusions["invalid_missing_or_nonfinite"] += missing_or_nonfinite
        exclusions["invalid_below_0"] += below_zero
        exclusions["invalid_above_100"] += above_hundred
        exclusions["insufficient_recent_history"] += insufficient_history
        exclusions.update(match_exclusions)

    matched_frame = pd.DataFrame(sample_rows)
    if matched_frame.empty:
        raise ValueError(
            "No valid future target pairs remain after data-quality filtering."
        )
    dataset, split_summary, purged = _assign_chronological_splits(matched_frame)
    for item in quality_rows:
        probe_rows = dataset[dataset["probe_id"] == item["probe_id"]]
        item["final_samples"] = len(probe_rows)
        for split in ("train", "validation", "test"):
            item[f"{split}_samples"] = int(probe_rows["split"].eq(split).sum())
    exclusions.update(purged)
    report = _build_report(
        dataset, quality_rows, exclusions, split_summary, purged
    )
    return DatasetBuildResult(
        dataset=dataset,
        sensor_quality=quality_rows,
        exclusion_totals=exclusions,
        split_summary=split_summary,
        report=report,
    )


def write_dataset_artifacts(
    result: DatasetBuildResult,
    output_path: Path = PROCESSED_FILE,
    report_path: Path = REPORT_FILE,
) -> None:
    """Write the processed CSV and audit report; raw inputs remain untouched."""
    output_path = Path(output_path)
    report_path = Path(report_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    result.dataset.to_csv(output_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    report_path.write_text(result.report, encoding="utf-8")


def main() -> None:
    result = build_forecasting_dataset()
    write_dataset_artifacts(result)
    print("Wrote {}".format(PROCESSED_FILE))
    print("Wrote {}".format(REPORT_FILE))
    print("Valid forecasting samples: {}".format(len(result.dataset)))
    print("Final samples by partition: {}".format(result.split_summary["counts"]))


if __name__ == "__main__":
    main()
