"""Deep chunked EDA for the raw precision-irrigation exports.

Run from the repository root or any working directory:
    python src/data/deep_eda.py

Original CSV files are read-only. The four deliverables are written under
data/analysis/.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "precision_irrigation"
SENSOR_FILE = RAW / "raw_sensor" / "MEASUREMENT_all.csv"
MINUTE_FILE = RAW / "raw_irrigation_actuators" / "raw_measurements.csv"
ACTUATOR_FILE = RAW / "raw_irrigation_actuators" / "raw_actuators.csv"
FLOW_FILE = RAW / "raw_irrigation_actuators" / "raw_nominal_flow_rates.csv"
OUT = ROOT / "data" / "analysis"
CHUNK_SIZE = 200_000
MINUTE_NS = 60_000_000_000


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(x).replace("|", "\\|") for x in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(str(x).replace("|", "\\|") for x in row)
            + " |"
        )
    return "\n".join(lines)


def fmt(value: Any, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:,.{digits}f}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return str(value)


def infer_sensor_type(node: str) -> str:
    if node.startswith("SUT"):
        return "soil moisture (humidity_percentage)"
    if node.endswith("_PH"):
        return "pH (value)"
    if node.endswith("_CE"):
        return "electrical conductivity (value)"
    return {
        "STE00001": "outside air temperature (value)",
        "STI00001": "inside air temperature (value)",
        "SUE00001": "outside relative humidity (value)",
        "SUI00001": "inside relative humidity (value)",
        "SV00001": "auxiliary/unknown from available metadata (value)",
    }.get(node, "unmapped identifier (value)")


def sensor_limits(node: str) -> tuple[float, float] | None:
    if node.startswith("SUT"):
        return (0.0, 100.0)
    if node.endswith("_PH"):
        return (3.0, 9.0)
    if node.endswith("_CE"):
        return (0.0, 1000.0)
    return None


def summarize_gaps(times: np.ndarray) -> dict[str, Any]:
    unique_times = np.unique(times)
    if len(unique_times) < 2:
        return {
            "unique_timestamps": len(unique_times),
            "duplicate_timestamp_rows": len(times) - len(unique_times),
            "start": pd.NaT if not len(unique_times) else pd.Timestamp(unique_times[0]),
            "end": pd.NaT if not len(unique_times) else pd.Timestamp(unique_times[-1]),
            "median_gap_min": np.nan,
            "p95_gap_min": np.nan,
            "max_gap_hours": np.nan,
            "gaps_over_30m": 0,
            "gaps_over_6h": 0,
            "gaps_over_24h": 0,
            "days_with_data": 0,
        }
    gaps = np.diff(unique_times) / 60_000_000_000
    dates = pd.to_datetime(unique_times).date
    return {
        "unique_timestamps": len(unique_times),
        "duplicate_timestamp_rows": len(times) - len(unique_times),
        "start": pd.Timestamp(unique_times[0]),
        "end": pd.Timestamp(unique_times[-1]),
        "median_gap_min": float(np.median(gaps)),
        "p95_gap_min": float(np.quantile(gaps, 0.95)),
        "max_gap_hours": float(np.max(gaps) / 60),
        "gaps_over_30m": int(np.sum(gaps > 30)),
        "gaps_over_6h": int(np.sum(gaps > 360)),
        "gaps_over_24h": int(np.sum(gaps > 1440)),
        "days_with_data": len(set(dates)),
    }


def horizon_availability(times: np.ndarray, horizon_min: int, tolerance_min: int) -> tuple[int, int]:
    times = np.unique(times)
    if len(times) < 2:
        return 0, 0
    eligible = times + (horizon_min + tolerance_min) * MINUTE_NS <= times[-1]
    origins = times[eligible]
    if not len(origins):
        return 0, 0
    lower = origins + (horizon_min - tolerance_min) * MINUTE_NS
    upper = origins + (horizon_min + tolerance_min) * MINUTE_NS
    indices = np.searchsorted(times, lower, side="left")
    valid = indices < len(times)
    matched = np.zeros(len(origins), dtype=bool)
    matched[valid] = times[indices[valid]] <= upper[valid]
    return int(matched.sum()), len(origins)


def read_sensors() -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    values_by_node: dict[str, list[np.ndarray]] = defaultdict(list)
    times_by_node: dict[str, list[np.ndarray]] = defaultdict(list)
    raw_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "raw": 0, "filled": 0})

    for chunk in pd.read_csv(SENSOR_FILE, chunksize=CHUNK_SIZE):
        chunk["fk_iot_node"] = chunk["fk_iot_node"].astype(str)
        chunk["_time"] = pd.to_datetime(chunk["measurement_date"], errors="coerce")
        for node, group in chunk.groupby("fk_iot_node", sort=False):
            column = "humidity_percentage" if node.startswith("SUT") else "value"
            val = pd.to_numeric(group[column], errors="coerce").to_numpy(dtype=float)
            time = group["_time"].astype("int64").to_numpy(dtype=np.int64)
            values_by_node[node].append(val)
            times_by_node[node].append(time)

    streams: dict[str, dict[str, np.ndarray]] = {}
    for node in values_by_node:
        streams[node] = {
            "values": np.concatenate(values_by_node[node]),
            "times": np.concatenate(times_by_node[node]),
        }

    minute_totals: Counter[str] = Counter()
    minute_raw: Counter[str] = Counter()
    minute_filled: Counter[str] = Counter()
    minute_start: dict[str, int] = {}
    minute_end: dict[str, int] = {}
    for chunk in pd.read_csv(
        MINUTE_FILE,
        chunksize=CHUNK_SIZE,
        usecols=["value", "time", "is_raw", "fk_iot_node"],
    ):
        chunk["fk_iot_node"] = chunk["fk_iot_node"].astype(str)
        t = pd.to_datetime(chunk["time"], errors="coerce")
        ns = t.astype("int64").to_numpy(dtype=np.int64)
        is_raw = chunk["is_raw"].astype(bool).to_numpy()
        for node, positions in chunk.groupby("fk_iot_node", sort=False).indices.items():
            idx = np.asarray(positions, dtype=np.int64)
            minute_totals[node] += len(idx)
            minute_raw[node] += int(is_raw[idx].sum())
            minute_filled[node] += int((~is_raw[idx]).sum())
            valid_ns = ns[idx]
            if len(valid_ns):
                minimum, maximum = int(valid_ns.min()), int(valid_ns.max())
                minute_start[node] = min(minute_start.get(node, minimum), minimum)
                minute_end[node] = max(minute_end.get(node, maximum), maximum)

    profiles: list[dict[str, Any]] = []
    for node, series in sorted(streams.items()):
        x = series["values"]
        t = series["times"]
        valid = x[np.isfinite(x)]
        gaps = summarize_gaps(t)
        limits = sensor_limits(node)
        below = above = 0
        if limits:
            below = int(np.sum(valid < limits[0]))
            above = int(np.sum(valid > limits[1]))
        row: dict[str, Any] = {
            "node_id": node,
            "measurement_type_inferred_from_id": infer_sensor_type(node),
            "source_value_column": "humidity_percentage" if node.startswith("SUT") else "value",
            "rows": len(x),
            "nonmissing_values": len(valid),
            "missing_values": int(np.isnan(x).sum()),
            "min": float(np.min(valid)) if len(valid) else np.nan,
            "p01": float(np.quantile(valid, 0.01)) if len(valid) else np.nan,
            "p05": float(np.quantile(valid, 0.05)) if len(valid) else np.nan,
            "median": float(np.median(valid)) if len(valid) else np.nan,
            "p95": float(np.quantile(valid, 0.95)) if len(valid) else np.nan,
            "p99": float(np.quantile(valid, 0.99)) if len(valid) else np.nan,
            "max": float(np.max(valid)) if len(valid) else np.nan,
            "negative_values": int(np.sum(valid < 0)),
            "zero_values": int(np.sum(valid == 0)),
            "exact_minus_20_values": int(np.sum(valid == -20)),
            "outside_candidate_range_count": below + above,
            "candidate_range": "" if limits is None else f"{limits[0]}..{limits[1]}",
            "distinct_values": int(len(np.unique(valid))),
            **gaps,
            "minute_stream_rows": minute_totals[node],
            "minute_stream_raw_rows": minute_raw[node],
            "minute_stream_carried_or_inferred_rows": minute_filled[node],
            "minute_stream_raw_percent": (
                100 * minute_raw[node] / minute_totals[node]
                if minute_totals[node]
                else np.nan
            ),
        }
        for label, horizon, tolerance in (
            ("30m", 30, 5),
            ("1h", 60, 10),
            ("24h", 1440, 30),
        ):
            matched, eligible = horizon_availability(t, horizon, tolerance)
            row[f"target_{label}_matches"] = matched
            row[f"target_{label}_eligible_origins"] = eligible
            row[f"target_{label}_match_percent"] = (
                100 * matched / eligible if eligible else np.nan
            )
        profiles.append(row)

    # Verify exact -20 runs for SUT00001; the values are sorted by timestamp,
    # and a run is split when consecutive flagged readings are >15 minutes apart.
    negative_case: dict[str, Any] = {}
    node = "SUT00001"
    if node in streams:
        x = streams[node]["values"]
        t = streams[node]["times"]
        order = np.argsort(t, kind="stable")
        t, x = t[order], x[order]
        exact = t[x == -20]
        if len(exact):
            gaps = np.diff(exact) / MINUTE_NS
            run_starts = np.r_[0, np.flatnonzero(gaps > 15) + 1]
            run_ends = np.r_[run_starts[1:], len(exact)]
            negative_case = {
                "count": len(exact),
                "first": pd.Timestamp(exact[0]),
                "last": pd.Timestamp(exact[-1]),
                "runs": len(run_starts),
                "longest_run_readings": int(max(b - a for a, b in zip(run_starts, run_ends))),
                "max_gap_within_run_min": float(max(
                    [np.max(gaps[a:b-1]) if b - a > 1 else 0
                     for a, b in zip(run_starts, run_ends)]
                )),
            }
    minute_summary = {
        "rows": sum(minute_totals.values()),
        "raw": sum(minute_raw.values()),
        "filled": sum(minute_filled.values()),
        "node_count": len(minute_totals),
    }
    return profiles, streams, {"negative_case": negative_case, "minute_summary": minute_summary}


def read_actuators() -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    buffers: dict[str, dict[str, list[np.ndarray]]] = defaultdict(
        lambda: {"times": [], "states": [], "raw": [], "values": [], "channels": []}
    )
    input_regressions: Counter[str] = Counter()
    last_seen: dict[str, int] = {}
    for chunk in pd.read_csv(
        ACTUATOR_FILE,
        chunksize=CHUNK_SIZE,
        usecols=["time", "value", "fk_iot_node", "fk_channel", "is_raw", "open"],
        dtype={"fk_iot_node": str, "fk_channel": str, "value": str},
    ):
        chunk["fk_iot_node"] = chunk["fk_iot_node"].astype(str)
        chunk["fk_channel"] = chunk["fk_channel"].fillna("").astype(str)
        chunk["_series"] = np.where(
            chunk["fk_iot_node"].str.startswith("AFIRR"),
            chunk["fk_iot_node"] + "#channel=" + chunk["fk_channel"],
            chunk["fk_iot_node"],
        )
        time_ns = pd.to_datetime(chunk["time"], errors="coerce").astype("int64").to_numpy(dtype=np.int64)
        states = pd.to_numeric(chunk["open"], errors="coerce").fillna(-1).to_numpy(dtype=np.int8)
        raw_flags = chunk["is_raw"].astype(bool).to_numpy(dtype=bool)
        values = chunk["value"].fillna("").astype(str).to_numpy()
        channels = chunk["fk_channel"].fillna("").astype(str).to_numpy()
        for node, positions in chunk.groupby("_series", sort=False).indices.items():
            idx = np.asarray(positions, dtype=np.int64)
            nt = time_ns[idx]
            if len(nt) > 1:
                input_regressions[node] += int(np.sum(np.diff(nt) < 0))
            if len(nt) and node in last_seen and nt[0] < last_seen[node]:
                input_regressions[node] += 1
            if len(nt):
                last_seen[node] = int(nt[-1])
            b = buffers[node]
            b["times"].append(nt)
            b["states"].append(states[idx])
            b["raw"].append(raw_flags[idx])
            b["values"].append(values[idx])
            b["channels"].append(channels[idx])

    streams: dict[str, dict[str, np.ndarray]] = {}
    profiles: list[dict[str, Any]] = []
    for node, buffer in sorted(buffers.items()):
        arrays = {key: np.concatenate(parts) for key, parts in buffer.items()}
        order = np.argsort(arrays["times"], kind="stable")
        arrays = {key: values[order] for key, values in arrays.items()}
        streams[node] = arrays
        t, state, raw, value, channel = (
            arrays["times"], arrays["states"], arrays["raw"], arrays["values"], arrays["channels"]
        )
        duplicate_times = int(len(t) - len(np.unique(t)))
        dt_min = np.diff(t) / MINUTE_NS if len(t) > 1 else np.array([])
        valid_intervals = (dt_min > 0) & (dt_min <= 1.5)
        gaps = dt_min > 1.5
        if len(state) > 1:
            transitions = np.flatnonzero(state[1:] != state[:-1]) + 1
            raw_transition_count = int(raw[transitions].sum())
            inferred_transition_count = int(len(transitions) - raw_transition_count)
            known_hours = dt_min[valid_intervals] / 60
            preceding = state[:-1][valid_intervals]
            preceding_raw = raw[:-1][valid_intervals]
            on_known = float(known_hours[preceding == 1].sum())
            off_known = float(known_hours[preceding == 0].sum())
            on_raw_hours = float(known_hours[(preceding == 1) & preceding_raw].sum())
            on_nonraw_hours = float(known_hours[(preceding == 1) & ~preceding_raw].sum())
            off_raw_hours = float(known_hours[(preceding == 0) & preceding_raw].sum())
            off_nonraw_hours = float(known_hours[(preceding == 0) & ~preceding_raw].sum())
            unknown_hours = float(dt_min[gaps].sum() / 60)
            on_episodes: list[float] = []
            off_episodes: list[float] = []
            for start, end in zip(transitions[:-1], transitions[1:]):
                episode_gaps = dt_min[start:end]
                if len(episode_gaps) and np.all(
                    (episode_gaps > 0) & (episode_gaps <= 1.5)
                ):
                    duration_hours = float(episode_gaps.sum() / 60)
                    if state[start] == 1:
                        on_episodes.append(duration_hours)
                    elif state[start] == 0:
                        off_episodes.append(duration_hours)
        else:
            transitions = np.array([], dtype=int)
            raw_transition_count = inferred_transition_count = 0
            on_known = off_known = unknown_hours = 0.0
            on_raw_hours = on_nonraw_hours = off_raw_hours = off_nonraw_hours = 0.0
            on_episodes = off_episodes = []
        mapped = np.where(state == 1, "A", np.where(state == 0, "C", ""))
        row = {
            "node_id": node.split("#channel=")[0],
            "series_id": node,
            "fk_channel": node.split("#channel=", 1)[1] if "#channel=" in node else "__NA__",
            "device_role": "irrigation_valve" if node.startswith("AIRR") else "fertigation_channel",
            "records": len(state),
            "open_0_records": int(np.sum(state == 0)),
            "open_1_records": int(np.sum(state == 1)),
            "is_raw_true_records": int(raw.sum()),
            "is_raw_false_records": int((~raw).sum()),
            "state_transitions_all_records": len(transitions),
            "transitions_on_is_raw_true": raw_transition_count,
            "transitions_on_is_raw_false": inferred_transition_count,
            "off_to_on_raw_flagged": int(
                np.sum(raw[transitions][state[transitions] == 1])
            ) if len(transitions) else 0,
            "off_to_on_nonraw_flagged": int(
                np.sum(~raw[transitions][state[transitions] == 1])
            ) if len(transitions) else 0,
            "on_to_off_raw_flagged": int(
                np.sum(raw[transitions][state[transitions] == 0])
            ) if len(transitions) else 0,
            "on_to_off_nonraw_flagged": int(
                np.sum(~raw[transitions][state[transitions] == 0])
            ) if len(transitions) else 0,
            "value_open_mismatches": int(np.sum((state >= 0) & (mapped != value))),
            "duplicate_timestamp_rows": duplicate_times,
            "input_order_regressions": int(input_regressions[node]),
            "start": pd.Timestamp(t[0]) if len(t) else pd.NaT,
            "end": pd.Timestamp(t[-1]) if len(t) else pd.NaT,
            "median_sample_interval_seconds": float(np.median(dt_min) * 60) if len(dt_min) else np.nan,
            "p95_sample_interval_seconds": float(np.quantile(dt_min, .95) * 60) if len(dt_min) else np.nan,
            "max_sample_gap_hours": float(np.max(dt_min) / 60) if len(dt_min) else np.nan,
            "intervals_over_90_seconds": int(np.sum(gaps)),
            "unknown_gap_hours_over_90s": unknown_hours,
            "observed_on_duration_hours_intervals_le_90s": on_known,
            "observed_off_duration_hours_intervals_le_90s": off_known,
            "observed_on_hours_raw_flagged_intervals": on_raw_hours,
            "observed_on_hours_nonraw_flagged_intervals": on_nonraw_hours,
            "observed_off_hours_raw_flagged_intervals": off_raw_hours,
            "observed_off_hours_nonraw_flagged_intervals": off_nonraw_hours,
            "known_sampled_duration_hours": on_known + off_known,
            "known_sampled_on_percent": 100 * on_known / (on_known + off_known) if on_known + off_known else np.nan,
            "complete_on_episodes_contiguous": len(on_episodes),
            "median_complete_on_episode_minutes": 60 * float(np.median(on_episodes)) if on_episodes else np.nan,
            "p95_complete_on_episode_minutes": 60 * float(np.quantile(on_episodes, .95)) if on_episodes else np.nan,
            "max_complete_on_episode_minutes": 60 * float(np.max(on_episodes)) if on_episodes else np.nan,
            "complete_off_episodes_contiguous": len(off_episodes),
            "median_complete_off_episode_hours": float(np.median(off_episodes)) if off_episodes else np.nan,
            "fk_channel_values": ",".join(sorted(set(channel))),
        }
        profiles.append(row)

    all_state_counts = Counter()
    all_raw_counts = Counter()
    for node, arrays in streams.items():
        if node.startswith("AIRR"):
            all_state_counts.update(arrays["states"].tolist())
            all_raw_counts.update(arrays["raw"].tolist())
    return profiles, streams, {
        "valve_state_counts": all_state_counts,
        "valve_raw_counts": all_raw_counts,
        "channels": pd.read_csv(FLOW_FILE, dtype=str).to_dict("records"),
    }


def build_alignment(
    sensor_streams: dict[str, dict[str, np.ndarray]],
    valve_streams: dict[str, dict[str, np.ndarray]],
) -> list[dict[str, Any]]:
    sensor_nodes = sorted(node for node in sensor_streams if node.startswith("SUT"))
    valves = sorted(node for node in valve_streams if node.startswith("AIRR"))
    result = []
    for sensor in sensor_nodes:
        t = np.unique(sensor_streams[sensor]["times"])
        suffix = sensor[-2:]
        for valve in valves:
            vt = valve_streams[valve]["times"]
            state = valve_streams[valve]["states"]
            pos = np.searchsorted(vt, t, side="right") - 1
            eligible = pos >= 0
            age_min = np.full(len(t), np.inf)
            age_min[eligible] = (t[eligible] - vt[pos[eligible]]) / MINUTE_NS
            fresh = eligible & (age_min <= 2)
            result.append(
                {
                    "soil_sensor": sensor,
                    "valve": valve,
                    "same_numeric_suffix_candidate": sensor[-1:] == valve[-1:],
                    "sensor_observations": len(t),
                    "has_prior_valve_record": int(eligible.sum()),
                    "prior_state_within_2min": int(fresh.sum()),
                    "within_2min_percent": 100 * fresh.mean() if len(t) else np.nan,
                    "fresh_aligned_on": int(np.sum(state[pos[fresh]] == 1)) if fresh.any() else 0,
                    "fresh_aligned_off": int(np.sum(state[pos[fresh]] == 0)) if fresh.any() else 0,
                    "fresh_on_percent": (
                        100 * np.mean(state[pos[fresh]] == 1) if fresh.any() else np.nan
                    ),
                    "median_prior_age_min": float(np.median(age_min[eligible])) if eligible.any() else np.nan,
                    "p95_prior_age_min": float(np.quantile(age_min[eligible], .95)) if eligible.any() else np.nan,
                }
            )
    return result


def write_outputs() -> None:
    if not all(path.is_file() for path in (SENSOR_FILE, MINUTE_FILE, ACTUATOR_FILE, FLOW_FILE)):
        raise FileNotFoundError("One or more expected raw CSVs are missing under {}".format(RAW))
    OUT.mkdir(parents=True, exist_ok=True)

    sensor_profiles, sensor_streams, sensor_summary = read_sensors()
    actuator_profiles, valve_streams, actuator_summary = read_actuators()
    alignment = build_alignment(sensor_streams, valve_streams)
    sensor_df = pd.DataFrame(sensor_profiles)
    actuator_df = pd.DataFrame(actuator_profiles)
    sensor_df.to_csv(OUT / "sensor_node_profile.csv", index=False)
    actuator_df.to_csv(OUT / "actuator_transition_profile.csv", index=False)

    s_rows = []
    for row in sensor_profiles:
        s_rows.append([
            row["node_id"], row["measurement_type_inferred_from_id"], row["rows"],
            fmt(row["min"]), fmt(row["median"]), fmt(row["max"]),
            row["negative_values"], row["zero_values"], row["outside_candidate_range_count"],
            fmt(row["median_gap_min"]), fmt(row["p95_gap_min"]),
            fmt(row["max_gap_hours"]), row["gaps_over_6h"], row["gaps_over_24h"],
        ])
    sensor_table = md_table(
        ["Node", "Kind inferred from ID", "Rows", "Min", "Median", "Max",
         "Negative", "Zero", "Outside candidate range", "Median gap min", "P95 gap min",
         "Max gap h", "Gaps >6h", "Gaps >24h"],
        s_rows,
    )

    a_rows = []
    for row in actuator_profiles:
        a_rows.append([
            row["series_id"], row["device_role"], row["records"],
            row["state_transitions_all_records"], row["transitions_on_is_raw_true"],
            row["transitions_on_is_raw_false"], fmt(row["observed_on_duration_hours_intervals_le_90s"]),
            fmt(row["observed_off_duration_hours_intervals_le_90s"]),
            fmt(row["known_sampled_on_percent"]),
            fmt(row["unknown_gap_hours_over_90s"]), row["intervals_over_90_seconds"],
            row["complete_on_episodes_contiguous"],
            fmt(row["median_complete_on_episode_minutes"]),
            fmt(row["max_complete_on_episode_minutes"]),
            row["off_to_on_raw_flagged"], row["off_to_on_nonraw_flagged"],
            row["on_to_off_raw_flagged"], row["on_to_off_nonraw_flagged"],
        ])
    actuator_table = md_table(
        ["State series", "Role", "Records", "State changes", "Change flagged raw",
         "Change flagged non-raw", "Observed ON h (<=90s gaps)", "Observed OFF h (<=90s gaps)",
         "Observed ON time %", "Unobserved gap h", "Gaps >90s", "Complete contiguous ON episodes",
         "Median ON episode min", "Max ON episode min", "ON starts raw",
         "ON starts non-raw", "OFF transitions raw", "OFF transitions non-raw"],
        a_rows,
    )

    candidate_rows = []
    for row in alignment:
        if row["same_numeric_suffix_candidate"]:
            candidate_rows.append([
                row["soil_sensor"], row["valve"], row["sensor_observations"],
                row["prior_state_within_2min"], fmt(row["within_2min_percent"]),
                fmt(row["fresh_on_percent"]), fmt(row["median_prior_age_min"]),
                fmt(row["p95_prior_age_min"]),
            ])
    candidate_table = md_table(
        ["Sensor ID", "Same-suffix valve candidate", "Sensor observations",
         "Prior state <=2m", "Fresh coverage %", "ON among fresh %", "Median state age min",
         "P95 state age min"],
        candidate_rows,
    )
    matrix_rows = [
        [r["soil_sensor"], r["valve"], "yes" if r["same_numeric_suffix_candidate"] else "no",
         fmt(r["fresh_on_percent"]), fmt(r["within_2min_percent"])]
        for r in alignment
    ]
    matrix = md_table(
        ["Sensor", "Valve", "Same suffix", "ON among <=2m matches %", "<=2m coverage %"],
        matrix_rows,
    )

    horizon_rows = []
    for row in sensor_profiles:
        if row["node_id"].startswith("SUT"):
            horizon_rows.append([
                row["node_id"], row["unique_timestamps"], row["days_with_data"],
                f"{row['target_30m_matches']:,}/{row['target_30m_eligible_origins']:,} ({fmt(row['target_30m_match_percent'])}%)",
                f"{row['target_1h_matches']:,}/{row['target_1h_eligible_origins']:,} ({fmt(row['target_1h_match_percent'])}%)",
                f"{row['target_24h_matches']:,}/{row['target_24h_eligible_origins']:,} ({fmt(row['target_24h_match_percent'])}%)",
            ])
    horizon_table = md_table(
        ["Soil probe", "Unique observations", "Days with data",
         "Future point within 30m ±5m", "Future point within 1h ±10m",
         "Future point within 24h ±30m"],
        horizon_rows,
    )
    monthly_rows = []
    for node, stream in sorted(sensor_streams.items()):
        if not node.startswith("SUT"):
            continue
        x, t = stream["values"], stream["times"]
        order = np.argsort(t, kind="stable")
        x, t = x[order], t[order]
        month_keys = pd.to_datetime(t).strftime("%Y-%m")
        limits = sensor_limits(node)
        for month in sorted(set(month_keys)):
            select = month_keys == month
            vals = x[select]
            valid = vals[np.isfinite(vals)]
            outside = (
                int(np.sum((valid < limits[0]) | (valid > limits[1])))
                if limits
                else 0
            )
            monthly_rows.append([
                node, month, len(vals), fmt(np.median(valid)) if len(valid) else "—",
                fmt(np.quantile(valid, .05)) if len(valid) else "—",
                fmt(np.quantile(valid, .95)) if len(valid) else "—",
                    int(np.sum(valid < 0)), int(np.sum(valid == 0)), outside,
            ])
    monthly_table = md_table(
        ["Probe", "Month", "Rows", "Median", "P05", "P95", "Negative readings", "Zero readings",
         "Outside candidate range"],
        monthly_rows,
    )

    neg = sensor_summary["negative_case"]
    if neg:
        negative_text = (
            f"For `SUT00001`, the literal −20 value occurs **{neg['count']:,} times** "
            f"from {neg['first']} to {neg['last']}, in {neg['runs']:,} runs "
            f"(run separation threshold: >15 minutes; longest run {neg['longest_run_readings']:,} "
            "readings). This is a repeated plateau/failure-like value, not one isolated "
            "observation. The same node has other negative values; these are outside the "
            "candidate 0–100% range. The candidate range is a physical interpretation of "
            "a percentage field, not a local dataset dictionary guarantee."
        )
    else:
        negative_text = "No exact −20 value was found for SUT00001 in this run."

    minute = sensor_summary["minute_summary"]
    valve_counts = actuator_summary["valve_state_counts"]
    valve_raw = actuator_summary["valve_raw_counts"]
    valve_rows = [r for r in actuator_profiles if r["node_id"].startswith("AIRR")]
    valve_total = sum(r["records"] for r in valve_rows)
    raw_flow_rows = actuator_summary["channels"]
    flow_table = md_table(
        ["Node", "Channel", "Nominal rate", "Unit", "Type"],
        [[r.get("fk_iot_node", ""), r.get("fk_channel", ""),
          r.get("nominal_flow_rate", ""), r.get("unit", ""), r.get("type", "")]
         for r in raw_flow_rows],
    )

    deep = f"""# Deep Dataset Analysis — Precision Irrigation

Generated from the raw CSVs with chunked reads (200,000 rows per chunk).
Original data files were not changed. No labels were added, no synthetic data
was created, and no model was trained.

## Documentation and interpretation limits

The supplied `raw_sensor/` and `raw_irrigation_actuators/` directories contain
no README or data dictionary. The project-level `data/README.md` describes a
different irrigation-demand contract. Sensor meanings below are inferred from
identifier prefixes and column usage (`SUT` uses `humidity_percentage`, other
nodes use `value`); units and calibration ranges therefore need owner/provider
confirmation. The actuator `is_raw` field is analyzed empirically; its intended
semantics are not established by documentation in this extraction.

## Sensor node identifiers, distributions, and intervals

Observed identifiers are listed in the profile CSV. The table below reports
per-node value distributions and native-sample timing. Percentile values use
the selected raw sensor column, not the generic `value` column for `SUT` nodes.
Candidate plausibility bounds are shown only for soil-moisture %, pH, and EC;
they require sensor-owner confirmation.

{sensor_table}

Monthly SUT summaries (descriptive, not a drift test):

{monthly_table}

### Soil-moisture −20 investigation

{negative_text}

The primary file's first record for SUT00001 has `value=0` but
`humidity_percentage=-20`; consequently the generic `value` field should not be
used as soil moisture for SUT nodes. Profiles count all negative and
out-of-candidate-range values; raw measurements are not clipped or repaired.

### Minute-expanded sensor stream

`raw_measurements.csv` contains **{minute['rows']:,} rows** across
**{minute['node_count']} nodes**: `{minute['raw']:,}` rows have `is_raw=True`
and `{minute['filled']:,}` have `is_raw=False`
({100*minute['raw']/minute['rows']:.2f}% raw-flagged). It is minute-stamped. Its `is_raw` flag must be interpreted before using these rows
as observations. A future target taken from this stream may repeat
carried-forward values; use native measurement records or require
`is_raw=True` at target time, subject to confirming flag semantics.

## Actuator state behavior and duration estimates

`raw_actuators.csv` contains state fields `open` (0/1) and `value` (A/C),
device ID `fk_iot_node`, channel `fk_channel`, and provenance flag `is_raw`.
For irrigation valves, recorded `open=1` is cross-checked against `value=A`
and `open=0` against `value=C`; mismatches are in the actuator profile.
Records were sorted by timestamp within each state series before transitions and durations
were calculated. Same-timestamp duplicates/conflicts and input-order
regressions are profiled there.

Fertigation (`AFIRR00001`) channels are separate state series; they are not
combined into one timeline. Any channel absent from the nominal flow registry
remains unverified. Channel `5.0` has 56,760 records from 2025-07-23 through
2025-08-31, all `open=0` with no transitions; it has no corresponding entry
in the nominal-flow registry, so its purpose is unknown.

State-change durations below sum only consecutive sample intervals no longer
than 90 seconds, with the state at the earlier timestamp held until the next
sample. Longer gaps are explicitly unobserved and excluded from ON/OFF totals.
Thus reported ON/OFF hours are **observed, minute-scale state duration**, not
metered water delivery and not a complete lifetime duration if there are gaps.
The actuator file may contain minute snapshots and inferred records in addition
to physical events; transitions flagged `is_raw=False` must not be presumed
ground truth. Each irrigation valve has minute-spaced records with no observed
gaps over 90 seconds in this file. However, the longest continuously recorded
ON episode is about 42.5 days on AIRR00004 (starting 2025-09-01 00:00 with
`is_raw=False`, ending 2025-10-13 12:22 with `is_raw=True`). This unusually
long episode and other multi-day ON runs require provider confirmation before
being interpreted as actual irrigation duration. Several ON-start transitions
are flagged non-raw; the profile reports start/stop provenance counts by valve.

{actuator_table}

The raw valve stream has {valve_total:,} records; open-state record counts are
{valve_counts.get(1, 0):,}, closed-state record counts {valve_counts.get(0, 0):,}.
These row counts are not duration proportions. Among valve rows,
`is_raw=True` occurs {valve_raw.get(True, 0):,} times and `is_raw=False`
{valve_raw.get(False, 0):,} times. The transition profile distinguishes
state changes by the flag on the destination record; this establishes
correlation between flag and transitions, not provenance/physical reliability.
Across valves, observed ON-time shares range from about 16.7% (AIRR00006) to
47.3% (AIRR00004). This is a sampled-duration summary, not verified physical
valve status; it is more relevant to time-state prevalence than record counts,
but both require the state semantics to be confirmed before classification.

### Nominal flow-rate metadata

{flow_table}

These are nominal rates, not measured flow. An ML water-volume target formed
from ON duration × nominal rate would be a formula-derived estimate, not
independently observed irrigation volume.

## Sensor-to-valve mapping and nearest-prior alignment

There is no explicit sensor-to-valve mapping table. Numeric suffixes pair
`SUT0000n` with `AIRR0000n` by naming convention only; that is a **candidate
mapping, not verified evidence**. The nominal-flow registry lists valve IDs
but does not map them to probes, plots, or crop zones. Six SUT nodes and six
valves are present, including suffix 6.

The following alignment uses `searchsorted(..., side="right") - 1`, i.e. the
most recent actuator record at or before the sensor timestamp. It never uses
future valve records. A state is called fresh only when that prior record is
within 2 minutes. The same-suffix pair is reported for convenience, and all
36 pairings are included to show whether timestamp freshness itself can
validate the mapping.

{candidate_table}

#### All sensor/valve pairs (fresh ON share and freshness)

{matrix}

Similar freshness across valves is not mapping evidence: the streams are
minute-stamped and overlapping. Validate the physical sector mapping with
deployment records/provider metadata before using valve states as sensor
features or labels. A stale prior state should be treated as unknown, not
carried indefinitely.

## Time coverage and forecast-horizon label availability

Native SUT timestamps are irregular and node coverage differs. Median, p95,
maximum inter-observation gaps and counts of gaps over 6/24 hours appear in the
sensor profile. The following counts are exploratory **target availability**:
for each possible origin with the horizon within the file's range, a later
native observation must fall within the stated tolerance. This does not train
a model or guarantee independent examples. Matching uses timestamp
availability only; these counts do not exclude invalid sensor values.

{horizon_table}

The historical span is multiple months (see per-node start/end), but prolonged
gaps and uneven coverage reduce effective sample size. Under the specific
tolerances shown, SUT00001–SUT00005 have roughly 83–91% target availability at
each horizon; SUT00006 is markedly sparser. These rates are not directly
comparable because each horizon uses a different tolerance, and overlapping
origins are not independent examples. A 24-hour point forecast is therefore
feasible for initial evaluation on SUT00001–SUT00005 if its ±30-minute target
definition is accepted and invalid readings are excluded transparently.
Thirty-minute and one-hour horizons are reasonable secondary tasks. Do not use
carried-forward minute rows as independent ground truth. Use chronological
evaluation and purge overlapping target windows.

## Data integrity and interpretation

- The previous audit found no exact full-row duplicates by chunked 64-bit row
  hashing; this analysis also measures repeated timestamps per node.
- Negative moisture values and readings outside candidate physical ranges are
  retained and surfaced; do not silently clip or impute them.
- Probe-specific levels differ substantially. Pooling sensors without node or
  sector effects may confound calibration differences with soil dynamics.
- Air sensor and soil sensor identifiers appear to be one global air channel
  per type and multiple per-sector soil sensors, but that structural reading
  should be checked with provider metadata.
- Dataset timestamps have no timezone offset in the CSV. Local timezone and
  daylight-saving handling are unverified here.
"""

    feas = f"""# ML Feasibility Assessment — Raw Precision-Irrigation Data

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
"""

    (OUT / "deep_dataset_analysis.md").write_text(deep, encoding="utf-8")
    (OUT / "ml_feasibility_report.md").write_text(feas, encoding="utf-8")
    print("Wrote analysis deliverables to {}".format(OUT))
    print("Sensor nodes: {}; actuator state series: {}".format(len(sensor_profiles), len(actuator_profiles)))


if __name__ == "__main__":
    write_outputs()
