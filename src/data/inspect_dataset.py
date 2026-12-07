"""Chunk-based audit of the raw precision-irrigation CSV exports.

Run from any working directory:
    python src/data/inspect_dataset.py

The script reads original data only. It writes the resulting Markdown report
to data/dataset_profile_report.md.
"""

from __future__ import annotations

import argparse
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "precision_irrigation"
SENSOR_DIR = DATA_ROOT / "raw_sensor"
ACTUATOR_DIR = DATA_ROOT / "raw_irrigation_actuators"
REPORT_PATH = PROJECT_ROOT / "data" / "dataset_profile_report.md"
TIMESTAMP_COLUMNS = {
    "measurement_date",
    "time",
    "timestamp",
    "ts",
    "datetime",
}


def _format_value(value: Any) -> str:
    if pd.isna(value):
        return "—"
    if isinstance(value, float):
        return "{:,.6g}".format(value)
    return str(value)


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(item).replace("|", "\\|") for item in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(_format_value(item).replace("|", "\\|") for item in row)
            + " |"
        )
    return "\n".join(lines)


def _timestamp_column(columns: list[str]) -> str | None:
    for column in columns:
        if column.lower() in TIMESTAMP_COLUMNS:
            return column
    return None


def _hash_rows(frame: pd.DataFrame) -> list[int]:
    return [
        int(value)
        for value in pd.util.hash_pandas_object(frame, index=False).to_numpy()
    ]


def audit_csv(path: Path, chunk_size: int, db: sqlite3.Connection) -> dict[str, Any]:
    header = list(pd.read_csv(path, nrows=0).columns)
    timestamp_column = _timestamp_column(header)
    result: dict[str, Any] = {
        "path": path,
        "columns": header,
        "timestamp_column": timestamp_column,
        "rows": 0,
        "missing": Counter(),
        "dtypes": defaultdict(set),
        "timestamp_min": None,
        "timestamp_max": None,
        "timestamp_parse_failures": 0,
        "first_rows": None,
        "category_counts": defaultdict(Counter),
        "identifier_counts": defaultdict(Counter),
        "duplicate_rows": 0,
        "unique_hashes": 0,
    }

    table_name = "row_hashes"
    db.execute("DROP TABLE IF EXISTS {}".format(table_name))
    db.execute(
        "CREATE TABLE {} (digest TEXT PRIMARY KEY)".format(table_name)
    )
    db.commit()
    before_unique = 0

    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=True):
        if result["first_rows"] is None:
            result["first_rows"] = chunk.head(10).copy()
        row_count = len(chunk)
        result["rows"] += row_count
        result["missing"].update(chunk.isna().sum().to_dict())
        for column, dtype in chunk.dtypes.items():
            result["dtypes"][column].add(str(dtype))

        digests = _hash_rows(chunk)
        db.executemany(
            "INSERT OR IGNORE INTO {} (digest) VALUES (?)".format(table_name),
            ((str(digest),) for digest in digests),
        )
        current_unique = db.execute(
            "SELECT COUNT(*) FROM {}".format(table_name)
        ).fetchone()[0]
        result["duplicate_rows"] += row_count - (current_unique - before_unique)
        before_unique = current_unique

        for column in ("open", "value", "is_raw"):
            if path.name == "raw_actuators.csv" and column in chunk.columns:
                counts = chunk[column].fillna("<NA>").astype(str).value_counts()
                result["category_counts"][column].update(counts.to_dict())

        for column in ("fk_iot_node", "fk_channel"):
            if column in chunk.columns:
                counts = chunk[column].fillna("<NA>").astype(str).value_counts()
                result["identifier_counts"][column].update(counts.to_dict())

        if timestamp_column is not None:
            parsed = pd.to_datetime(chunk[timestamp_column], errors="coerce")
            result["timestamp_parse_failures"] += int(parsed.isna().sum())
            valid = parsed.dropna()
            if not valid.empty:
                chunk_min, chunk_max = valid.min(), valid.max()
                if result["timestamp_min"] is None or chunk_min < result["timestamp_min"]:
                    result["timestamp_min"] = chunk_min
                if result["timestamp_max"] is None or chunk_max > result["timestamp_max"]:
                    result["timestamp_max"] = chunk_max

    result["unique_hashes"] = before_unique
    db.execute("DROP TABLE IF EXISTS {}".format(table_name))
    db.commit()
    return result


def _find_docs() -> list[Path]:
    if not DATA_ROOT.exists():
        return []
    return sorted(
        path
        for path in DATA_ROOT.rglob("*")
        if path.is_file()
        and path.name.lower() in {"readme.md", "data_dictionary.md"}
    )


def _state_transitions(profile: dict[str, Any]) -> str:
    counts = profile["category_counts"]
    lines: list[str] = []
    for column in ("open", "value", "is_raw"):
        if column in counts:
            values = sorted(counts[column].items(), key=lambda item: item[0])
            lines.append(
                "- `{}` value counts: {}".format(
                    column,
                    ", ".join(
                        "`{}` {:,}".format(value, count)
                        for value, count in values
                    ),
                )
            )
    if not lines:
        return "No recognized actuator state columns were present."
    lines.append(
        "- These are **record counts**, not time spent ON versus OFF. "
        "A duration-weighted state distribution requires ordered per-valve transitions."
    )
    return "\n".join(lines)


def compare_sensor_actuator_timestamps(chunk_size: int) -> dict[str, Any]:
    """Compare SUT sensor instants with irrigation-valve instants by sector."""
    sensor_exact: dict[str, set[int]] = defaultdict(set)
    sensor_minute: dict[str, set[int]] = defaultdict(set)
    sensor_path = SENSOR_DIR / "MEASUREMENT_all.csv"
    for chunk in pd.read_csv(sensor_path, chunksize=chunk_size):
        if not {"fk_iot_node", "measurement_date"}.issubset(chunk.columns):
            return {"available": False}
        node = chunk["fk_iot_node"].fillna("").astype(str)
        sector = node.str.extract(r"^SUT0*(\d+)$", expand=False)
        selected = sector.notna()
        if not selected.any():
            continue
        parsed = pd.to_datetime(
            chunk.loc[selected, "measurement_date"], errors="coerce"
        )
        valid = parsed.notna()
        sectors = sector.loc[selected].loc[valid].astype(str)
        exact = parsed.loc[valid].astype("int64")
        for zone, instant in zip(sectors, exact):
            key = int(instant)
            sensor_exact[zone].add(key)
            sensor_minute[zone].add(key // 60_000_000_000)

    actuator_exact: dict[str, set[int]] = defaultdict(set)
    actuator_minute: dict[str, set[int]] = defaultdict(set)
    actuator_path = ACTUATOR_DIR / "raw_actuators.csv"
    if not actuator_path.is_file():
        return {"available": False}
    for chunk in pd.read_csv(actuator_path, chunksize=chunk_size):
        if not {"fk_iot_node", "time"}.issubset(chunk.columns):
            return {"available": False}
        node = chunk["fk_iot_node"].fillna("").astype(str)
        sector = node.str.extract(r"^AIRR0*(\d+)$", expand=False)
        selected = sector.notna()
        if not selected.any():
            continue
        parsed = pd.to_datetime(chunk.loc[selected, "time"], errors="coerce")
        valid = parsed.notna()
        sectors = sector.loc[selected].loc[valid].astype(str)
        exact = parsed.loc[valid].astype("int64")
        for zone, instant in zip(sectors, exact):
            key = int(instant)
            actuator_exact[zone].add(key)
            actuator_minute[zone].add(key // 60_000_000_000)

    zones = sorted(set(sensor_exact) | set(actuator_exact))
    rows = []
    for zone in zones:
        rows.append(
            [
                zone,
                len(sensor_exact[zone]),
                len(actuator_exact[zone]),
                len(sensor_exact[zone] & actuator_exact[zone]),
                len(sensor_minute[zone] & actuator_minute[zone]),
            ]
        )
    return {
        "available": True,
        "rows": rows,
        "exact_total": sum(row[3] for row in rows),
        "minute_total": sum(row[4] for row in rows),
    }


def build_report(chunk_size: int = 100_000) -> str:
    if not SENSOR_DIR.is_dir() or not ACTUATOR_DIR.is_dir():
        raise FileNotFoundError(
            "Expected dataset directories at '{}' and '{}'.".format(
                SENSOR_DIR, ACTUATOR_DIR
            )
        )

    csv_paths = sorted(SENSOR_DIR.glob("*.csv")) + sorted(
        ACTUATOR_DIR.glob("*.csv")
    )
    if not csv_paths:
        raise FileNotFoundError("No CSV files found in the raw sensor/actuator folders.")

    file_stats = {path: path.stat().st_size for path in csv_paths}
    profiles: dict[Path, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="irrigation-audit-") as temp_dir:
        db_path = Path(temp_dir) / "row_hashes.sqlite3"
        db = sqlite3.connect(str(db_path))
        try:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("PRAGMA temp_store=MEMORY")
            for path in csv_paths:
                print("Inspecting {} ({:,} bytes)".format(path.name, file_stats[path]))
                profiles[path] = audit_csv(path, chunk_size, db)
        finally:
            db.close()

    all_file_rows = []
    profile_sections: list[str] = []
    for path in csv_paths:
        profile = profiles[path]
        all_file_rows.append(
            [
                str(path.relative_to(DATA_ROOT)).replace("\\", "/"),
                file_stats[path],
                profile["rows"],
                profile["timestamp_column"] or "not detected",
                profile["timestamp_min"],
                profile["timestamp_max"],
                profile["duplicate_rows"],
            ]
        )
        dtype_rows = [
            [
                column,
                ", ".join(sorted(profile["dtypes"].get(column, {"unknown"}))),
                profile["missing"].get(column, 0),
            ]
            for column in profile["columns"]
        ]
        category_text = []
        for column, counts in profile["category_counts"].items():
            values = ", ".join(
                "`{}` {:,}".format(value, count)
                for value, count in sorted(counts.items())
            )
            category_text.append("- `{}` counts: {}".format(column, values))
        category_section = (
            "\n".join(category_text)
            if category_text
            else "No actuator state/category columns collected for this file."
        )
        profile_sections.append(
            "### `{}`\n\n"
            "Columns: `{}`\n\n"
            "{}\n\n"
            "{}\n".format(
                str(path.relative_to(DATA_ROOT)).replace("\\", "/"),
                "`, `".join(profile["columns"]),
                _markdown_table(["Column", "Observed dtype(s)", "Missing"], dtype_rows),
                category_section,
            )
        )

    sensor_all = SENSOR_DIR / "MEASUREMENT_all.csv"
    if sensor_all not in profiles:
        raise FileNotFoundError(
            "Required starting file is missing: {}".format(sensor_all)
        )
    main_profile = profiles[sensor_all]
    main_preview = main_profile["first_rows"].to_string(
        index=False, max_cols=None, max_colwidth=40
    )
    main_missing_rows = [
        [column, main_profile["missing"].get(column, 0)]
        for column in main_profile["columns"]
    ]
    main_dtype_rows = [
        [
            column,
            ", ".join(sorted(main_profile["dtypes"].get(column, {"unknown"}))),
        ]
        for column in main_profile["columns"]
    ]

    docs = _find_docs()
    if docs:
        docs_text = "\n".join(
            "- `{}`".format(path.relative_to(DATA_ROOT)) for path in docs
        )
        docs_caveat = (
            "Documentation files were found. This automated report inventories "
            "their presence; the files should be read alongside these measurements."
        )
    else:
        docs_text = (
            "- No dataset `README.md` or `DATA_DICTIONARY.md` found in the "
            "supplied raw-data tree.\n"
            "- Project-level `data/README.md` exists, but documents the optional "
            "irrigation-demand ML contract, not these raw CSV exports."
        )
        docs_caveat = (
            "No dataset README/data dictionary was available under the supplied "
            "raw_sensor/ and raw_irrigation_actuators/ tree; units, semantics, "
            "and any undocumented cleaning assumptions cannot be independently verified."
        )

    actuator_path = ACTUATOR_DIR / "raw_actuators.csv"
    actuator_profile = profiles.get(actuator_path)
    if actuator_profile:
        state_text = _state_transitions(actuator_profile)
        open_counts = actuator_profile["category_counts"].get("open", Counter())
        total_states = sum(open_counts.values())
        if total_states:
            open_percent = 100.0 * open_counts.get("1", 0) / total_states
            closed_percent = 100.0 * open_counts.get("0", 0) / total_states
            state_text += (
                "\n- Record proportions: `open=1` {:.2f}%, `open=0` {:.2f}% "
                "(not duration-weighted class balance).".format(
                    open_percent, closed_percent
                )
            )
        node_counts = actuator_profile["identifier_counts"].get(
            "fk_iot_node", Counter()
        )
        valve_rows = [
            [key, count]
            for key, count in sorted(node_counts.items())
            if key.startswith("AIRR")
        ]
        node_table = _markdown_table(["Valve node", "Records"], valve_rows)
    else:
        state_text = "No `raw_actuators.csv` file found."
        node_table = "No valve node data available."

    alignment = compare_sensor_actuator_timestamps(chunk_size)
    if alignment["available"]:
        alignment_table = _markdown_table(
            [
                "Sector",
                "Unique soil-moisture sensor timestamps",
                "Unique valve timestamps",
                "Exact shared timestamps",
                "Shared timestamps at minute precision",
            ],
            alignment["rows"],
        )
        alignment_summary = (
            "Across sectors, **{:,} exact timestamp keys** and **{:,} "
            "minute-aligned timestamp keys** are shared between soil-moisture "
            "probe records (`SUT…`) and irrigation-valve records (`AIRR…`). "
            "This supports a timestamp join; minute-level matching is often "
            "more appropriate where sensor records have seconds.".format(
                alignment["exact_total"], alignment["minute_total"]
            )
        )
    else:
        alignment_table = "Could not compute: required timestamp or node columns were unavailable."
        alignment_summary = (
            "Timestamp joinability could not be established from the available "
            "columns/files."
        )

    sensor_interval_note = (
        "The script reports timestamp extent and parse failures. Raw sensor "
        "measurements are event-driven, so a single fixed interval is not assumed."
    )
    join_note = (
        "Sensor/actuator joinability can be assessed by timestamp ranges and "
        "matching timestamp keys. A temporal/as-of join by valve/sector requires "
        "verified node-to-sector mapping and explicit state carry-forward. "
        "Actuator timestamps that occur after a sensor observation must not be "
        "used to label a prediction at that observation time."
    )

    return f"""# Initial Raw Dataset Audit

Generated by `src/data/inspect_dataset.py` using chunk-based reads. Original CSV
files were read-only and not modified. No model was trained and no synthetic
records or labels were created.

## Files and dataset dimensions

{_markdown_table(["File (relative to data/raw/precision_irrigation)", "Bytes", "Records", "Timestamp column", "Minimum timestamp", "Maximum timestamp", "Duplicate rows (row-hash based)"], all_file_rows)}

Duplicate detection uses pandas' 64-bit row hashes stored in a temporary SQLite
database to support cross-chunk duplicate detection without retaining full
datasets in memory. Hash collisions are theoretically possible but highly
unlikely. Data type values are pandas' observed chunk dtypes; mixed-type columns
may therefore list more than one dtype.

## Per-file schemas, missingness, and categorical/state values

{''.join(profile_sections)}

## Primary sensor file: `raw_sensor/MEASUREMENT_all.csv`

- Dimensions: **{main_profile['rows']:,} records × {len(main_profile['columns'])} columns**
- Timestamp column: `{main_profile['timestamp_column']}`; range
  **{main_profile['timestamp_min']} to {main_profile['timestamp_max']}**
- Timestamp parse failures: **{main_profile['timestamp_parse_failures']:,}**
- Duplicate full rows: **{main_profile['duplicate_rows']:,}** (row-hash based)

### Column names and observed dtypes

{_markdown_table(["Column", "Observed pandas dtype(s)"], main_dtype_rows)}

### Missing values

{_markdown_table(["Column", "Missing count"], main_missing_rows)}

### First 10 records

```text
{main_preview}
```

## Actuator CSV files and records

Actuator state-related value counts from `raw_actuators.csv`:

{state_text}

### Irrigation valve node record counts

{node_table}

The `raw_measurements.csv` and `raw_nominal_flow_rates.csv` files are profiled
above as separate CSVs. The nominal flow-rate table describes declared rates;
it is not a direct measurement of delivered water.

## Sensor/actuator timestamp alignment

{join_note}

{alignment_summary}

{alignment_table}

{sensor_interval_note}

The common timestamp keys above were counted, but are **not proof of physical
causality**. Nearest-sensor lag is not calculated. Sensor observations can be
joined to the most recent prior valve state if ordering, sector mapping, and
state semantics are validated. A
contemporaneous event/measurement join can incorrectly label sensor readings
with valve transitions that occur later.

## Documentation availability

{docs_text}

{docs_caveat}

## Labels, leakage, and imbalance risks

- `raw_actuators.csv` contains valve state records (`open` and/or `value`).
  They can support deriving a valve-state label by sorting records per valve
  and carrying state forward until the next transition, but this is a derived
  state, not a row-by-row measured irrigation-demand target.
- Confirm what `is_raw` means and whether inferred/synthetic actuator records
  are reliable before using them as labels. Report classes separately for raw
  versus inferred transitions.
- A record-count ratio of open to closed actuator records is not a class
  balance of sensor-time labels. To assess label imbalance, first define the
  prediction interval and construct state-at-time labels; then count both
  samples and time-weighted ON/OFF durations per valve/sector.
- Do not use future valve transitions to label or feature an earlier sensor
  observation. If forecasting future irrigation, use a chronological split and
  purge rows around split boundaries according to the label horizon.
- Sensor rows from the same time and multiple nodes/sectors are correlated.
  Keep all observations at a timestamp on the same side of a time split; for
  transfer evaluation, also hold out entire sectors.
- The main sensor table may contain sensor types with different units and
  meaning. Filter/transform by node identifier (for example soil moisture
  probes) before modeling; do not treat the generic `value` column as a
  single homogeneous feature.

## Audit limits and next checks

- All CSV files were streamed in chunks of **{chunk_size:,}** rows.
- Missing counts and observed dtypes are file-level. The primary file's first
  10 rows are shown verbatim as parsed by pandas.
- No actual irrigation labels were written or added to the source files.
- Dataset-specific units, acquisition semantics, node-to-sector mapping,
  timestamp timezone, and the meaning of raw/inferred actuator events require
  dataset documentation or confirmation from the data provider.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Rows per pandas chunk (default: 100000).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORT_PATH,
        help="Markdown output path (default: project data/dataset_profile_report.md).",
    )
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be greater than zero")

    report = build_report(chunk_size=args.chunk_size)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print("Wrote audit report: {}".format(args.report))


if __name__ == "__main__":
    main()
