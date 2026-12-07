# Deep Dataset Analysis — Precision Irrigation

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

| Node | Kind inferred from ID | Rows | Min | Median | Max | Negative | Zero | Outside candidate range | Median gap min | P95 gap min | Max gap h | Gaps >6h | Gaps >24h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SNPK00001_CE | electrical conductivity (value) | 15098 | 0.00 | 174.00 | 707.00 | 0 | 91 | 0 | 10.27 | 72.03 | 48.39 | 33 | 6 |
| SNPK00001_PH | pH (value) | 27643 | 1.80 | 6.60 | 8.30 | 0 | 0 | 65 | 10.27 | 10.32 | 46.18 | 15 | 5 |
| SNPK00002_CE | electrical conductivity (value) | 14101 | 0.00 | 46.00 | 529.00 | 0 | 4027 | 0 | 10.33 | 61.88 | 130.63 | 72 | 18 |
| SNPK00002_PH | pH (value) | 27597 | 3.00 | 6.40 | 8.00 | 0 | 0 | 0 | 10.33 | 10.35 | 24.78 | 15 | 1 |
| SNPK00003_CE | electrical conductivity (value) | 10615 | -32,768.00 | 52.00 | 32,512.00 | 435 | 3133 | 782 | 10.30 | 20.57 | 308.13 | 191 | 17 |
| SNPK00003_PH | pH (value) | 27556 | 3.00 | 6.20 | 77.00 | 0 | 0 | 258 | 10.30 | 10.33 | 48.47 | 35 | 5 |
| SNPK00004_CE | electrical conductivity (value) | 16160 | 0.00 | 266.00 | 959.00 | 0 | 28 | 0 | 10.28 | 61.87 | 25.01 | 22 | 2 |
| SNPK00004_PH | pH (value) | 27941 | 4.50 | 6.50 | 7.90 | 0 | 0 | 0 | 10.28 | 10.32 | 24.67 | 10 | 2 |
| SNPK00005_CE | electrical conductivity (value) | 12590 | -32,256.00 | 249.00 | 32,256.00 | 90 | 2648 | 147 | 10.28 | 20.57 | 211.49 | 162 | 15 |
| SNPK00005_PH | pH (value) | 26918 | 0.00 | 5.20 | 77.00 | 0 | 5 | 27 | 10.28 | 10.30 | 338.25 | 20 | 5 |
| SNPK00006_CE | electrical conductivity (value) | 1868 | 0.00 | 299.00 | 948.00 | 0 | 10 | 0 | 20.43 | 214.46 | 1,298.02 | 49 | 6 |
| SNPK00006_PH | pH (value) | 9480 | 3.00 | 4.40 | 7.70 | 0 | 0 | 0 | 10.22 | 10.25 | 1,298.02 | 8 | 3 |
| STE00001 | outside air temperature (value) | 19138 | 14.90 | 24.20 | 42.80 | 0 | 0 | 0 | 1.07 | 1.07 | 430.03 | 29 | 10 |
| STI00001 | inside air temperature (value) | 82951 | 11.90 | 26.40 | 51.40 | 0 | 0 | 0 | 1.07 | 1.08 | 43.56 | 3 | 1 |
| SUE00001 | outside relative humidity (value) | 19145 | 28.20 | 63.50 | 90.90 | 0 | 0 | 0 | 1.07 | 1.07 | 695.41 | 36 | 15 |
| SUI00001 | inside relative humidity (value) | 82950 | 19.90 | 59.10 | 97.20 | 0 | 0 | 0 | 1.07 | 1.08 | 7.76 | 2 | 0 |
| SUT00001 | soil moisture (humidity_percentage) | 10750 | -47.00 | 21.00 | 84.00 | 2584 | 1 | 2584 | 10.27 | 92.42 | 60.76 | 157 | 17 |
| SUT00002 | soil moisture (humidity_percentage) | 10487 | -46.00 | 18.00 | 92.00 | 3 | 1 | 3 | 10.33 | 103.20 | 141.29 | 106 | 17 |
| SUT00003 | soil moisture (humidity_percentage) | 10110 | -47.00 | 0.00 | 717.00 | 3 | 8541 | 170 | 10.30 | 103.36 | 180.70 | 177 | 11 |
| SUT00004 | soil moisture (humidity_percentage) | 10936 | -46.00 | 78.00 | 123.00 | 2 | 3 | 156 | 10.28 | 92.72 | 93.24 | 154 | 12 |
| SUT00005 | soil moisture (humidity_percentage) | 12170 | -50.00 | 65.00 | 112.00 | 243 | 556 | 306 | 10.28 | 51.33 | 211.49 | 160 | 12 |
| SUT00006 | soil moisture (humidity_percentage) | 819 | -49.00 | 82.00 | 200.00 | 11 | 9 | 121 | 61.06 | 766.47 | 1,298.02 | 118 | 4 |
| SV00001 | auxiliary/unknown from available metadata (value) | 9871 | 0.00 | 92.00 | 99.00 | 0 | 546 | 0 | 11.47 | 34.37 | 34.75 | 43 | 1 |

Monthly SUT summaries (descriptive, not a drift test):

| Probe | Month | Rows | Median | P05 | P95 | Negative readings | Zero readings | Outside candidate range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SUT00001 | 2025-02 | 81 | 50.00 | -43.00 | 69.00 | 5 | 1 | 5 |
| SUT00001 | 2025-03 | 165 | 47.00 | 25.00 | 60.80 | 0 | 0 | 0 |
| SUT00001 | 2025-04 | 170 | 47.00 | 25.00 | 60.00 | 0 | 0 | 0 |
| SUT00001 | 2025-05 | 347 | 47.00 | 27.00 | 61.00 | 0 | 0 | 0 |
| SUT00001 | 2025-06 | 1064 | 51.00 | 37.15 | 69.00 | 0 | 0 | 0 |
| SUT00001 | 2025-07 | 1558 | 24.00 | 23.00 | 63.00 | 0 | 0 | 0 |
| SUT00001 | 2025-08 | 4074 | 21.00 | 19.00 | 23.00 | 0 | 0 | 0 |
| SUT00001 | 2025-09 | 3291 | -20.00 | -20.00 | 20.00 | 2579 | 0 | 2579 |
| SUT00002 | 2025-02 | 271 | 48.00 | 28.00 | 64.00 | 3 | 1 | 3 |
| SUT00002 | 2025-03 | 561 | 48.00 | 36.00 | 63.00 | 0 | 0 | 0 |
| SUT00002 | 2025-04 | 348 | 47.00 | 34.00 | 60.00 | 0 | 0 | 0 |
| SUT00002 | 2025-05 | 433 | 45.00 | 26.60 | 61.00 | 0 | 0 | 0 |
| SUT00002 | 2025-06 | 372 | 40.00 | 31.00 | 46.00 | 0 | 0 | 0 |
| SUT00002 | 2025-07 | 1174 | 20.00 | 20.00 | 21.00 | 0 | 0 | 0 |
| SUT00002 | 2025-08 | 4064 | 18.00 | 16.00 | 20.00 | 0 | 0 | 0 |
| SUT00002 | 2025-09 | 3264 | 16.00 | 15.00 | 16.00 | 0 | 0 | 0 |
| SUT00003 | 2025-02 | 120 | 92.00 | 51.90 | 717.00 | 3 | 2 | 39 |
| SUT00003 | 2025-03 | 382 | 89.00 | 59.00 | 109.95 | 0 | 0 | 59 |
| SUT00003 | 2025-04 | 321 | 75.00 | 22.00 | 107.00 | 0 | 0 | 41 |
| SUT00003 | 2025-05 | 364 | 64.00 | 14.00 | 85.00 | 0 | 0 | 0 |
| SUT00003 | 2025-06 | 264 | 80.00 | 50.30 | 100.85 | 0 | 0 | 14 |
| SUT00003 | 2025-07 | 1242 | 0.00 | 0.00 | 91.00 | 0 | 1122 | 17 |
| SUT00003 | 2025-08 | 4133 | 0.00 | 0.00 | 0.00 | 0 | 4133 | 0 |
| SUT00003 | 2025-09 | 3284 | 0.00 | 0.00 | 0.00 | 0 | 3284 | 0 |
| SUT00004 | 2025-02 | 105 | 95.00 | 52.40 | 111.00 | 2 | 2 | 41 |
| SUT00004 | 2025-03 | 230 | 93.00 | 75.45 | 104.00 | 0 | 0 | 38 |
| SUT00004 | 2025-04 | 426 | 89.00 | 71.00 | 100.00 | 0 | 0 | 20 |
| SUT00004 | 2025-05 | 313 | 81.00 | 57.60 | 107.00 | 0 | 1 | 46 |
| SUT00004 | 2025-06 | 610 | 83.00 | 73.00 | 91.00 | 0 | 0 | 0 |
| SUT00004 | 2025-07 | 1736 | 80.00 | 68.00 | 91.00 | 0 | 0 | 10 |
| SUT00004 | 2025-08 | 4234 | 80.00 | 73.00 | 88.00 | 0 | 0 | 1 |
| SUT00004 | 2025-09 | 3282 | 60.00 | 55.00 | 69.00 | 0 | 0 | 0 |
| SUT00005 | 2025-02 | 149 | 69.00 | -46.00 | 82.60 | 36 | 1 | 36 |
| SUT00005 | 2025-03 | 1116 | 73.00 | 66.00 | 84.00 | 0 | 0 | 0 |
| SUT00005 | 2025-04 | 272 | 73.00 | 53.55 | 92.45 | 0 | 0 | 0 |
| SUT00005 | 2025-05 | 615 | 73.00 | 54.00 | 91.00 | 0 | 0 | 4 |
| SUT00005 | 2025-06 | 350 | 74.00 | 62.00 | 102.00 | 0 | 0 | 39 |
| SUT00005 | 2025-07 | 2250 | 70.00 | 54.00 | 98.00 | 1 | 0 | 7 |
| SUT00005 | 2025-08 | 4132 | 66.00 | 58.00 | 98.00 | 0 | 0 | 14 |
| SUT00005 | 2025-09 | 3286 | 4.00 | -1.00 | 41.00 | 206 | 555 | 206 |
| SUT00006 | 2025-02 | 132 | 97.50 | -43.45 | 172.60 | 11 | 1 | 63 |
| SUT00006 | 2025-03 | 235 | 89.00 | 64.00 | 110.30 | 0 | 0 | 53 |
| SUT00006 | 2025-04 | 295 | 77.00 | 27.10 | 94.30 | 0 | 0 | 2 |
| SUT00006 | 2025-05 | 156 | 68.50 | 3.00 | 94.00 | 0 | 7 | 3 |
| SUT00006 | 2025-07 | 1 | 0.00 | 0.00 | 0.00 | 0 | 1 | 0 |

### Soil-moisture −20 investigation

For `SUT00001`, the literal −20 value occurs **2,579 times** from 2025-09-06 01:51:24 to 2025-09-26 16:31:40, in 9 runs (run separation threshold: >15 minutes; longest run 635 readings). This is a repeated plateau/failure-like value, not one isolated observation. The same node has other negative values; these are outside the candidate 0–100% range. The candidate range is a physical interpretation of a percentage field, not a local dataset dictionary guarantee.

The primary file's first record for SUT00001 has `value=0` but
`humidity_percentage=-20`; consequently the generic `value` field should not be
used as soil moisture for SUT nodes. Profiles count all negative and
out-of-candidate-range values; raw measurements are not clipped or repaired.

### Minute-expanded sensor stream

`raw_measurements.csv` contains **6,034,225 rows** across
**23 nodes**: `486,672` rows have `is_raw=True`
and `5,547,553` have `is_raw=False`
(8.07% raw-flagged). It is minute-stamped. Its `is_raw` flag must be interpreted before using these rows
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

| State series | Role | Records | State changes | Change flagged raw | Change flagged non-raw | Observed ON h (<=90s gaps) | Observed OFF h (<=90s gaps) | Observed ON time % | Unobserved gap h | Gaps >90s | Complete contiguous ON episodes | Median ON episode min | Max ON episode min | ON starts raw | ON starts non-raw | OFF transitions raw | OFF transitions non-raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AFIRR00001#channel=1.0 | fertigation_channel | 314775 | 836 | 721 | 115 | 200.25 | 5,045.98 | 3.82 | 0.00 | 0 | 418 | 15.00 | 2,968.00 | 307 | 111 | 414 | 4 |
| AFIRR00001#channel=2.0 | fertigation_channel | 314676 | 470 | 415 | 55 | 143.13 | 5,101.45 | 2.73 | 0.00 | 0 | 235 | 15.00 | 2,968.00 | 181 | 54 | 234 | 1 |
| AFIRR00001#channel=3.0 | fertigation_channel | 314676 | 348 | 306 | 42 | 76.27 | 5,168.32 | 1.45 | 0.00 | 0 | 174 | 15.00 | 1,493.00 | 133 | 41 | 173 | 1 |
| AFIRR00001#channel=4.0 | fertigation_channel | 314773 | 302 | 271 | 31 | 46.32 | 5,199.88 | 0.88 | 0.00 | 0 | 151 | 15.00 | 197.00 | 120 | 31 | 151 | 0 |
| AFIRR00001#channel=5.0 | fertigation_channel | 56760 | 0 | 0 | 0 | 0.00 | 945.98 | 0.00 | 0.00 | 0 | 0 | — | — | 0 | 0 | 0 | 0 |
| AIRR00001 | irrigation_valve | 274321 | 608 | 406 | 202 | 1,292.67 | 3,279.33 | 28.27 | 0.00 | 0 | 304 | 19.00 | 4,369.00 | 152 | 152 | 254 | 50 |
| AIRR00002 | irrigation_valve | 280836 | 933 | 640 | 293 | 1,288.08 | 3,392.50 | 27.52 | 0.00 | 0 | 466 | 30.00 | 2,956.00 | 249 | 217 | 391 | 76 |
| AIRR00003 | irrigation_valve | 280922 | 395 | 192 | 203 | 1,623.13 | 3,058.88 | 34.67 | 0.00 | 0 | 197 | 72.00 | 5,406.00 | 95 | 102 | 97 | 101 |
| AIRR00004 | irrigation_valve | 342517 | 1962 | 1558 | 404 | 2,702.93 | 3,005.67 | 47.35 | 0.00 | 0 | 981 | 10.00 | 61,222.00 | 691 | 290 | 867 | 114 |
| AIRR00005 | irrigation_valve | 280836 | 3426 | 2782 | 644 | 1,126.22 | 3,554.37 | 24.06 | 0.00 | 0 | 1713 | 10.00 | 6,131.00 | 1226 | 487 | 1556 | 157 |
| AIRR00006 | irrigation_valve | 280852 | 444 | 236 | 208 | 782.62 | 3,898.23 | 16.72 | 0.00 | 0 | 222 | 8.00 | 4,945.00 | 150 | 72 | 86 | 136 |

The raw valve stream has 1,740,284 records; open-state record counts are
528,939, closed-state record counts 1,211,345.
These row counts are not duration proportions. Among valve rows,
`is_raw=True` occurs 278,453 times and `is_raw=False`
1,461,831 times. The transition profile distinguishes
state changes by the flag on the destination record; this establishes
correlation between flag and transitions, not provenance/physical reliability.
Across valves, observed ON-time shares range from about 16.7% (AIRR00006) to
47.3% (AIRR00004). This is a sampled-duration summary, not verified physical
valve status; it is more relevant to time-state prevalence than record counts,
but both require the state semantics to be confirmed before classification.

### Nominal flow-rate metadata

| Node | Channel | Nominal rate | Unit | Type |
| --- | --- | --- | --- | --- |
| AFIRR00001 | 1.0 | 1.32 | L/min | fertilizzante |
| AFIRR00001 | 2.0 | 1.32 | L/min | fertilizzante |
| AFIRR00001 | 3.0 | 1.32 | L/min | fertilizzante |
| AFIRR00001 | 4.0 | 1.32 | L/min | fertilizzante |
| AIRR00001 | __NA__ | 1.1 | L/min | campo |
| AIRR00002 | __NA__ | 1.1 | L/min | campo |
| AIRR00003 | __NA__ | 1.1 | L/min | campo |
| AIRR00004 | __NA__ | 1.1 | L/min | campo |
| AIRR00005 | __NA__ | 1.1 | L/min | campo |
| AIRR00006 | __NA__ | 1.1 | L/min | campo |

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

| Sensor ID | Same-suffix valve candidate | Sensor observations | Prior state <=2m | Fresh coverage % | ON among fresh % | Median state age min | P95 state age min |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SUT00001 | AIRR00001 | 10749 | 7384 | 68.69 | 13.18 | 0.72 | 28,951.03 |
| SUT00002 | AIRR00002 | 10485 | 7167 | 68.35 | 12.45 | 0.72 | 29,059.05 |
| SUT00003 | AIRR00003 | 10109 | 6795 | 67.22 | 10.86 | 0.73 | 29,267.60 |
| SUT00004 | AIRR00004 | 10936 | 10891 | 99.59 | 41.90 | 0.48 | 0.95 |
| SUT00005 | AIRR00005 | 12169 | 8836 | 72.61 | 19.30 | 0.68 | 28,220.74 |
| SUT00006 | AIRR00006 | 817 | 774 | 94.74 | 41.34 | 0.52 | 0.95 |

#### All sensor/valve pairs (fresh ON share and freshness)

| Sensor | Valve | Same suffix | ON among <=2m matches % | <=2m coverage % |
| --- | --- | --- | --- | --- |
| SUT00001 | AIRR00001 | yes | 13.18 | 68.69 |
| SUT00001 | AIRR00002 | no | 12.35 | 68.75 |
| SUT00001 | AIRR00003 | no | 17.05 | 68.76 |
| SUT00001 | AIRR00004 | no | 43.94 | 99.70 |
| SUT00001 | AIRR00005 | no | 15.91 | 68.75 |
| SUT00001 | AIRR00006 | no | 2.75 | 68.75 |
| SUT00002 | AIRR00001 | no | 11.03 | 67.52 |
| SUT00002 | AIRR00002 | yes | 12.45 | 68.35 |
| SUT00002 | AIRR00003 | no | 12.89 | 68.37 |
| SUT00002 | AIRR00004 | no | 43.18 | 99.50 |
| SUT00002 | AIRR00005 | no | 14.73 | 68.35 |
| SUT00002 | AIRR00006 | no | 6.81 | 68.36 |
| SUT00003 | AIRR00001 | no | 9.22 | 66.81 |
| SUT00003 | AIRR00002 | no | 10.52 | 67.22 |
| SUT00003 | AIRR00003 | yes | 10.86 | 67.22 |
| SUT00003 | AIRR00004 | no | 42.72 | 99.70 |
| SUT00003 | AIRR00005 | no | 14.23 | 67.22 |
| SUT00003 | AIRR00006 | no | 5.47 | 67.22 |
| SUT00004 | AIRR00001 | no | 11.73 | 68.97 |
| SUT00004 | AIRR00002 | no | 12.28 | 69.24 |
| SUT00004 | AIRR00003 | no | 14.99 | 69.25 |
| SUT00004 | AIRR00004 | yes | 41.90 | 99.59 |
| SUT00004 | AIRR00005 | no | 16.22 | 69.24 |
| SUT00004 | AIRR00006 | no | 5.18 | 69.24 |
| SUT00005 | AIRR00001 | no | 15.99 | 72.60 |
| SUT00005 | AIRR00002 | no | 13.76 | 72.61 |
| SUT00005 | AIRR00003 | no | 15.65 | 72.61 |
| SUT00005 | AIRR00004 | no | 43.67 | 99.61 |
| SUT00005 | AIRR00005 | yes | 19.30 | 72.61 |
| SUT00005 | AIRR00006 | no | 8.94 | 72.61 |
| SUT00006 | AIRR00001 | no | 36.12 | 92.17 |
| SUT00006 | AIRR00002 | no | 48.83 | 94.49 |
| SUT00006 | AIRR00003 | no | 44.83 | 94.74 |
| SUT00006 | AIRR00004 | no | 45.48 | 94.74 |
| SUT00006 | AIRR00005 | no | 40.54 | 94.49 |
| SUT00006 | AIRR00006 | yes | 41.34 | 94.74 |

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

| Soil probe | Unique observations | Days with data | Future point within 30m ±5m | Future point within 1h ±10m | Future point within 24h ±30m |
| --- | --- | --- | --- | --- | --- |
| SUT00001 | 10749 | 223 | 9,064/10,748 (84.33%) | 9,619/10,748 (89.50%) | 9,602/10,748 (89.34%) |
| SUT00002 | 10485 | 207 | 8,692/10,481 (82.93%) | 8,974/10,478 (85.65%) | 9,283/10,342 (89.76%) |
| SUT00003 | 10109 | 215 | 8,734/10,105 (86.43%) | 8,813/10,102 (87.24%) | 8,960/9,966 (89.91%) |
| SUT00004 | 10936 | 218 | 9,148/10,932 (83.68%) | 9,547/10,929 (87.35%) | 9,842/10,793 (91.19%) |
| SUT00005 | 12169 | 210 | 10,390/12,165 (85.41%) | 10,785/12,162 (88.68%) | 10,937/12,026 (90.94%) |
| SUT00006 | 817 | 93 | 124/816 (15.20%) | 189/816 (23.16%) | 339/816 (41.54%) |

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
