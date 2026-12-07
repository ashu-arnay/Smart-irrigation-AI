# ML dataset contract

The optional ML module looks for a CSV at `data/irrigation_dataset.csv`.
No dataset or trained model is included in this project. Training requires a
real, independently labeled dataset that passes structural validation. The
dashboard keeps ML predictions disabled until the current CSV passes those
checks and matches the dataset used by a saved model.

## Required columns

| Column | Meaning | Unit / valid range |
| --- | --- | --- |
| `soil_moisture` | Soil moisture at the observation time | Percent, 0–100 |
| `temperature` | Air temperature at the observation time | Degrees Celsius, 0–50 |
| `humidity` | Relative humidity at the observation time | Percent, 0–100 |
| `rainfall` | Accumulated rainfall for a consistent, declared observation window | Millimetres, 0–100 |
| `irrigation_demand_percent` | Independent observed or agronomist-verified irrigation demand | Percent, 0–100 |

The target must not be generated from the fuzzy engine, a rule table, or
synthetic demonstration data. Document the target definition, its source, and
how it was assigned before training. The rainfall accumulation window must be
consistent for every row and documented with the dataset; the CSV value alone
does not identify its time period.

## Split metadata and data quality

Include `field_id` when observations repeat for the same field. The trainer
will keep each field entirely in either the training or test partition and
requires at least three distinct field IDs. If a field identifier is
unavailable, include an ISO-formatted `timestamp`; the trainer then uses an
earlier-time training partition and a later-time test partition. The time
split keeps identical timestamps together and requires at least six distinct
timestamps. At least one of these columns is required and neither is used as a
model feature.

The structural validator requires at least 10 rows, numeric feature and target
values, input/target values within the ranges above, and no missing target
values. Missing environmental feature values are median-imputed inside each
training fold so test data cannot influence preprocessing. A structurally
valid small dataset can still produce unstable metrics; collect enough
independent field/season observations before interpreting results.

The current model is a regression model for demand percent. It compares a
Random Forest Regressor with a Decision Tree baseline using training-only
cross-validation, selects using validation MAE, then reports MAE and R² on a
separate group- or time-based test set. These metrics describe only the supplied
dataset and split; they do not establish performance on other farms or seasons.

After successful training, the selected pipeline and its evaluation metadata
are saved to `models/irrigation_demand.joblib`. That artifact is generated
locally and is not included in the repository.
