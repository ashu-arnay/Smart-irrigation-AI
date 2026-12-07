# Smart Irrigation AI

A student project demonstrating fuzzy-logic irrigation recommendations and a
separate, data-driven soil-moisture forecast in a Streamlit dashboard. It is a
decision-support demo: it does not connect to live sensors or control irrigation
hardware.

## What it includes

- Fuzzy-logic irrigation demand and crop-specific water estimates, with
  configurable assumptions.
- A Streamlit dashboard for environmental scenarios and irrigation
  recommendations.
- An ML Prediction page that forecasts soil moisture approximately 24 hours
  ahead from historical sensor features.
- A reproducible training script that compares a Random Forest with a
  persistence baseline and selects using validation MAE.
- Tests for the fuzzy logic, irrigation decision engine, dataset preparation,
  and model training/prediction behavior.

The ML result is a **soil-moisture forecast**, not a verified irrigation
water-demand prediction. Sensor calibration and units have not been confirmed,
and long zero-reading periods remain a data-quality concern. Do not interpret
the reported metrics as validated field performance or operate irrigation
equipment from these recommendations.

## Requirements

- Python 3.10 or newer
- The prepared dataset at
  `data/processed/soil_moisture_forecasting.csv` (included in this project)

The original raw sensor exports are intentionally excluded from Git because of
their size. Rebuilding the prepared dataset requires obtaining those source
files separately.

## Install and run on Windows

Run these commands from the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/train_forecasting_model.py
python -m streamlit run dashboard/app.py
```

Training reads the prepared dataset and creates these local files:

- `models/soil_moisture_forecaster.joblib`
- `models/evaluation_results.json`

Those generated artifacts are excluded from Git. Run training after cloning
before using the ML Prediction page. The dashboard can still be opened without
the model, but forecasting will not be available until training succeeds.

## Tests

```powershell
python -m unittest discover -s tests
```

## Training results from the prepared dataset

The current recorded test-set results are:

| Predictor | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 4.178 | 9.089 | 0.880 |
| Persistence baseline | 1.165 | 3.806 | 0.979 |

Validation selected the persistence baseline, which performed better than the
Random Forest on this dataset. These are dataset-specific results and should be
recomputed by running the training script; they are not evidence of
field-validated forecasting accuracy.

## Project structure

```text
dashboard/app.py                     Streamlit dashboard
src/fuzzy_logic.py                   Fuzzy inference engine
src/irrigation.py                    Crop-adjusted irrigation recommendations
src/ml/build_forecasting_dataset.py  Prepared forecasting dataset builder
src/train_forecasting_model.py       Model training and evaluation
data/processed/                      Prepared forecasting data
data/analysis/                       Dataset and ML audit reports
tests/                               Automated tests
models/                              Local generated model artifacts
```
