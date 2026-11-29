# Project report: 24-hour weather and air-quality forecasting for Karachi

Results in this report come from local runs on 27 November 2026 using the **Open-Meteo source
only**, the local storage backend and no LLM key. Section 8 lists what has not yet been run
against live services.

## 1. System overview

An hourly job fetches, fuses and stores observations and engineered features, then runs one
LangGraph graph with four agents. A daily job (also dispatched by the Drift Agent) trains four
model families and replaces a champion only when a challenger does better on the same validation
window. A Streamlit dashboard reads everything from the feature store. See the
[README](../README.md) for the architecture diagram and commands.

## 2. Data sources

| Source | Used for | Key | Nature of the data |
|---|---|---|---|
| Open-Meteo archive and forecast APIs | weather history and recent hours | none | numerical weather model / reanalysis |
| Open-Meteo air-quality API | US AQI, pollutants, UV index | none | atmospheric composition model |
| OpenWeather free tier | current weather; air-pollution history (AQI computed from PM2.5/PM10) | yes | model and station blend |
| AQICN | live AQI from the nearest station | yes | station measurement |

Back-fill: 17,540 hourly records from 26 Nov 2024 to 27 Nov 2026, giving 17,492 feature rows
(the first 48 hours are used up by lags).

**Fusion.** Every source value is stored in its own column. The fused value is: mean of sources
for temperature, humidity, pressure and cloud cover; vector mean for wind; Open-Meteo first for
precipitation and pollutants; AQICN, then Open-Meteo, then OpenWeather for AQI. An AQICN reading
older than 3 hours or from a station more than 100 km away is discarded. A later run never
overwrites an observed value with a missing one.

**Why Open-Meteo as well as the two required APIs.** AQICN's feed gives only the current reading
and OpenWeather's free tier gives no weather history or UV index, so neither can back-fill the
training set by itself.

## 3. Imputation

All filling is causal (past values only), on a complete hourly grid:

1. first 3 hours of a gap: carry the last value forward;
2. rest of a longer gap: same hour 1 to 3 days earlier;
3. otherwise: mean of that hour over the previous 14 days, then carry forward;
4. precipitation is filled with 0, because carrying rain forward would invent storms.

Each filled cell is flagged. An imputed value is **never used as a training or validation
target**. Wind is imputed as east-west and north-south components, not degrees. The two-year
back-fill ended with no missing weather or air-quality hours, so imputation currently matters
for live outages rather than for training; tests cover it.

## 4. Features, targets and EDA

157 features per hour: current values; lags of 1, 3, 6, 12, 24 and 48 hours; 3, 6 and 24-hour
rolling means; 24-hour standard deviation; changes over 1, 3 and 24 hours; 24-hour rainfall; and
hour, day, month, day-of-week with cyclical encodings. Targets are the observations 24 hours
ahead. The newest 24 rows have no target and are the rows used to forecast.

Main EDA findings ([full analysis](EDA.md)):

- **Temperature and UV** are highly periodic (24-hour autocorrelation 0.97 and 0.98), so the
  naive baseline is already very strong.
- **AQI** peaks in winter (December and January) and in the evening, falls with wind speed
  (r = -0.38) and has 0.73 autocorrelation at 24 hours.
- **Precipitation** is rare and heavily skewed (skew 29); 24-hour autocorrelation is only 0.06.
- **Wind** is mostly westerly (35%) and south-westerly (28%).
- Strong wind (≥ 10.8 m/s) never occurred in the record and temperature fell to 10 °C or below
  in only 5 hours.

## 5. Models

| Family | Specification |
|---|---|
| Statistical | SARIMAX(2,0,1)(0,1,1)[24], differencing done beforehand, two regressors describing how unusual the previous day was; fitted on the last 60 training days |
| Classical | Ridge (penalty chosen on the newest slice of training data) and Random Forest (100 trees, depth ≤ 14), one model per target |
| Deep learning | One multi-output LSTM (48 hidden units, 48-hour input), early-stopped on the newest slice of training data |
| Baseline | value observed 24 hours before the forecast hour |

For AQI, temperature, humidity, UV and wind, Ridge, Random Forest and LSTM learn the *change*
from the current value. Rain probability is a 0/1 target whose prediction is clipped to [0, 1]
(its RMSE² is the Brier score). Wind direction is derived from forecast u and v components.

**Split.** Training: 16,004 rows, 28 Nov 2024 to 25 Sep 2026. Validation: the following 1,440
labelled hours (60 days), after a 24-hour gap. Champions are not refitted on validation data.

### 5.1 Validation RMSE (bold = champion)

| Metric | Naive | SARIMAX | Ridge | Random Forest | LSTM | Champion vs naive |
|---|---|---|---|---|---|---|
| AQI | 15.264 | 15.118 | **11.929** | 13.404 | 13.905 | 21.9% lower |
| Temperature (°C) | 1.129 | 1.196 | **1.065** | 1.071 | 1.071 | 5.6% lower |
| Precipitation (mm) | 0.060 | 0.043 | 0.046 | 0.044 | **0.042** | 29.2% lower |
| Rain probability | 0.149 | 0.113 | 0.108 | 0.112 | **0.108** | 27.6% lower |
| Humidity (%) | 14.423 | 16.058 | **12.915** | 13.252 | 13.798 | 10.5% lower |
| UV index | 0.303 | 0.372 | 0.311 | **0.295** | 0.301 | 2.7% lower |
| Wind speed (m/s) | 0.841 | 0.780 | **0.727** | 0.736 | 0.772 | 13.6% lower |
| Wind u (m/s) | 1.188 | 1.135 | **1.014** | 1.076 | 1.132 | 14.6% lower |
| Wind v (m/s) | 0.941 | 0.935 | **0.783** | 0.815 | 0.857 | 16.8% lower |

### 5.2 Champion MAE and R², with the baseline

| Metric | Champion MAE | Naive MAE | Champion R² | Naive R² |
|---|---|---|---|---|
| AQI | 8.850 | 11.700 | 0.582 | 0.316 |
| Temperature | 0.815 | 0.848 | 0.915 | 0.905 |
| Precipitation | 0.008 | 0.005 | 0.010 | -0.976 |
| Rain probability | 0.030 | 0.022 | 0.057 | -0.800 |
| Humidity | 10.110 | 10.076 | 0.689 | 0.613 |
| UV index | 0.094 | 0.095 | 0.982 | 0.981 |
| Wind speed | 0.547 | 0.633 | 0.399 | 0.195 |
| Wind u | 0.765 | 0.895 | 0.593 | 0.442 |
| Wind v | 0.604 | 0.717 | 0.719 | 0.593 |

Wind direction mean circular error (wind ≥ 1 m/s): Ridge 22.8°, Random Forest 23.7°, LSTM 24.5°,
naive 25.8°, SARIMAX 28.6°. Scores for every model and run are in the `training_runs` feature
group and on the dashboard.

### 5.3 How to read these results

- Every champion beats the baseline on RMSE, the selection criterion.
- **Precipitation and rain have almost no demonstrated skill.** The validation window holds only
  18 rainy hours (3.7 mm in total), R² is near zero, and the baseline has lower MAE because
  predicting exactly zero is usually right.
- Gains for temperature and UV are small, and humidity MAE is no better than naive.
- SARIMAX is the weakest family: it loses to the baseline on temperature, humidity and UV.
- Because the champion is chosen on the validation window, these scores are optimistic. There is
  no separate untouched test period.

## 6. Explainability

SHAP is computed in every training run: TreeSHAP for Random Forest, LinearSHAP for Ridge and the
additive SARIMAX terms, GradientSHAP for the LSTM. Top features of the champions:

| Metric | Champion | Strongest features |
|---|---|---|
| AQI | Ridge | ozone, 24-h change in AQI, season, 24-h change in PM2.5 |
| Temperature | Ridge | season, hour of day, 24-h temperature variability |
| Humidity | Ridge | month, ozone, season, current humidity |
| UV index | Random Forest | 24-h change in UV, current UV, UV 48 h earlier |
| Wind speed | Ridge | pressure 48 h earlier, season, current wind speed |
| Rain probability | LSTM | wind speed, season, current rain |

These describe what moves the model's output, not physical causes. Ridge features are strongly
correlated, so credit is shared between related lags somewhat arbitrarily.

## 7. Agentic layer and its performance

Design: Forecast → Alert → Drift → Report (conditional) as nodes of one LangGraph graph. Shared
state is saved to the Forecast Ledger (`ledger_state`) between runs. A failing agent is logged and
the others still run. All forecasts, decisions, LLM calls, failures and drift events are stored.

The figures below are a **back-test** over 59 days, not live operation
([full tables](AGENT_EVALUATION.md)).

### 7.1 Alert quality

| Hazard | Observed days | Precision | Recall | Naive precision / recall |
|---|---|---|---|---|
| Air pollution | 35 | 83% | 86% | 85% / 83% |
| UV | 44 | 93% | 95% | 93% / 95% |
| Dry air | 6 | 100% | 17% | 17% / 17% |
| Heat | 3 | none raised | 0% | 33% / 33% |
| Rain possible | 5 | 100% | 20% | 60% / 60% |
| **All** | 93 | **89%** | **80%** | 82% / 82% |

The model-based alerts are more precise than alerts built from yesterday's values, but slightly
less complete. They are good for frequent hazards and poor for **extremes**: regression models
trained on squared error smooth peaks, so rare heat, dry-air and rain days are missed. Quantile
forecasts for the alert thresholds are the natural next step. Cold, heavy rain, daily rainfall,
humid heat and strong wind did not occur, so their quality is unmeasured.

Duplicate suppression: a hazard is announced when new or more severe; an episode ends after 6
hours of absence.

### 7.2 Drift detection

*Method.* Data drift: Wasserstein distance between the last 7 days and season-matched training
data, in training standard deviations, against a threshold set at the 95th percentile of the same
score inside the training data (minimum 0.5). Model drift: 72-hour RMSE of matured ledger
forecasts divided by validation RMSE (with a per-metric floor), threshold 1.5.

*Sensitivity to injected shifts* (share of test windows flagged):

| Variable | +0.5 std | +1 std | +2 std |
|---|---|---|---|
| Temperature | 89% | 100% | 100% |
| Pressure | 89% | 100% | 100% |
| Precipitation | 67% | 100% | 100% |
| UV index | 56% | 100% | 100% |
| Wind speed | 22% | 89% | 100% |
| Humidity | 44% | 78% | 100% |
| PM2.5 | 11% | 44% | 100% |
| AQI | 11% | 33% | 89% |

*Behaviour on real data* (58 daily checks): at least one data-drift flag on 20 days, at least one
model-drift flag on 20 days, either on 32 days. Pressure was flagged most (12 days), during the
monsoon-to-winter transition. **This is too sensitive to be a useful retraining trigger**: with
the 24-hour cool-down it would request an extra run on more than half of the days. Reasonable
changes are to require a flag to persist for 24 to 48 hours, exclude pressure from triggering, or
raise the model-drift ratio; these should be tuned on a period other than this one.

The trigger path (event logged, team alerted, one training request per cool-down) is covered by
an automated test with an injected +15 °C shift. The first live checks found no drift. Live model
drift needs 24 matured forecasts, so it had not yet been evaluated at the time of writing.

### 7.3 LLM calls and failures

**No LLM request has been made yet** (no `GROQ_API_KEY`). The live runs logged each skipped call
as `skipped_no_key` and published template text, so there are no live success rates, latencies or
failure counts to report.

What automated tests with a simulated server verify: rate limits and timeouts are retried and then
moved to a second model; authentication errors are not retried; empty, malformed or ungrounded
replies are rejected and logged as `invalid_output`; every attempt is logged with prompt,
response, latency and status; failures also go to the failure log; and when every attempt fails
the template is used. The grounding check rejects any number that is not in the fact sheet. It
does not catch a correct number attached to the wrong quantity, or wrong wording without numbers.

After adding the key, run the pipeline for a few days, then
`python -m weathercast evaluate-agents` to regenerate this section's figures.

## 8. Not yet verified

- **Hopsworks:** the backend is checked against the installed client's method signatures, but has
  not run against a live project. Expect to verify insert jobs, read-back and the registry.
- **OpenWeather, AQICN and Groq:** parsers and error handling are tested with sample payloads
  only.
- **GitHub Actions** workflows and the **public dashboard** have not been deployed.
- The default Groq model IDs come from Groq's documentation as read on 27 November 2026.

## 9. Issues met and how they were fixed

| Issue | Fix |
|---|---|
| The first back-fill had a 31-day weather gap: the forecast API returned nulls beyond about 60 past days | Use the archive API for anything older than 30 days, with a 5-day overlap |
| Ridge and Random Forest failed in the first full training run (target column selected twice) | Select the current value once; the other families had continued, and the failure was logged |
| The first SARIMAX (level model with a 24-hour lag regressor) lost to naive on every metric except precipitation (temperature RMSE 1.327 vs 1.129, AQI 17.49 vs 15.26). Likely cause: fitted on monsoon weeks, it pulled autumn forecasts back towards monsoon levels | Model the 24-hour change instead (temperature 1.196, AQI 15.12). This redesign was prompted by validation results |
| SARIMAX fitting took 451 s | Skip unused standard-error estimation and shorten the fit window (133 s) |
| "Rain likely" at 60% could never fire: the model never exceeded 40% on its training year | Threshold set to 20%, chosen on the training year (precision 0.88, recall 0.41 there) |
| The Hopsworks client needs pandas < 2.4, and its default Delta format needs a library not published for Windows | Pin versions; create Hudi feature groups |
| Older Llama models were listed as withdrawn from Groq's free tier | Default to `openai/gpt-oss-120b`, falling back to `openai/gpt-oss-20b` |

## 10. Limitations and next steps

- Training data are **model estimates, not measurements**. Adding AQICN changes the live AQI
  source while history stays modelled, which can shift the distribution; watch AQI drift and
  consider training on station values once enough accumulate.
- As specified, each forecast hour is predicted from the row 24 hours before it. The first hours
  ahead therefore ignore the newest observations and can jump away from them.
- One 60-day validation window in one season. Rolling-origin evaluation over a full year would be
  more reliable, particularly for monsoon rain.
- Champions are trained up to the start of the validation window, so they lag by about two months.
- The Forecast Ledger grows by 240 rows per hourly run and is read in full by the Drift Agent; a
  time filter or retention policy will be needed for long operation.
- GitHub's scheduler can delay hourly runs.
