# Project report: 24-hour weather and air-quality forecasting for Karachi

Sections 2 to 4 (data, imputation, features, EDA) describe the local back-fill of 27 November
2026, which used the **Open-Meteo source only**. Sections 5 and 6 (models, explainability) report
the latest training run on Hopsworks (model v2, 15 December 2026), read back from the
`training_runs` and `explanations` feature groups by the *Training report* workflow. Section 7
(agents) uses the deployed system (Hopsworks, Groq, GitHub Actions and the public dashboard) as of
the evening of **15 December 2026**. Section 8 lists what is still unverified.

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

**Split and runs.** Two training runs are stored. Run 1 (model v1) was the first run after the
two-year back-fill, started by hand. Run 2 (model v2, 15:05 UTC on 15 December) was the nightly
schedule, which GitHub fired about 18 hours late. Both used about 16,000 hourly training rows
(15,993 and 15,994) and a 60-day validation window (1,440 labelled hours) after a 24-hour gap;
run 2's window starts one hour later (15 Oct 2026 10:00 to 14 Dec 2026 09:00 UTC). Champions are
not refitted on validation data. A new model replaces the incumbent for a metric only when it has
the lower validation RMSE. The figures below are run 2, the deployed v2, read from the
`training_runs` feature group.

**What v2 changed.** Almost nothing. Four champions were replaced (UV, wind v, AQI, rain
probability) by a retrained model of the *same family*, and five were kept (temperature, humidity,
wind speed, wind u, precipitation). Every champion family is the same as in v1, and every champion
RMSE is within 0.005 of its v1 value, a difference that comes mostly from the validation window
moving by one hour. The model that varies most between runs is the LSTM, which is retrained from a random start: its
new fit is worse than before for wind u (1.289 against 1.208 for the kept model), so the old LSTM
stayed. For humidity the new Ridge fit lost to the kept Ridge by 0.001. v2 is a refresh, not an
improvement.

### 5.1 Validation RMSE, run 2 (bold = best new model)

The model columns are the models fitted in run 2. The champion column is the model deployed for
that metric, which for a "kept" metric is an older fit, so its RMSE can differ slightly from
every model column.

| Metric | Naive | SARIMAX | Ridge | Random Forest | LSTM | Champion | Champion RMSE | vs naive |
|---|---|---|---|---|---|---|---|---|
| AQI | 20.238 | 20.382 | **14.083** | 15.813 | 16.118 | Ridge | 14.083 | 30.4% lower |
| Temperature (°C) | 1.314 | 1.415 | 1.279 | 1.285 | 1.280 | Ridge (kept) | 1.279 | 2.7% lower |
| Precipitation (mm) | 0.059 | 0.043 | 0.048 | 0.043 | 0.042 | LSTM (kept) | 0.042 | 29.0% lower |
| Rain probability | 0.139 | 0.109 | **0.105** | 0.106 | 0.106 | Ridge | 0.105 | 24.8% lower |
| Humidity (%) | 16.348 | 19.303 | 14.656 | 15.794 | 15.283 | Ridge (kept) | 14.655 | 10.4% lower |
| UV index | 0.181 | 0.269 | 0.210 | **0.165** | 0.186 | Random Forest | 0.165 | 9.1% lower |
| Wind speed (m/s) | 0.844 | 0.710 | 0.740 | 0.726 | 0.795 | SARIMAX (kept) | 0.710 | 15.9% lower |
| Wind u (m/s) | 1.351 | 1.307 | 1.247 | 1.232 | 1.289 | LSTM (kept) | 1.208 | 10.6% lower |
| Wind v (m/s) | 0.969 | 0.952 | **0.830** | 0.840 | 0.905 | Ridge | 0.830 | 14.4% lower |

For rain probability, Ridge, Random Forest and the LSTM are within 0.001 of each other.

### 5.2 Champion MAE and R², with the baseline

| Metric | Champion | Champion MAE | Naive MAE | Champion R² | Naive R² |
|---|---|---|---|---|---|
| AQI | Ridge | 10.050 | 14.744 | 0.559 | 0.090 |
| Temperature | Ridge (kept) | 1.000 | 1.018 | 0.911 | 0.905 |
| Precipitation | LSTM (kept) | 0.008 | 0.004 | 0.007 | -0.967 |
| Rain probability | Ridge | 0.021 | 0.019 | 0.059 | -0.667 |
| Humidity | Ridge (kept) | 11.778 | 11.531 | 0.620 | 0.527 |
| UV index | Random Forest | 0.065 | 0.069 | 0.993 | 0.991 |
| Wind speed | SARIMAX (kept) | 0.549 | 0.633 | 0.167 | -0.178 |
| Wind u | LSTM (kept) | 0.924 | 1.001 | 0.445 | 0.305 |
| Wind v | Ridge | 0.637 | 0.728 | 0.618 | 0.478 |

Wind direction mean circular error (wind ≥ 1 m/s): the deployed champions (LSTM u, Ridge v) 30.2°,
Random Forest 31.7°, LSTM 31.7°, Ridge 32.1°, naive 33.0°, SARIMAX 36.3°. The agent back-test (7.1)
measures 30.5° for the deployed direction forecast.

### 5.3 How to read these results

- Every champion beats the baseline on RMSE, the selection criterion. The champions are spread
  over four families (Ridge for five targets, LSTM for two, Random Forest and SARIMAX for one
  each), and the margins between the best two families are often small, so the choice for a
  given target is not firmly established.
- **AQI is the clearest gain**: RMSE is 30% below the baseline and R² is 0.56 against 0.09. The
  baseline is weaker here than in the earlier local run (RMSE 20.2 against 15.3), which suggests
  this window was harder for a "same as yesterday" rule.
- **Precipitation and rain have almost no demonstrated skill.** R² is near zero, and the
  baseline has the lower MAE for both because predicting exactly zero is usually right. The
  RMSE gain over the baseline is real but probably comes from hedging with small values rather
  than from locating rain. The number of rainy hours in this validation window was not read back
  from the store.
- Gains for temperature (2.7%) are small, and humidity MAE (11.78) is again no better than naive
  (11.53), although its RMSE and R² are.
- UV is nearly solved by the baseline (R² 0.991); Random Forest adds a small 9% RMSE gain.
- Wind speed is the weakest of the continuous targets (R² 0.17 for the champion), and SARIMAX is
  the champion for it. SARIMAX is otherwise the weakest family: it loses to the baseline on
  temperature, humidity and UV.
- Because the champion is chosen on the validation window, these scores are optimistic. There is
  no separate untouched test period. The live check in 7.4 is the first independent evidence,
  but it covers only 10 hours and is mixed: better than naive for AQI and wind speed, worse for temperature and wind v.

## 6. Explainability

SHAP is computed in every training run: TreeSHAP for Random Forest, LinearSHAP for Ridge and the
additive SARIMAX terms, GradientSHAP for the LSTM. Top features of the champions in the v2 run
(mean absolute SHAP):

| Metric | Champion | Strongest features |
|---|---|---|
| AQI | Ridge | 24-h change in PM2.5, season (`doy_cos`), 24-h change in AQI, ozone |
| Temperature | Ridge | season, temperature 48 h earlier, 24-h change in temperature, hour of day |
| Humidity | Ridge | ozone, season, current humidity, humidity 1 h earlier |
| UV index | Random Forest | 24-h change in UV, current UV, UV 48 h earlier, hour of day |
| Wind speed | SARIMAX | its error-memory term, then hour-versus-week and day-versus-week terms |
| Wind u | LSTM | season, current wind u, wind speed, pressure |
| Wind v | Ridge | season, current wind v, hour of day, wind v 1 h earlier |
| Precipitation | LSTM | wind speed, dew point, AQI, current rain |
| Rain probability | Ridge | 24-h mean pressure, pressure 6 h earlier, 24-h and 3-h mean UV |

These describe what moves the model's output, not physical causes. Ridge features are strongly
correlated, so credit is shared between related lags somewhat arbitrarily. Season and ozone
standing out for AQI, humidity and wind probably reflect the monsoon-to-winter cycle in a record
that covers only two seasons of each kind, rather than anything the model could use in a
different year. The precipitation rows (dew point, AQI) are the most likely to be noise, in line
with that target's lack of skill.

## 7. Agentic layer and its performance

Design: Forecast → Alert → Drift → Report (conditional) as nodes of one LangGraph graph. Shared
state is saved to the Forecast Ledger (`ledger_state`) between runs. A failing agent is logged and
the others still run. All forecasts, decisions, LLM calls, failures and drift events are stored.

The alert and drift figures in 7.1 and 7.2 are a **back-test** of the deployed model (v2, see
section 5) over 60 days, 16 October to 16 December 2026, produced by the *Evaluate agents*
workflow at 19:28 UTC on 15 December. Live operation (7.3 and 7.4) covers the first ten hours
after deployment ([full tables](AGENT_EVALUATION.md)). Back-tests use forecasts regenerated for
the past, and the champions were chosen on the same window, so they are somewhat optimistic.

### 7.1 Alert quality

| Hazard | Observed days | Precision | Recall | Naive precision / recall |
|---|---|---|---|---|
| Air pollution | 40 | 80% | 88% | 85% / 85% |
| UV | 28 | 93% | 96% | 93% / 96% |
| Dry air | 6 | none raised | 0% | 17% / 17% |
| Heat | 0 | none raised | n/a | 0% / n/a |
| Rain possible | 6 | 100% | 33% | 50% / 50% |
| **All** | 80 | **85%** | **80%** | 79% / 81% |

The model-based alerts are more precise overall than alerts built from yesterday's values (85%
against 79%) and about as complete (80% against 81%). The overall figure hides a split: for the
two frequent hazards, air pollution and UV, the model is no better than the naive rule. Its edge
comes from rain, where it is right whenever it speaks but misses two days in three. Both are poor
for **extremes**: regression models trained on squared error smooth peaks, so dry-air and rain
days are missed, and no dry-air alert was raised in 60 days. Where the model alerts correctly it
also gets the severity right (89% for air pollution, 100% for rain and UV). Quantile forecasts
for the alert thresholds are the natural next step. Cold, heavy rain, daily rainfall, humid heat
and strong wind did not occur, and heat did not occur in this window, so their quality is
unmeasured. The retrained v2 changed the day counts by one from the v1 back-test, which covered a window one day shorter.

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
| Temperature | 100% | 100% | 100% |
| Pressure | 78% | 100% | 100% |
| Precipitation | 67% | 100% | 100% |
| UV index | 0% | 100% | 100% |
| Wind speed | 0% | 67% | 100% |
| Humidity | 22% | 78% | 100% |
| PM2.5 | 22% | 56% | 100% |
| AQI | 11% | 44% | 78% |

Air-quality shifts are the hardest to see: a one-standard-deviation rise in AQI is caught in fewer
than half of the weekly windows, and even two standard deviations are missed in about one window
in five.

*Behaviour on real data* (58 daily checks, number of days each variable was flagged). Data drift:
humidity 9, temperature 5, AQI 5, PM2.5 4, and none for precipitation, pressure, UV index or wind
speed. Model drift: temperature 5, AQI 4, rain 3, humidity 2, wind u 2, wind v 2, and none for
precipitation, UV index or wind speed. No single variable was flagged on more than 9 of the 58
days (16%). The earlier local back-test, over a different 59-day window ending on 27 November,
flagged something on 32 of 58 days and was judged too sensitive. This window is noticeably
quieter, and pressure, which used to be flagged most, does not fire at all; part of the
difference may simply be the weather in the two windows, so the two runs should not be read as a
tuning result. The output lists flags per variable, so the number of days on which *any*
variable fired is not available; it lies between 9 and 42. If the real figure is near the top,
the 24-hour cool-down would still request an extra training run on many days, and requiring a flag to persist for 24 to
48 hours would be the first change to try, tuned on a period other than this one.

The trigger path (event logged, team alerted, one training request per cool-down) is covered by
an automated test with an injected +15 °C shift. **Live, the Drift Agent has run 8 times and
logged no drift events.** Live model drift needs 24 matured forecast hours per metric. Only 10
had matured by the evening of 15 December (see 7.4), so it could not yet judge any metric. The
first evaluation is due at about 09:00 UTC on 16 December.

### 7.3 LLM calls and failures

Groq has been live since the first deployed run (default model `openai/gpt-oss-120b`).

| Agent | Model | Calls logged | Succeeded | Median latency |
|---|---|---|---|---|
| Alert | openai/gpt-oss-120b | 1 | 1 | 819 ms |
| Report | openai/gpt-oss-120b | 2 | 2 | 959 ms |

All three logged requests succeeded; no rate limit, timeout, authentication error or rejected
(`invalid_output`) reply has occurred, and the second model and the templates have not yet been
needed in live operation. Three logged calls are far too few to estimate a failure rate.

**The log is incomplete.** The decisions log shows the Alert Agent using LLM wording twice and
three reports published by the model, so five requests were made, but only three are in
`llm_calls`. The Hopsworks job that stores that table failed at 09:30 UTC, and the two entries
it carried were lost. The calls themselves worked; the record of them did not. The write path now
waits for each storage job, and the third report was logged correctly afterwards, but the two
missing entries are not recoverable from the data store.

What automated tests with a simulated server verify: rate limits and timeouts are retried and then
moved to a second model; authentication errors are not retried; empty, malformed or ungrounded
replies are rejected and logged as `invalid_output`; every attempt is logged with prompt,
response, latency and status; failures also go to the failure log; and when every attempt fails
the template is used. The grounding check rejects any number that is not in the fact sheet. It
does not catch a correct number attached to the wrong quantity, or wrong wording without numbers.

### 7.4 Live operation so far

Eight graph runs, from 14:10 on 15 December to 00:13 on 16 December (Asia/Karachi). The first
four were started by hand and the last four by the self-starting chain (section 9); 1,920
forecast-ledger rows; 34 decisions logged.

| Agent | Decisions | What it did |
|---|---|---|
| Forecast | 8 | issued a 24-hour forecast each time |
| Alert | 10 | in 6 decisions one hazard was in the forecast but none was new or escalated |
| Drift | 8 | "no drift" each time |
| Report | 8 | published 3 reports, all written by the model; in 5 runs none was needed because one was already published that day and there was no new alert |

- **Alerts:** two records, both *air unhealthy for sensitive groups* (AQI peak 119 US AQI) and
  both marked new. Afterwards the same hazard stayed active and no further alert was issued; the
  dashboard shows it as one continuing advisory.
- **Failures logged:** 8, all the same: *AQICN reading is stale*, with observed times of 03:30,
  09:30, 10:30 and 12:30 UTC. The nearest station had not reported for several hours each time,
  so the 3-hour freshness rule discarded the reading and the AQI came from Open-Meteo. **AQICN has
  therefore not contributed a live value yet.** No OpenWeather failure was logged.
- **Forecasts checked against what happened.** Ten target hours have been observed so far (the
  first run's forecasts for the afternoon and evening of 15 December). Each hour is scored once,
  by its first forecast, the same rule the Drift Agent uses:

| Metric | Hours scored | Live RMSE | Naive RMSE | Better than naive? |
|---|---|---|---|---|
| AQI | 10 | 9.141 | 13.517 | yes |
| Temperature (°C) | 10 | 1.064 | 0.990 | no |
| Humidity (%) | 10 | 25.077 | 29.818 | yes |
| UV index | 10 | 0.052 | 0.057 | yes |
| Wind speed (m/s) | 10 | 0.450 | 0.792 | yes |
| Wind u (m/s) | 10 | 1.633 | 1.822 | yes |
| Wind v (m/s) | 10 | 1.754 | 1.446 | no |
| Precipitation (mm) | 10 | 0.001 | 0.000 | no (no rain fell) |
| Rain probability | 10 | 0.000 | 0.000 | no (no rain fell) |

  Ten hours of one afternoon is a very small sample: it shows the machinery works and nothing
  more. The model is ahead of the naive rule for AQI and wind speed and behind it for temperature
  and wind v. **Humidity looks worth watching.** Its live RMSE of 25.1 is 1.7 times its validation
  RMSE of 14.7, above the 1.5 threshold the Drift Agent uses, although it still beats the naive
  rule (29.8), so the afternoon may simply have been unusually hard to predict. The drift check
  needs 24 scored hours, so the Drift Agent cannot judge it before about 09:00 UTC on
  16 December. The dry weather meant precipitation and rain could not be tested.
- **Scheduler:** GitHub's own cron has been unreliable (section 8), so each hourly run now starts
  the next one itself. Four runs started that way (16:07, 17:07, 18:07 and 19:07 UTC); the first
  three had finished successfully when this was written and the fourth was still running.

## 8. Not yet verified

- **Live model drift:** needs 24 scored hours per metric and had 10, so it cannot have fired.
  The first evaluation is due at about 09:00 UTC on 16 December. Whether it flags humidity (live
  RMSE 1.7 times its validation RMSE on the first 10 hours), and whether the retraining request
  it would then make works end to end, is the next thing to observe.
- **Live accuracy** rests on 10 hours of one afternoon (7.4). It says nothing about rain, and
  little about anything else.
- **Failure handling in live operation:** no LLM call has failed, so retries and the second-model
  fallback have only been exercised by tests. The template fallback has been used live only
  before the key was added.
- **AQICN:** the integration ran but its reading was rejected as stale all 8 times, so a *used*
  AQICN reading has never been seen. **OpenWeather:** ran without a logged failure; its
  contribution to the fused values has not been checked.
- **Scheduled runs.** GitHub's cron fired four times in about 31 hours. Three of those runs
  failed because the secrets were not yet visible to the workflows, and the nightly training
  fired at 15:04 UTC on 15 December, about 18 hours after its 20:30 UTC slot, and succeeded
  (it produced model v2). The self-starting chain (section 9) has run every hour since 16:07
  UTC. It has not yet run through a night or a failure.
- Verified live on 15 December 2026: Hopsworks (feature groups, 730-day back-fill, registry,
  reads from the dashboard), Groq, the GitHub Actions workflows, the public dashboard at
  https://karachi-weather-aqi.streamlit.app, and a scheduled retraining (v2).
- The default Groq model IDs come from Groq's documentation as read on 27 November 2026; they
  worked on 15 December.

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
| The first GitHub Actions runs failed at the Hopsworks login: an unset repository variable reaches the job as an empty `HOPSWORKS_HOST`, which the client treats as a real host | Remove an empty `HOPSWORKS_HOST` before logging in; regression test added |
| The keys had been saved as secrets of a GitHub *environment* (`.env`), so jobs that did not name it saw them empty | The workflows now declare `environment: ".env"` |
| After deployment the dashboard showed no agent decisions or agent state although the runs succeeded. The Hopsworks jobs that move new rows into the offline store failed for `agent_decisions`, `ledger_state` and (once) `llm_calls` when several were started at the same moment | Every write now waits for its job, so they run one after another; the hourly job takes a few minutes longer. A *Store status* workflow reports each table's rows and last job state. The two `llm_calls` rows from the second run were lost |
| The Hopsworks client installed in CI (5.3.0) was newer than the backend (5.2.5) | Pin the client to 5.2.x |
| Streamlit Community Cloud defaults to Python 3.14, which the pinned packages do not support | Choose Python 3.11 in the app settings |
| GitHub's scheduled workflows ran four times in about 31 hours instead of hourly, and the nightly training came 18 hours late | A fallback scheduler: each hourly run waits until seven minutes past the next hour and starts the next run itself, and starts training if none ran in 25 hours (a `workflow_dispatch` made with the job's own token is allowed to start a run). The cron stays as a way to restart the chain, and a repository variable stops it |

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
