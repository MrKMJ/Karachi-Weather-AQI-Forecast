# Karachi 24-hour weather and air-quality forecasting

Forecasts six metrics for the next 24 hours (AQI, temperature, precipitation and rain
probability, humidity, UV index, wind speed and direction) with an automated feature pipeline,
four model families, and a LangGraph layer of four agents that forecast, raise alerts, write a
news-style report and watch for drift.

- **Dashboard:** https://karachi-weather-aqi.streamlit.app
- **Report:** [docs/REPORT.md](docs/REPORT.md) · [EDA](docs/EDA.md) ·
  [agent evaluation](docs/AGENT_EVALUATION.md)

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    OM[Open-Meteo]
    OW[OpenWeather]
    AQ[AQICN]
  end
  subgraph Hourly["GitHub Actions: hourly"]
    ING[Fetch, fuse, impute, engineer]
    G["LangGraph: Forecast → Alert → Drift → Report"]
  end
  subgraph Daily["GitHub Actions: daily and on drift"]
    TR[Train SARIMAX, Ridge, Random Forest, LSTM]
  end
  subgraph Hopsworks
    FS[(Feature Store: data, Forecast Ledger, logs)]
    MR[(Model Registry)]
  end
  Sources --> ING --> FS
  FS --> TR --> MR
  FS --> G --> FS
  MR --> G
  G -- drift --> TR
  FS --> UI[Streamlit dashboard]
```

## Run it locally

Needs Python 3.11 or 3.12. No API key is required: without keys the pipeline uses Open-Meteo,
stores data in `./data`, and the agents write template text instead of calling an LLM.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m weathercast backfill            # two years of history
python -m weathercast train               # roughly 7-12 minutes on a 2-core laptop
python -m weathercast hourly              # ingest and run the four agents
streamlit run dashboard/app.py
pytest
```

| Command | What it does |
|---|---|
| `backfill [--days N]` | Run the feature pipeline for past dates and create targets |
| `ingest` | Run the feature pipeline for the latest hours |
| `train [--reason R] [--no-shap]` | Train, compare with the champions, register if better, explain |
| `agents [--mode daily]` | Run the LangGraph agents |
| `hourly [--train-on-request]` | `ingest` then `agents`; optionally train locally on drift |
| `eda` | Write `docs/EDA.md` and figures |
| `evaluate-agents` | Back-test alerts and drift into `docs/AGENT_EVALUATION.md` |

## Credentials

Copy `.env.example` to `.env`. Each key switches one capability on:

| Variable | Get it at | Effect |
|---|---|---|
| `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT` | hopsworks.ai | Feature Store and Model Registry instead of local files |
| `OPENWEATHER_API_KEY` | openweathermap.org (free tier) | Current weather and pollution history |
| `AQICN_TOKEN` | aqicn.org/data-platform/token | Live station AQI (takes priority over modelled AQI) |
| `GROQ_API_KEY` | console.groq.com | LLM alert wording and weather report |
| `TEAM_WEBHOOK_URL` | Slack or Discord | Drift alerts to the team |

Install the Hopsworks client version that matches your Hopsworks server (this repository was
written against client 5.2). If the login fails with a version error, pin
`hopsworks[python]` to your server's major and minor version in both requirements files.

## Deploy

1. **Push** this repository to GitHub.
2. **Add secrets** under *Settings → Secrets and variables → Actions* (repository secrets, or secrets of an environment named `.env`, which the workflows use): `HOPSWORKS_API_KEY`,
   `HOPSWORKS_PROJECT`, `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `GROQ_API_KEY` and optionally
   `TEAM_WEBHOOK_URL`. Add the repository *variable* `HOPSWORKS_HOST` only if your account is not
   on the default host.
3. **First run:** *Actions → Train models → Run workflow* with `backfill_days = 730`.
4. **Check:** run *Hourly feature pipeline and agents* once by hand; both schedules then run on
   their own. GitHub may delay scheduled runs, and each run re-reads the last 72 hours so gaps
   heal. Scheduled workflows are disabled after 60 days without repository activity. As a
   fallback, each hourly run waits until seven minutes past the next hour and starts the next
   run itself (and starts training if none ran in 25 hours), so the pipeline keeps going even if
   GitHub skips its cron. This uses roughly one runner continuously, which is free on a public
   repository. Set the repository variable `HOURLY_CHAIN` to `off` to stop the chain.
5. **Dashboard:** on [share.streamlit.io](https://share.streamlit.io) create an app from this
   repository with entry point `dashboard/app.py`, Python 3.11, and the secrets from
   `.streamlit/secrets.toml.example`. Put the app URL at the top of this file.

## How the agents decide

| Agent | Runs | Decision logic |
|---|---|---|
| Forecast | hourly | Champion model per target on the newest 24 feature rows; every value goes to the Forecast Ledger |
| Alert | hourly | Fixed thresholds ([rules.py](weathercast/agents/rules.py)); a hazard is announced when new or escalated; LLM may reword, validated, with template fallback |
| Report | first run of each day, `--mode daily`, or a new alert | LLM article from a JSON fact sheet; rejected if it contains a number not in the facts; template fallback |
| Drift | hourly | Data drift: season-matched Wasserstein distance above a calibrated threshold. Model drift: 72-hour RMSE above 1.5× validation RMSE. Alerts the team and dispatches training at most once per 24 h |

All decisions, LLM prompts and responses, failures, drift events and forecasts are stored in
feature groups (see [schemas.py](weathercast/store/schemas.py)).

## Layout

```
weathercast/
  sources/     Open-Meteo, OpenWeather, AQICN adapters
  fusion.py impute.py features.py ingest.py     feature pipeline
  models/      SARIMAX, Ridge, Random Forest, LSTM
  train.py registry.py explain.py               training, registry, SHAP
  agents/      LangGraph graph and the four agents
  store/       Hopsworks and local backends
dashboard/     Streamlit app
tests/         offline tests on synthetic data
.github/workflows/   hourly, daily training, tests
docs/          report, EDA, agent evaluation
```
