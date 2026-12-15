# Agent evaluation (back-test)

Model version v1; forecasts regenerated for 16 Oct 2026 to 15 Dec 2026. Generated 15 Dec 2026 10:26 UTC by `python -m weathercast evaluate-agents`.

> The champions were *selected* on this same window, so accuracy figures are somewhat optimistic compared with live operation.

## Alert quality

59 complete forecast days. A hazard counts once per day. "Observed" means the same fixed rules applied to what actually happened. Naive = alerts raised from the previous day's values.

| hazard | observed days | model precision | model recall | exact severity | naive precision | naive recall |
|---|---|---|---|---|---|---|
| air_pollution | 39 | 79% | 87% | 88% | 85% | 85% |
| dry_air | 6 | n/a | 0% | n/a | 17% | 17% |
| heat | 0 | n/a | n/a | n/a | 0% | n/a |
| rain_likely | 6 | 100% | 33% | 100% | 50% | 50% |
| uv | 28 | 93% | 96% | 100% | 93% | 96% |
| **all** | 79 | 85% | 80% | | 79% | 81% |

Hazards neither forecast nor observed in this window (quality unmeasured): cold, daily_rain, heavy_rain, humid_heat, wind.

## Drift detection on real data

One check per day for 58 days (the live agent checks hourly but logs a persisting event once per cool-down).

| type | metric | days flagged | days checked |
|---|---|---|---|
| data | aqi | 5 | 58 |
| data | humidity | 9 | 58 |
| data | pm2_5 | 4 | 58 |
| data | precipitation | 0 | 58 |
| data | pressure | 0 | 58 |
| data | temperature | 5 | 58 |
| data | uv_index | 0 | 58 |
| data | wind_speed | 0 | 58 |
| model | aqi | 4 | 58 |
| model | humidity | 2 | 58 |
| model | precipitation | 0 | 58 |
| model | rain | 3 | 58 |
| model | temperature | 5 | 58 |
| model | uv_index | 0 | 58 |
| model | wind_speed | 0 | 58 |
| model | wind_u | 3 | 58 |
| model | wind_v | 2 | 58 |

## Drift detection on injected shifts

A constant offset (in training standard deviations) added to the last 7 days of one variable; share of weekly test windows in which that variable was flagged.

| variable | +0.5 std | +1.0 std | +2.0 std | threshold |
|---|---|---|---|---|
| aqi | 11% | 44% | 78% | 1.08 |
| pm2_5 | 22% | 56% | 100% | 0.92 |
| temperature | 100% | 100% | 100% | 0.51 |
| humidity | 22% | 78% | 100% | 0.92 |
| precipitation | 67% | 100% | 100% | 0.50 |
| uv_index | 0% | 100% | 100% | 0.50 |
| wind_speed | 0% | 67% | 100% | 0.79 |
| pressure | 78% | 100% | 100% | 0.62 |

## Wind direction

Mean circular error of the champion forecast for hours with wind ≥ 1 m/s: 30.2°.

## LLM calls

2 requests, 100.0% successful.

| agent | model | status | calls | median latency (ms) |
|---|---|---|---|---|
| alert | openai/gpt-oss-120b | ok | 1 | 819 |
| report | openai/gpt-oss-120b | ok | 1 | 975 |

## Live operation

Graph runs: **3**, from 15 Dec 14:10 to 15 Dec 14:55 (Asia/Karachi). Forecast ledger: 720 rows from 3 runs.

| agent | decisions | most common decision |
|---|---|---|
| alert | 5 | used LLM messages (2) |
| drift | 3 | no drift (3) |
| forecast | 3 | issued 24-hour forecast (3) |
| report | 3 | published weather report (2) |

**Alerts issued:** 2.
- air_pollution: Air unhealthy for sensitive groups (new) x 2

**Weather reports published:** 2 (openai/gpt-oss-120b x 2).
**Drift events logged:** 0.

**Failures logged:** 3.
- aqicn.feed x 3: AQICN reading is stale (observed 2026-12-15 03:30 UTC)

## Live forecasts checked against what happened

No live forecast has reached its target hour yet.
