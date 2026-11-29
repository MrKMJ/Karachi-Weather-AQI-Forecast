# Agent evaluation (back-test)

Model version v1; forecasts regenerated for 28 Sep 2026 to 27 Nov 2026. Generated 27 Nov 2026 04:54 UTC by `python -m weathercast evaluate-agents`.

> The champions were *selected* on this same window, so accuracy figures are somewhat optimistic compared with live operation.

## Alert quality

59 complete forecast days. A hazard counts once per day. "Observed" means the same fixed rules applied to what actually happened. Naive = alerts raised from the previous day's values.

| hazard | observed days | model precision | model recall | exact severity | naive precision | naive recall |
|---|---|---|---|---|---|---|
| air_pollution | 35 | 83% | 86% | 93% | 85% | 83% |
| dry_air | 6 | 100% | 17% | 100% | 17% | 17% |
| heat | 3 | n/a | 0% | n/a | 33% | 33% |
| rain_likely | 5 | 100% | 20% | 100% | 60% | 60% |
| uv | 44 | 93% | 95% | 93% | 93% | 95% |
| **all** | 93 | 89% | 80% | | 82% | 82% |

Hazards neither forecast nor observed in this window (quality unmeasured): cold, daily_rain, heavy_rain, humid_heat, wind.

## Drift detection on real data

One check per day for 58 days (the live agent checks hourly but logs a persisting event once per cool-down).

| type | metric | days flagged | days checked |
|---|---|---|---|
| data | aqi | 5 | 58 |
| data | humidity | 5 | 58 |
| data | pm2_5 | 5 | 58 |
| data | precipitation | 0 | 58 |
| data | pressure | 12 | 58 |
| data | temperature | 0 | 58 |
| data | uv_index | 0 | 58 |
| data | wind_speed | 0 | 58 |
| model | aqi | 2 | 58 |
| model | humidity | 4 | 58 |
| model | precipitation | 0 | 58 |
| model | rain | 4 | 58 |
| model | temperature | 1 | 58 |
| model | uv_index | 4 | 58 |
| model | wind_speed | 3 | 58 |
| model | wind_u | 4 | 58 |
| model | wind_v | 2 | 58 |

## Drift detection on injected shifts

A constant offset (in training standard deviations) added to the last 7 days of one variable; share of weekly test windows in which that variable was flagged.

| variable | +0.5 std | +1.0 std | +2.0 std | threshold |
|---|---|---|---|---|
| aqi | 11% | 33% | 89% | 1.07 |
| pm2_5 | 11% | 44% | 100% | 0.88 |
| temperature | 89% | 100% | 100% | 0.52 |
| humidity | 44% | 78% | 100% | 0.89 |
| precipitation | 67% | 100% | 100% | 0.50 |
| uv_index | 56% | 100% | 100% | 0.50 |
| wind_speed | 22% | 89% | 100% | 0.80 |
| pressure | 89% | 100% | 100% | 0.57 |

## Wind direction

Mean circular error of the champion forecast for hours with wind ≥ 1 m/s: 22.8°.

## LLM calls

All 3 logged entries are `skipped_no_key`: no `GROQ_API_KEY` was configured, so **no LLM request has been made** and every alert and report used the deterministic template.
