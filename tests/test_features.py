import numpy as np
import pandas as pd
import pytest

from weathercast.features import build_features, feature_columns
from weathercast.fusion import combine_sources, fuse, merge_raw, wind_components, wind_direction
from weathercast.impute import impute
from weathercast.sources.aqi import us_aqi

from conftest import synthetic_source


def test_wind_round_trip_and_vector_mean_across_north():
    u, v = wind_components(np.array([5.0]), np.array([300.0]))
    assert wind_direction(u, v)[0] == pytest.approx(300.0)
    base = synthetic_source(hours=3)
    raw = combine_sources({"openmeteo": base.assign(wind_dir=350.0),
                           "openweather": base.assign(wind_dir=10.0)})
    fused = fuse(raw)
    direction = wind_direction(fused["wind_u"], fused["wind_v"])
    # Averaging the degrees would give 180 (the opposite direction).
    assert np.allclose(np.minimum(direction, 360 - direction), 0, atol=1e-6)


def test_aqi_prefers_station_then_falls_back():
    base = synthetic_source(hours=3).assign(aqi=80.0)
    station = pd.DataFrame({"aqi": [150.0]}, index=base.index[:1])
    fused = fuse(combine_sources({"openmeteo": base, "aqicn": station}))
    assert list(fused["aqi"]) == [150.0, 80.0, 80.0]
    assert list(fused["aqi_source"]) == [1.0, 2.0, 2.0]


def test_merge_never_erases_observed_values():
    base = synthetic_source(hours=5)
    first = combine_sources({"openmeteo": base, "aqicn": base[["aqi"]]})
    second = combine_sources({"openmeteo": base.assign(temperature=99.0)})
    merged = merge_raw(first, second)
    assert (merged["openmeteo_temperature"] == 99.0).all()
    assert merged["aqicn_aqi"].notna().all()


def test_imputation_is_causal_and_flagged(raw):
    broken = raw.copy()
    broken.iloc[500:560] = np.nan
    broken = broken.drop(broken.index[800:802])
    filled = impute(fuse(broken))
    assert filled["temperature"].iloc[:900].notna().all()
    assert (filled["temperature_imputed"].iloc[500:560] == 1).all()
    assert (filled["precipitation"].iloc[500:560] == 0).all()
    assert filled["temperature"].iloc[501] == filled["temperature"].iloc[499]
    assert filled["temperature"].iloc[510] == filled["temperature"].iloc[486]
    # Cutting off the future must not change any filled value.
    truncated = impute(fuse(broken.loc[: filled.index[540]]))
    pd.testing.assert_series_equal(truncated["temperature"], filled["temperature"].iloc[:541],
                                   check_freq=False)


def test_targets_are_24h_ahead_and_newest_day_has_none(raw):
    features = build_features(raw)
    t = features.index[100]
    assert features.loc[t, "target_temperature"] == pytest.approx(
        features.loc[t + pd.Timedelta(hours=24), "temperature"])
    assert features["target_temperature"].iloc[-24:].isna().all()
    assert features["target_temperature"].iloc[:-24].notna().all()


def test_features_do_not_see_the_future(raw):
    cut = raw.index[-300]
    changed = raw.copy()
    changed.loc[changed.index > cut] = changed.loc[changed.index > cut] * 3 + 1
    before = build_features(raw).loc[:cut, feature_columns()]
    after = build_features(changed).loc[:cut, feature_columns()]
    pd.testing.assert_frame_equal(before, after)


def test_imputed_values_are_never_training_targets(raw):
    broken = raw.copy()
    broken.iloc[1000:1010, broken.columns.get_loc("openmeteo_aqi")] = np.nan
    features = build_features(broken)
    gap = broken.index[1000:1010]
    assert features.loc[gap - pd.Timedelta(hours=24), "target_aqi"].isna().all()


@pytest.mark.parametrize("pm25, expected", [(0, 0), (9.0, 50), (35.4, 100), (35.5, 101),
                                            (55.4, 150), (125.4, 200), (500, 500)])
def test_us_aqi_breakpoints(pm25, expected):
    assert us_aqi(pm25) == expected


def test_us_aqi_without_data():
    assert np.isnan(us_aqi())
