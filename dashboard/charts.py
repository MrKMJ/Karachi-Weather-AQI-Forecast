"""Plotly figure builders. Colours come from one colour-blind-checked palette."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

PALETTES = {
    "light": {"blue": "#2a78d6", "orange": "#eb6834", "muted": "#898781", "grid": "#e1e0d9",
              "ink": "#52514e", "ramp": ["#b7d3f6", "#5598e7", "#104281"],
              "diverging": ["#2a78d6", "#f0efec", "#e34948"]},
    "dark": {"blue": "#3987e5", "orange": "#d95926", "muted": "#898781", "grid": "#2c2c2a",
             "ink": "#c3c2b7", "ramp": ["#184f95", "#3987e5", "#cde2fb"],
             "diverging": ["#3987e5", "#383835", "#e66767"]},
}


def _layout(figure: go.Figure, p: dict, title: str, y_title: str = "", height: int = 300,
            legend: bool = False) -> go.Figure:
    figure.update_layout(
        title={"text": title, "font": {"size": 14}, "x": 0, "xanchor": "left"},
        height=height, margin={"l": 10, "r": 10, "t": 44 if not legend else 68, "b": 10},
        showlegend=legend, legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        font={"color": p["ink"]}, bargap=0.25, hovermode="closest")
    figure.update_xaxes(showgrid=False, linecolor=p["grid"], zeroline=False)
    figure.update_yaxes(title=y_title, gridcolor=p["grid"], zeroline=False)
    return figure


def forecast_line(observed: pd.Series, forecast: pd.Series, p: dict, title: str, unit: str):
    figure = go.Figure()
    for series, name, colour in ((observed, "Observed", p["blue"]),
                                 (forecast, "Forecast", p["orange"])):
        figure.add_trace(go.Scatter(x=series.index, y=series, name=name, mode="lines",
                                    line={"color": colour, "width": 2},
                                    hovertemplate="%{x|%a %H:%M}<br>%{y:.1f}<extra>" + name
                                    + "</extra>"))
    _layout(figure, p, title, unit, legend=True)
    figure.update_layout(hovermode="x unified")
    return figure


def bars(x, y, p: dict, title: str, unit: str, colour: str | None = None, height: int = 300,
         hover: str = "%{x}<br>%{y:.2f}<extra></extra>"):
    figure = go.Figure(go.Bar(x=x, y=y, marker={"color": colour or p["blue"], "cornerradius": 4},
                              hovertemplate=hover))
    return _layout(figure, p, title, unit, height=height)


def wind_direction(direction: pd.Series, p: dict):
    figure = go.Figure(go.Scatter(
        x=direction.index, y=direction, mode="markers",
        marker={"color": p["orange"], "size": 10, "symbol": "arrow",
                # Arrows point where the air is heading.
                "angle": (direction + 180) % 360},
        hovertemplate="%{x|%a %H:%M}<br>from %{y:.0f}°<extra></extra>"))
    _layout(figure, p, "Wind direction forecast (from)", "degrees")
    figure.update_yaxes(range=[-10, 370], tickvals=[0, 90, 180, 270, 360],
                        ticktext=["N", "E", "S", "W", "N"])
    return figure


def ranked(labels, values, p: dict, title: str, unit: str, highlight=None, threshold=None):
    """Horizontal bars; ``highlight`` marks which bars are emphasised."""
    colours = (p["blue"] if highlight is None
               else [p["blue"] if flag else p["muted"] for flag in highlight])
    figure = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker={"color": colours, "cornerradius": 4},
        hovertemplate="%{y}<br>%{x:.3f}<extra></extra>"))
    _layout(figure, p, title, height=max(220, 26 * len(labels) + 80))
    figure.update_xaxes(title=unit, showgrid=True, gridcolor=p["grid"])
    figure.update_yaxes(autorange="reversed", showgrid=False)
    if threshold is not None:
        figure.add_vline(x=threshold, line={"color": p["ink"], "width": 1},
                         annotation_text="threshold", annotation_position="top")
    return figure


def histogram(values: pd.Series, p: dict, title: str, unit: str):
    figure = go.Figure(go.Histogram(x=values, nbinsx=50, marker={"color": p["blue"]},
                                    hovertemplate="%{x}<br>%{y} hours<extra></extra>"))
    _layout(figure, p, title, "hours")
    figure.update_xaxes(title=unit)
    figure.update_layout(bargap=0.08)
    return figure


def series(values: pd.Series, p: dict, title: str, unit: str):
    figure = go.Figure(go.Scatter(x=values.index, y=values, mode="lines",
                                  line={"color": p["blue"], "width": 2},
                                  hovertemplate="%{x|%d %b %Y}<br>%{y:.2f}<extra></extra>"))
    return _layout(figure, p, title, unit)


def correlation(matrix: pd.DataFrame, p: dict):
    low, middle, high = p["diverging"]
    figure = go.Figure(go.Heatmap(
        z=matrix.values, x=matrix.columns, y=matrix.index, zmin=-1, zmax=1, xgap=2, ygap=2,
        colorscale=[[0, low], [0.5, middle], [1, high]],
        text=np.round(matrix.values, 2), texttemplate="%{text}",
        hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>"))
    _layout(figure, p, "Correlation between metrics", height=460)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def beeswarm(samples: pd.DataFrame, order: list, p: dict):
    """SHAP value of every sampled hour; colour shows whether the feature was low or high."""
    rng = np.random.default_rng(0)
    frame = samples[samples["feature"].isin(order)].copy()
    frame["row"] = frame["feature"].map({f: i for i, f in enumerate(order)})
    frame["row"] += rng.uniform(-0.28, 0.28, len(frame))
    frame["level"] = frame.groupby("feature")["feature_value"].rank(pct=True)
    low, middle, high = p["ramp"]
    figure = go.Figure(go.Scatter(
        x=frame["shap_value"], y=frame["row"], mode="markers",
        marker={"size": 8, "color": frame["level"], "cmin": 0, "cmax": 1,
                "colorscale": [[0, low], [0.5, middle], [1, high]],
                "colorbar": {"title": "feature value", "tickvals": [0.02, 0.98],
                             "ticktext": ["low", "high"]}},
        customdata=frame[["feature", "feature_value"]],
        hovertemplate="%{customdata[0]} = %{customdata[1]:.2f}<br>effect %{x:.3f}<extra></extra>"))
    _layout(figure, p, "How each feature moved individual forecasts",
            height=max(300, 32 * len(order) + 90))
    figure.update_yaxes(tickvals=list(range(len(order))), ticktext=order, autorange="reversed",
                        showgrid=False)
    figure.update_xaxes(title="SHAP value (effect on the forecast)", zeroline=True,
                        zerolinecolor=p["muted"])
    return figure
