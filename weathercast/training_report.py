"""Summarise the stored training runs as Markdown (used to write section 5 of the report)."""

from __future__ import annotations

import pandas as pd

from .store.base import Store

ORDER = ["naive", "sarimax", "ridge", "random_forest", "lstm"]


def _fmt(value: float, digits: int = 3) -> str:
    return "n/a" if pd.isna(value) else f"{value:.{digits}f}"


def _label(family: str) -> str:
    """The incumbent model kept from an earlier run is stored as ``incumbent_<family>``."""
    return f"{family[len('incumbent_'):]} (kept)" if family.startswith("incumbent_") else family


def training_report(store: Store, top_features: int = 4) -> str:
    runs = store.read("training_runs", fresh=True)
    if runs.empty:
        return "No training run has been stored yet.\n"
    runs = runs.sort_values("event_time")
    summary = (runs.groupby("run_id")
               .agg(when=("event_time", "max"), reason=("reason", "first"),
                    version=("model_version", "first"), n_train=("n_train", "first"),
                    n_val=("n_val", "first"), val_start=("val_start", "min"),
                    val_end=("val_end", "max"), replaced=("replaced", "sum"))
               .sort_values("when"))
    lines = ["## Training runs", "",
             "| Run | Finished (UTC) | Reason | Version | Train rows | Validation rows | Champions replaced |",
             "|---|---|---|---|---|---|---|"]
    for run_id, r in summary.iterrows():
        lines.append(f"| {run_id} | {r.when:%Y-%m-%d %H:%M} | {r.reason} | {r.version} | "
                     f"{int(r.n_train)} | {int(r.n_val)} | {int(r.replaced)} |")
    latest = summary.index[-1]
    current = runs[runs["run_id"] == latest]
    r = summary.loc[latest]
    lines += ["", f"Latest run `{latest}` ({r.version}): validation window "
                  f"{r.val_start:%Y-%m-%d %H:%M} to {r.val_end:%Y-%m-%d %H:%M} UTC.", ""]

    families = [f for f in ORDER if f in set(current["family"])]
    families += sorted(f for f in set(current["family"]) if f not in ORDER
                       and not f.startswith("incumbent_"))
    metrics = list(dict.fromkeys(current["metric"]))
    champions = current[current["is_champion"] == 1].set_index("metric")
    lines += ["## Validation RMSE (bold = champion)", "",
              "| Metric | " + " | ".join(families) + " | Champion | Champion RMSE | vs naive |",
              "|---|" + "---|" * (len(families) + 3)]
    for metric in metrics:
        sub = current[current["metric"] == metric].set_index("family")
        champ = champions.loc[metric] if metric in champions.index else None
        cells = []
        for family in families:
            value = sub["rmse"].get(family, float("nan"))
            text = _fmt(value)
            if champ is not None and family == champ["family"]:
                text = f"**{text}**"
            cells.append(text)
        naive = sub["rmse"].get("naive", float("nan"))
        gain = ("n/a" if champ is None or pd.isna(naive) or naive == 0
                else f"{(1 - champ['rmse'] / naive) * 100:.1f}% lower")
        name = _label(champ["family"]) if champ is not None else "n/a"
        value = _fmt(champ["rmse"]) if champ is not None else "n/a"
        lines.append(f"| {metric} | " + " | ".join(cells) + f" | {name} | {value} | {gain} |")

    lines += ["", "## Champion MAE and R² with the baseline", "",
              "| Metric | Champion | Champion MAE | Naive MAE | Champion R² | Naive R² |",
              "|---|---|---|---|---|---|"]
    for metric in metrics:
        sub = current[current["metric"] == metric].set_index("family")
        if metric not in champions.index or "naive" not in sub.index:
            continue
        c, n = champions.loc[metric], sub.loc["naive"]
        lines.append(f"| {metric} | {_label(c['family'])} | {_fmt(c['mae'])} | {_fmt(n['mae'])} | "
                     f"{_fmt(c['r2'])} | {_fmt(n['r2'])} |")

    direction = current[current["metric"] == "wind_u"].set_index("family")["direction_mae"].dropna()
    if len(direction):
        lines += ["", "Wind direction mean circular error (degrees): "
                  + ", ".join(f"{_label(f)} {v:.1f}" for f, v in direction.sort_values().items()) + "."]

    explanations = store.read("explanations", fresh=True)
    if not explanations.empty:
        lines += ["", "## Strongest features of the champions (mean absolute SHAP)", "",
                  "| Metric | Family | Strongest features |", "|---|---|---|"]
        for metric in metrics:
            sub = explanations[(explanations["metric"] == metric)
                               & (explanations["is_champion"] == 1)]
            if sub.empty:
                continue
            run = sub.sort_values("run_id").iloc[-1]["run_id"]
            sub = sub[sub["run_id"] == run].sort_values("importance", ascending=False)
            lines.append(f"| {metric} | {sub.iloc[0]['family']} | "
                         + ", ".join(sub["feature"].head(top_features)) + " |")
    return "\n".join(lines) + "\n"
