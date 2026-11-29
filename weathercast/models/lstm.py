"""Deep learning family: one multi-output LSTM (PyTorch).

The network reads the previous 48 hours and predicts all targets 24 hours ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from .. import config
from .common import Forecaster, clip

SEQUENCE = 48
INPUTS = ["aqi", "pm2_5", "pm10", "temperature", "humidity", "precipitation", "rain", "uv_index",
          "wind_speed", "wind_u", "wind_v", "pressure", "cloud_cover", "dew_point",
          "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
EARLY_STOP_HOURS = 30 * 24


class _Net(nn.Module):
    def __init__(self, n_inputs: int, n_outputs: int, hidden: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(hidden, n_outputs))

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :])


class LSTMForecaster(Forecaster):
    family = "lstm"

    def __init__(self, hidden: int = 48, max_epochs: int = 30, patience: int = 5) -> None:
        self.hidden, self.max_epochs, self.patience = hidden, max_epochs, patience
        self.targets: list[str] = []
        self.network: _Net | None = None

    # -- data -------------------------------------------------------------------
    def _windows(self, frame: pd.DataFrame, origins: pd.DatetimeIndex) -> np.ndarray:
        values = frame[INPUTS].ffill().bfill().to_numpy(dtype="float64")
        values = ((values - self.x_mean) / self.x_std).astype("float32")
        padded = np.concatenate([np.repeat(values[:1], SEQUENCE - 1, axis=0), values])
        windows = np.lib.stride_tricks.sliding_window_view(padded, SEQUENCE, axis=0)
        positions = frame.index.get_indexer(origins)
        # sliding_window_view puts the window axis last: (row, feature, step).
        return np.ascontiguousarray(windows[positions].transpose(0, 2, 1))

    def _raw_targets(self, frame: pd.DataFrame, origins: pd.DatetimeIndex) -> np.ndarray:
        columns = []
        for target in self.targets:
            y = frame.loc[origins, f"target_{target}"].to_numpy(dtype="float64")
            if target in config.DELTA_TARGETS:
                y = y - frame.loc[origins, target].to_numpy(dtype="float64")
            columns.append(y)
        return np.stack(columns, axis=1)

    # -- training ---------------------------------------------------------------
    def fit(self, frame, train_origins, targets) -> None:
        torch.manual_seed(42)
        self.targets = list(targets)
        usable = frame.loc[train_origins, INPUTS + [f"target_{t}" for t in targets]].dropna().index
        history = frame.loc[usable, INPUTS].to_numpy(dtype="float64")
        self.x_mean = history.mean(axis=0)
        self.x_std = np.where(history.std(axis=0) > 1e-8, history.std(axis=0), 1.0)

        cut = usable.max() - pd.Timedelta(hours=EARLY_STOP_HOURS)
        fit_index = usable[usable <= cut - pd.Timedelta(hours=config.HORIZON)]
        stop_index = usable[usable > cut]
        if len(fit_index) < 500:
            fit_index, stop_index = usable, usable[-200:]

        y_fit = self._raw_targets(frame, fit_index)
        self.y_mean = y_fit.mean(axis=0)
        self.y_std = np.where(y_fit.std(axis=0) > 1e-8, y_fit.std(axis=0), 1.0)

        def tensors(index):
            x = torch.from_numpy(self._windows(frame, index))
            y = torch.from_numpy(((self._raw_targets(frame, index) - self.y_mean) / self.y_std)
                                 .astype("float32"))
            return x, y

        x_fit, y_fit_t = tensors(fit_index)
        x_stop, y_stop = tensors(stop_index)
        network = _Net(len(INPUTS), len(targets), self.hidden)
        optimiser = torch.optim.AdamW(network.parameters(), lr=2e-3, weight_decay=1e-4)
        loss_function = nn.SmoothL1Loss(beta=1.0)

        best_loss, best_state, stale = float("inf"), None, 0
        for _ in range(self.max_epochs):
            network.train()
            for batch in torch.randperm(len(x_fit)).split(256):
                optimiser.zero_grad()
                loss = loss_function(network(x_fit[batch]), y_fit_t[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimiser.step()
            network.eval()
            with torch.no_grad():
                # Squared error here because models are compared on RMSE.
                stop_loss = float(torch.mean((network(x_stop) - y_stop) ** 2))
            if stop_loss < best_loss - 1e-4:
                best_loss, stale = stop_loss, 0
                best_state = {k: v.clone() for k, v in network.state_dict().items()}
            else:
                stale += 1
                if stale >= self.patience:
                    break
        network.load_state_dict(best_state)
        network.eval()
        self.network = network

    # -- inference ----------------------------------------------------------------
    def predict(self, frame: pd.DataFrame, origins: pd.DatetimeIndex, target: str) -> np.ndarray:
        column = self.targets.index(target)
        self.network.eval()
        with torch.no_grad():
            output = self.network(torch.from_numpy(self._windows(frame, origins))).numpy()
        values = output[:, column] * self.y_std[column] + self.y_mean[column]
        if target in config.DELTA_TARGETS:
            values = values + frame.loc[origins, target].to_numpy()
        return clip(target, values.astype("float64"))
