"""Online anomaly detectors: each sees one value at a time, as on a live stream.

All detectors expose ``update(value) -> score`` and an alert threshold.
A ``cooldown`` (in samples) suppresses repeated alerts for the same incident.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from sklearn.ensemble import IsolationForest


class RollingZScore:
    """Distance from the rolling mean in rolling standard deviations."""

    def __init__(self, window: int, threshold: float = 4.0):
        self.window, self.threshold = window, threshold
        self.buf: deque = deque(maxlen=window)
        self.name = "rolling_zscore"

    def update(self, x: float) -> float:
        if len(self.buf) < max(10, self.window // 4):
            self.buf.append(x)
            return 0.0
        arr = np.fromiter(self.buf, float)
        sd = arr.std()
        score = abs(x - arr.mean()) / sd if sd > 1e-9 else 0.0
        self.buf.append(x)
        return float(score)


class EWMAChart:
    """Exponentially weighted mean and variance control chart."""

    def __init__(self, alpha: float = 0.02, threshold: float = 4.0, warmup: int = 50):
        self.alpha, self.threshold, self.warmup = alpha, threshold, warmup
        self.mean = None
        self.var = 0.0
        self.n = 0
        self.name = "ewma"

    def update(self, x: float) -> float:
        self.n += 1
        if self.mean is None:
            self.mean = x
            return 0.0
        diff = x - self.mean
        score = abs(diff) / math.sqrt(self.var) if self.var > 1e-12 and self.n > self.warmup else 0.0
        self.mean += self.alpha * diff
        self.var = (1 - self.alpha) * (self.var + self.alpha * diff * diff)
        return float(score)


class WindowIsolationForest:
    """Isolation forest on features of a short sliding window.

    Trained once on the first ``train_size`` samples (the probationary period
    in NAB terms); the alert threshold is the ``quantile`` of training scores.
    """

    def __init__(self, window: int, train_size: int, quantile: float = 0.995, seed: int = 0):
        self.window, self.train_size, self.quantile = window, train_size, quantile
        self.buf: deque = deque(maxlen=window)
        self.train_rows: list = []
        self.model = None
        self.threshold = math.inf
        self.seed = seed
        self.name = "isolation_forest"

    def _features(self):
        a = np.fromiter(self.buf, float)
        return [a[-1], a[-1] - a[-2], a[-1] - a.mean(), a.std(), a.max() - a.min()]

    def scores(self, values) -> np.ndarray:
        """Same result as calling ``update`` on each value, but scores the
        post-training part in one batch (the model is frozen after training)."""
        values = list(values)
        out = np.zeros(len(values))
        i = 0
        while i < len(values) and self.model is None:
            out[i] = self.update(values[i])
            i += 1
        if i >= len(values):
            return out
        start = i
        seq = np.concatenate([np.fromiter(self.buf, float), np.asarray(values[start:], float)])
        w = self.window
        win = np.lib.stride_tricks.sliding_window_view(seq, w)[-(len(values) - start):]
        feats = np.column_stack([win[:, -1], win[:, -1] - win[:, -2], win[:, -1] - win.mean(axis=1),
                                 win.std(axis=1), win.max(axis=1) - win.min(axis=1)])
        out[start:] = -self.model.score_samples(feats)
        self.buf.extend(values[-w:])
        return out

    def update(self, x: float) -> float:
        self.buf.append(x)
        if len(self.buf) < self.window:
            return 0.0
        f = self._features()
        if self.model is None:
            self.train_rows.append(f)
            if len(self.train_rows) >= self.train_size:
                X = np.array(self.train_rows)
                self.model = IsolationForest(n_estimators=200, random_state=self.seed).fit(X)
                train_scores = -self.model.score_samples(X)
                self.threshold = float(np.quantile(train_scores, self.quantile))
                self.train_rows = []
            return 0.0
        return float(-self.model.score_samples(np.array([f]))[0])


def run_detector(detector, values, cooldown: int) -> list[tuple[int, float]]:
    """Feed values through a detector; return (index, score) of alerts after cooldown."""
    if hasattr(detector, "scores"):
        scores = detector.scores(values)
    else:
        scores = [detector.update(x) for x in values]
    alerts, last = [], -10**9
    for i, s in enumerate(scores):
        if s > detector.threshold and i - last >= cooldown:
            alerts.append((i, s))
            last = i
    return alerts
