from datetime import datetime, timedelta

import numpy as np
import pytest

from iotpipe.detectors import EWMAChart, RollingZScore, WindowIsolationForest, run_detector
from iotpipe.evaluate import evaluate
from iotpipe.ingest import IngestStats, Reading, Store, clean

T0 = datetime(2024, 1, 1)


def signal_with_spike(n=2000, spike_at=1500, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = 50 + 5 * np.sin(2 * np.pi * t / 288) + rng.normal(0, 0.5, n)
    x[spike_at : spike_at + 5] += 25
    return x


def test_clean_counts_and_filters():
    rows = [
        {"sensor": "s", "ts": "2024-01-01 00:00:00", "value": "1.5"},
        {"sensor": "s", "ts": "2024-01-01 00:05:00", "value": "abc"},
        {"sensor": "s", "ts": "not a date", "value": "2"},
        {"sensor": "s", "ts": "2024-01-01 00:05:00", "value": "nan"},
        {"sensor": "s", "ts": "2024-01-01 00:00:00", "value": "3"},  # duplicate time
        {"sensor": "s", "ts": "2024-01-01 00:10:00", "value": "1e12"},  # out of range
        {"sensor": "s", "ts": "2024-01-01 00:15:00", "value": "4"},
    ]
    st = IngestStats()
    out = list(clean(rows, st))
    assert [r.value for r in out] == [1.5, 4.0]
    assert (st.read, st.accepted, st.bad_value, st.bad_timestamp, st.duplicate_or_out_of_order, st.out_of_range) == (7, 2, 2, 1, 1, 1)


def test_store_roundtrip():
    s = Store()
    s.add_readings([Reading("a", T0 + timedelta(minutes=i), float(i)) for i in range(3)])
    s.add_readings([Reading("a", T0, 99.0)])  # duplicate key ignored
    assert [r.value for r in s.readings("a")] == [0.0, 1.0, 2.0]
    s.add_alert("a", T0, "ewma", 2.0, 5.5)
    assert s.alerts("a")[0][2] == "ewma"


@pytest.mark.parametrize("make", [
    lambda: RollingZScore(window=288),
    lambda: EWMAChart(alpha=0.01, warmup=200),
    lambda: WindowIsolationForest(window=12, train_size=800),
])
def test_detectors_find_spike_without_noise_alerts(make):
    x = signal_with_spike()
    alerts = run_detector(make(), x, cooldown=100)
    idx = [i for i, _ in alerts if i > 1000]
    assert any(1500 <= i <= 1510 for i in idx)
    assert len(idx) <= 5  # a 99.5% threshold allows a few false alarms


def test_cooldown_limits_repeats():
    x = signal_with_spike()
    x[1500:1600] += 25
    many = run_detector(RollingZScore(window=288), x, cooldown=1)
    few = run_detector(RollingZScore(window=288), x, cooldown=200)
    assert len(few) < len(many)


def test_evaluate():
    w = [(T0, T0 + timedelta(hours=10)), (T0 + timedelta(days=5), T0 + timedelta(days=6))]
    alerts = [T0 + timedelta(hours=2), T0 + timedelta(hours=3), T0 + timedelta(days=3), T0 - timedelta(days=9)]
    res = evaluate(alerts, w, probation_end=T0 - timedelta(days=1))
    assert res["alerts"] == 3 and res["false_positives"] == 1
    assert res["windows_detected"] == 1 and res["recall"] == 0.5
    assert res["precision"] == pytest.approx(2 / 3)
    assert res["mean_hours_into_window"] == pytest.approx(2.0)
    assert evaluate([], w)["f1"] == 0


def test_isolation_forest_batch_matches_streaming():
    x = signal_with_spike(1300, spike_at=1100)
    a = WindowIsolationForest(window=12, train_size=500)
    b = WindowIsolationForest(window=12, train_size=500)
    streamed = np.array([a.update(v) for v in x])
    batched = b.scores(x)
    assert np.allclose(streamed, batched)
