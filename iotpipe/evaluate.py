"""Window-based evaluation against Numenta Anomaly Benchmark (NAB) labels.

NAB marks each known anomaly with a window around it. An alert inside a
window is a true positive (only the first alert per window counts toward
recall); alerts outside every window are false positives.
"""

from __future__ import annotations

from datetime import datetime


def evaluate(alert_times: list[datetime], windows: list[tuple[datetime, datetime]],
             probation_end: datetime | None = None) -> dict:
    if probation_end is not None:
        alert_times = [t for t in alert_times if t >= probation_end]
    hit = [False] * len(windows)
    delay_hours = [None] * len(windows)
    tp_alerts = fp = 0
    for t in alert_times:
        inside = [i for i, (a, b) in enumerate(windows) if a <= t <= b]
        if inside:
            tp_alerts += 1
            i = inside[0]
            if not hit[i]:
                hit[i] = True
                delay_hours[i] = (t - windows[i][0]).total_seconds() / 3600
        else:
            fp += 1
    detected = sum(hit)
    n_alerts = len(alert_times)
    precision = tp_alerts / n_alerts if n_alerts else 0.0
    recall = detected / len(windows) if windows else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    delays = [d for d in delay_hours if d is not None]
    return {
        "alerts": n_alerts,
        "false_positives": fp,
        "windows": len(windows),
        "windows_detected": detected,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_hours_into_window": sum(delays) / len(delays) if delays else None,
    }
