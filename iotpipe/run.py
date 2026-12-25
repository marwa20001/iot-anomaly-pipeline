"""End-to-end run: ingest NAB series into SQLite, detect online, evaluate, report.

    python -m iotpipe.run --db results/pipeline.sqlite
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from .detectors import EWMAChart, RollingZScore, WindowIsolationForest, run_detector
from .evaluate import evaluate
from .ingest import IngestStats, Store, clean, read_csv
from .nab import SERIES, fetch

PROBATION = 0.15  # NAB convention: first 15% of each series is for learning only


def build_detectors(samples_per_day: int, n: int):
    return [
        RollingZScore(window=samples_per_day, threshold=4.0),
        EWMAChart(alpha=2 / (samples_per_day + 1), threshold=4.0, warmup=samples_per_day // 2),
        WindowIsolationForest(window=12, train_size=int(PROBATION * n) - 12, quantile=0.995),
    ]


def plot(name, readings, windows, alerts_by_det, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot([r.ts for r in readings], [r.value for r in readings], lw=0.6, color="#555")
    for a, b in windows:
        ax.axvspan(a, b, color="#f4c542", alpha=0.3, lw=0)
    markers = {"rolling_zscore": ("v", "#1f77b4"), "ewma": ("o", "#2ca02c"), "isolation_forest": ("x", "#d62728")}
    top = max(r.value for r in readings)
    for k, (det, idx) in enumerate(alerts_by_det.items()):
        m, c = markers[det]
        ax.scatter([readings[i].ts for i in idx], [top * (1.02 + 0.04 * k)] * len(idx), marker=m, color=c, s=18, label=det)
    ax.set_title(f"{name}: labelled windows (yellow) and alerts")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="results/pipeline.sqlite")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    Path(args.db).unlink(missing_ok=True)
    store = Store(args.db)
    md = ["# NAB evaluation", "",
          "Alerts in the first 15% of each series (probationary period) are ignored. "
          "Precision = share of alerts inside a labelled window; recall = share of windows with at least one alert.", ""]
    summary = {}
    for name, (_, desc) in SERIES.items():
        path, windows, _ = fetch(name)
        stats = IngestStats()
        store.add_readings(clean(read_csv(path, name), stats))
        readings = store.readings(name)
        step = statistics.median((b.ts - a.ts).total_seconds() for a, b in zip(readings, readings[1:]))
        per_day = max(12, int(86400 / step))
        probation_end = readings[int(PROBATION * len(readings))].ts
        values = [r.value for r in readings]
        md += [f"## {name}", "", f"{desc}. {len(readings)} readings every {step / 60:.0f} min; "
               f"{len(windows)} labelled windows. Ingest: {stats.accepted} accepted of {stats.read} "
               f"({stats.bad_value} bad values, {stats.duplicate_or_out_of_order} duplicate or out-of-order).", "",
               "| Detector | Alerts | False positives | Windows found | Precision | Recall | F1 | Mean hours into window |",
               "|---|---|---|---|---|---|---|---|"]
        summary[name] = {}
        alerts_by_det = {}
        for det in build_detectors(per_day, len(readings)):
            hits = run_detector(det, values, cooldown=per_day // 2)
            for i, s in hits:
                store.add_alert(name, readings[i].ts, det.name, readings[i].value, s)
            res = evaluate([readings[i].ts for i, _ in hits], windows, probation_end)
            alerts_by_det[det.name] = [i for i, _ in hits if readings[i].ts >= probation_end]
            summary[name][det.name] = res
            d = res["mean_hours_into_window"]
            md.append(f"| {det.name} | {res['alerts']} | {res['false_positives']} | {res['windows_detected']}/{res['windows']} | "
                      f"{res['precision']:.2f} | {res['recall']:.2f} | {res['f1']:.2f} | {'-' if d is None else f'{d:.1f}'} |")
        store.conn.commit()
        png = out / f"{name}.png"
        plot(name, readings, windows, alerts_by_det, png)
        md += ["", f"![{name}]({png.name})", ""]
    md += ["## Averages over the four series", "", "| Detector | Precision | Recall | F1 |", "|---|---|---|---|"]
    for det in ["rolling_zscore", "ewma", "isolation_forest"]:
        p = statistics.mean(summary[s][det]["precision"] for s in summary)
        r = statistics.mean(summary[s][det]["recall"] for s in summary)
        f = statistics.mean(summary[s][det]["f1"] for s in summary)
        md.append(f"| {det} | {p:.2f} | {r:.2f} | {f:.2f} |")
    (out / "nab_report.md").write_text("\n".join(md) + "\n")
    (out / "nab_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
