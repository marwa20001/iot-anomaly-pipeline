"""Download Numenta Anomaly Benchmark series and their labelled anomaly windows."""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime
from pathlib import Path

BASE = "https://raw.githubusercontent.com/numenta/NAB/master/"
SERIES = {
    "machine_temperature": ("realKnownCause/machine_temperature_system_failure.csv",
                            "Industrial machine temperature sensor; known failures"),
    "ambient_temperature": ("realKnownCause/ambient_temperature_system_failure.csv",
                            "Office ambient temperature; known system failures"),
    "cpu_utilization": ("realKnownCause/cpu_utilization_asg_misconfiguration.csv",
                        "Cloud CPU utilisation; auto-scaling misconfiguration"),
    "nyc_taxi": ("realKnownCause/nyc_taxi.csv", "NYC taxi passengers per 30 min; holidays and a blizzard"),
}


def _get(rel: str, folder: Path) -> Path:
    path = folder / Path(rel).name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + rel, path)
    return path


def fetch(name: str, folder: Path = Path("data/raw")):
    rel, desc = SERIES[name]
    csv_path = _get("data/" + rel, folder)
    labels = json.loads(_get("labels/combined_windows.json", folder).read_text())
    windows = [(datetime.fromisoformat(a), datetime.fromisoformat(b)) for a, b in labels[rel]]
    return csv_path, windows, desc
