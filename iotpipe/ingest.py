"""Ingestion: parse, validate and clean sensor readings, then store them in SQLite."""

from __future__ import annotations

import csv
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Iterator


@dataclass(frozen=True)
class Reading:
    sensor: str
    ts: datetime
    value: float


@dataclass
class IngestStats:
    read: int = 0
    accepted: int = 0
    bad_timestamp: int = 0
    bad_value: int = 0
    duplicate_or_out_of_order: int = 0
    out_of_range: int = 0


def read_csv(path, sensor: str, ts_col: str = "timestamp", value_col: str = "value") -> Iterator[dict]:
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            yield {"sensor": sensor, "ts": row.get(ts_col), "value": row.get(value_col)}


def clean(rows: Iterable[dict], stats: IngestStats, valid_range=(-1e9, 1e9)) -> Iterator[Reading]:
    """Drop rows with unparsable timestamps or values, out-of-range values,
    and duplicate or out-of-order timestamps per sensor (a stream only moves forward)."""
    last: dict[str, datetime] = {}
    lo, hi = valid_range
    for r in rows:
        stats.read += 1
        try:
            ts = datetime.fromisoformat(str(r["ts"]).strip())
        except (TypeError, ValueError):
            stats.bad_timestamp += 1
            continue
        try:
            v = float(r["value"])
            if math.isnan(v) or math.isinf(v):
                raise ValueError
        except (TypeError, ValueError):
            stats.bad_value += 1
            continue
        if not lo <= v <= hi:
            stats.out_of_range += 1
            continue
        s = r["sensor"]
        if s in last and ts <= last[s]:
            stats.duplicate_or_out_of_order += 1
            continue
        last[s] = ts
        stats.accepted += 1
        yield Reading(s, ts, v)


SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    sensor TEXT NOT NULL, ts TEXT NOT NULL, value REAL NOT NULL,
    PRIMARY KEY (sensor, ts)
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sensor TEXT NOT NULL, ts TEXT NOT NULL, detector TEXT NOT NULL,
    value REAL NOT NULL, score REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_sensor ON alerts(sensor, ts);
"""


class Store:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path)
        self.conn.executescript(SCHEMA)

    def add_readings(self, readings: Iterable[Reading], batch: int = 5000) -> int:
        n, buf = 0, []
        for r in readings:
            buf.append((r.sensor, r.ts.isoformat(sep=" "), r.value))
            if len(buf) >= batch:
                n += self._flush(buf)
        n += self._flush(buf)
        return n

    def _flush(self, buf):
        if not buf:
            return 0
        self.conn.executemany("INSERT OR IGNORE INTO readings VALUES (?, ?, ?)", buf)
        self.conn.commit()
        k = len(buf)
        buf.clear()
        return k

    def add_alert(self, sensor, ts, detector, value, score):
        self.conn.execute("INSERT INTO alerts (sensor, ts, detector, value, score) VALUES (?, ?, ?, ?, ?)",
                          (sensor, ts.isoformat(sep=" "), detector, value, float(score)))

    def readings(self, sensor: str) -> list[Reading]:
        cur = self.conn.execute("SELECT sensor, ts, value FROM readings WHERE sensor = ? ORDER BY ts", (sensor,))
        return [Reading(s, datetime.fromisoformat(t), v) for s, t, v in cur]

    def alerts(self, sensor: str | None = None, detector: str | None = None) -> list[tuple]:
        q, args = "SELECT sensor, ts, detector, value, score FROM alerts WHERE 1=1", []
        if sensor:
            q += " AND sensor = ?"
            args.append(sensor)
        if detector:
            q += " AND detector = ?"
            args.append(detector)
        return list(self.conn.execute(q + " ORDER BY ts", args))
