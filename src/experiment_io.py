"""Manage experiment paths, deterministic serialization, version checks and paired sampling
schedules.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/acceptance.json"
MANIFEST = ROOT / "data/manifest.jsonl"
FREEZE = ROOT / "data/freeze.json"


def encode(value):
    """Serialize one canonical JSON value and reject non-finite numbers."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def save(path, value):
    """Write a small configuration or checkpoint as readable UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


def read(path):
    """Load a single UTF-8 JSON document."""
    return json.loads(path.read_text(encoding="utf8"))


def lines(path):
    """Read a JSON Lines file and fail explicitly on malformed records."""
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def write_lines(path, rows):
    """Write a complete temporary prediction stream before replacing the destination file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write(encode(row) + "\n")
    temp.replace(path)


def table(path, rows):
    """Write metrics to CSV using the field order of the first row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    """Return the SHA-256 digest of a file for experiment version checks."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint():
    """Identify the shared protocol, public questions and split configuration by content."""
    return {
        str(path.relative_to(ROOT)): digest(path)
        for path in (CONFIG, MANIFEST, ROOT / "configs/experiment_plan.md")
    }


def frozen():
    """Reject changed task definitions before returning the configuration, manifest and version."""
    if read(FREEZE) != fingerprint():
        raise ValueError("协议或题面有变动，拒绝混用旧权重与结果")
    return read(CONFIG), lines(MANIFEST), digest(FREEZE)


def schedule(tasks, cfg, split, train_seed):
    """Yield the problem, draw index and deterministic seed shared across experimental settings."""
    for i, task in enumerate(tasks):
        if task["split"] != split:
            continue
        for draw in range(cfg["draws_per_problem"]):
            # Reserve a separate seed interval per scheduled draw. A and C intentionally share
            # these seeds.
            index = (train_seed * len(tasks) + i) * cfg["draws_per_problem"] + draw
            yield task, draw, cfg["sampling_seed"] + index * 2 * cfg["limit"]
