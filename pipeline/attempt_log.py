"""The login log (experiments/login_log.csv).

The first nine columns are the original ones, in the original order. Newer columns come
after them, and an older file is upgraded in place: existing rows keep their values and get
blanks in the new columns.
"""
import csv
import os
import threading
from pathlib import Path

ORIGINAL = ["time", "claimed_user", "attempt_type", "phrase", "transcript", "liveness", "spoof_score",
            "verify_score", "decision"]
ADDED = ["phrase_score", "replay_score", "replay_threshold", "replay_decision", "spoof_threshold", "verify_threshold",
         "aasist_windows", "aasist_config", "phrase_seconds", "speaker_seconds", "deepfake_seconds", "replay_seconds",
         "total_seconds", "mode", "reasons"]
COLUMNS = ORIGINAL + ADDED
_lock = threading.Lock()


def _upgrade(path: Path) -> None:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        if header == COLUMNS:
            return
        rows = list(reader)
    extra = [c for c in header if c not in COLUMNS]
    if extra:
        raise ValueError(f"{path.name} has unexpected columns: {', '.join(extra)}")
    # Write a full copy first, then swap it in, so a crash can't lose the log.
    temp = path.with_suffix(".tmp")
    with open(temp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, restval="")
        w.writeheader()
        w.writerows(rows)
    os.replace(temp, path)


def append(path: Path, row: dict) -> None:
    unknown = set(row) - set(COLUMNS)
    if unknown:
        raise ValueError(f"Unknown log columns: {', '.join(sorted(unknown))}")
    path = Path(path)
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size:
            _upgrade(path)
            with open(path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, COLUMNS, restval="").writerow(row)
        else:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, COLUMNS, restval="")
                w.writeheader()
                w.writerow(row)
