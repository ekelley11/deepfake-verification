"""Attack evaluation: results table + score chart from the app's login log.

Usage (from the repo root):
    .venv\\Scripts\\python scripts/analyze_results.py

Reads experiments/login_log.csv, re-applies the CURRENT thresholds in
pipeline/config.py (so old rows are judged consistently), and writes:
    experiments/results.md       table for the README / slides
    experiments/score_chart.png  every attempt's scores vs. the thresholds
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.config import LOG_FILE, SPOOF_THRESHOLD, VERIFY_THRESHOLD  # noqa: E402

TYPES = ["Genuine", "Impostor", "L1 Replay", "L2 AI clone"]
RENAME = {"Other": "Impostor"}  # older log rows used "Other" for impostors
COLORS = {"Genuine": "#2a7a52", "Impostor": "#257de0", "L1 Replay": "#f47230", "L2 AI clone": "#6a4ce2"}
INK, INK_2, GRID, AXIS, GOLD = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b8860b"


def load_rows() -> list[dict]:
    rows = []
    for r in csv.DictReader(open(LOG_FILE, newline="")):
        r["type"] = RENAME.get(r["attempt_type"], r["attempt_type"])
        r["spoof"] = float(r["spoof_score"])
        r["verify"] = float(r["verify_score"])
        r["live_ok"] = r["liveness"] != "fail"  # "pending" rows predate the Whisper check
        r["spoof_ok"] = r["spoof"] >= SPOOF_THRESHOLD
        r["verify_ok"] = r["verify"] >= VERIFY_THRESHOLD
        r["accepted"] = r["live_ok"] and r["spoof_ok"] and r["verify_ok"]
        rows.append(r)
    return rows


def results_table(rows: list[dict]) -> str:
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    lines = [
        f"Thresholds: speaker match >= {VERIFY_THRESHOLD:.2f}, AASIST bona fide >= {SPOOF_THRESHOLD:+.2f}, "
        "liveness = Whisper heard the phrase.\n",
        "| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in [t for t in TYPES if t in by_type] + [t for t in by_type if t not in TYPES]:
        rs = by_type[t]
        acc = sum(r["accepted"] for r in rs)
        caught = Counter()
        for r in rs:
            caught["live"] += not r["live_ok"]
            caught["spoof"] += not r["spoof_ok"]
            caught["verify"] += not r["verify_ok"]
        lines.append(
            f"| {t} | {len(rs)} | {acc} | {len(rs) - acc} | {caught['live']} | {caught['spoof']} | {caught['verify']} |"
        )
    lines.append("\nA rejected attempt can be caught by more than one check.")
    lines.append("\n| Attempt | Speaker match (min / median / max) | Deepfake score (min / median / max) |")
    lines.append("|---|---|---|")
    for t in [t for t in TYPES if t in by_type]:
        v = [r["verify"] for r in by_type[t]]
        s = [r["spoof"] for r in by_type[t]]
        lines.append(
            f"| {t} | {min(v):.2f} / {np.median(v):.2f} / {max(v):.2f} "
            f"| {min(s):+.2f} / {np.median(s):+.2f} / {max(s):+.2f} |"
        )
    return "\n".join(lines) + "\n"


def strip(ax, rows, key, threshold, title, xlabel):
    types = [t for t in TYPES if any(r["type"] == t for r in rows)]
    rng = np.random.default_rng(0)
    for i, t in enumerate(types):
        vals = np.array([r[key] for r in rows if r["type"] == t])
        y = i + rng.uniform(-0.18, 0.18, len(vals))
        ax.scatter(vals, y, s=64, color=COLORS.get(t, INK_2), edgecolor="white", linewidth=1.5, zorder=3)
    ax.axvline(threshold, color=GOLD, linestyle=(0, (4, 3)), linewidth=2, zorder=2)
    ax.text(threshold, len(types) - 0.45, f"  threshold {threshold:g}", color=INK, fontsize=10, va="bottom")
    ax.set_yticks(range(len(types)))
    ax.set_yticklabels([f"{t}  (n={sum(r['type'] == t for r in rows)})" for t in types], color=INK, fontsize=11)
    ax.set_ylim(len(types) - 0.4, -0.6)
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.tick_params(axis="x", colors=INK_2, labelsize=10)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=1, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def main() -> None:
    if not LOG_FILE.exists():
        sys.exit(f"No log at {LOG_FILE}. Run the app and log some attempts first.")
    rows = load_rows()
    table = results_table(rows)
    out_md = LOG_FILE.parent / "results.md"
    out_md.write_text(table, encoding="utf-8")
    print(table)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), dpi=150)
    strip(axes[0], rows, "verify", VERIFY_THRESHOLD, "Speaker match: is it the right person?",
          "ECAPA-TDNN cosine similarity to the claimed user's voiceprint  (higher = more similar; pass at or right of the line)")
    strip(axes[1], rows, "spoof", SPOOF_THRESHOLD, "Deepfake check: is it real speech?",
          "AASIST bona fide score  (higher = more likely real; pass at or right of the line)")
    fig.tight_layout(h_pad=3)
    out_png = LOG_FILE.parent / "score_chart.png"
    fig.savefig(out_png, facecolor="white")
    print(f"Wrote {out_md.relative_to(ROOT)} and {out_png.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
