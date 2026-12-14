"""Attack evaluation: results table + score chart from the app's login log.

Usage (from the repo root):
    .venv\\Scripts\\python scripts/analyze_results.py

Reads experiments/login_log.csv, re-applies the CURRENT thresholds in
pipeline/config.py (so old rows are judged consistently), and writes:
    experiments/results.md       table for the README / slides
    experiments/score_chart.png  every attempt's scores vs. the thresholds

Attempts logged before Dec 12 were scored by AASIST, on a different scale. They are re-scored
with the app's current deepfake detector from their saved audio. The scores are kept in
experiments/evaluation/current_detector_scores.csv, so the report also works on a computer
without the audio. Attempts with no saved audio can't be re-judged and are left out.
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
from pipeline import datasets, detect  # noqa: E402
from pipeline.config import DEEPFAKE_METHOD, LOG_FILE, SPOOF_THRESHOLD, VERIFY_THRESHOLD  # noqa: E402

RESCORED = ROOT / "experiments" / "evaluation" / "current_detector_scores.csv"
DETECTOR = detect.NAMES[DEEPFAKE_METHOD]

TYPES = ["Genuine", "Impostor", "L1 Replay", "L2 AI clone", "L2 AI clone (played)"]
# From this time on the app records the raw mic (browser noise suppression etc. off), which
# changes the sound, so the two recording paths are reported apart.
RAW_MIC_SINCE = "2026-12-11T14:51"  # when the raw-mic version was committed
RENAME = {"Other": "Impostor"}  # older log rows used "Other" for impostors
COLORS = {"Genuine": "#2a7a52", "Impostor": "#257de0", "L1 Replay": "#f47230", "L2 AI clone": "#6a4ce2",
          "L2 AI clone (played)": "#6a4ce2"}
INK, INK_2, GRID, AXIS, GOLD = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b8860b"


def recording_id(row: dict) -> str:
    return f"{row['time'].replace(':', '-')}_{row['claimed_user']}"


def current_scores(log: list[dict]) -> dict[str, float]:
    """The current detector's score for every attempt we can get one for."""
    scores = {}
    if RESCORED.exists():
        with open(RESCORED, newline="", encoding="utf-8") as f:
            scores = {r["recording_id"]: float(r["score"]) for r in csv.DictReader(f) if r["detector"] == DEEPFAKE_METHOD}
    old = dict(scores)
    for r in log:  # already scored by this detector when it was logged
        if (r.get("aasist_config") or "").startswith(DEEPFAKE_METHOD + "/") and r["spoof_score"]:
            scores[recording_id(r)] = float(r["spoof_score"])
    todo = [r for r in datasets.load_app() if r.recording_id not in scores]
    for r in datasets.progress(todo, f"Scoring old recordings with {DETECTOR}"):
        scores[r.recording_id] = round(detect.analyze(r.path).score, 4)
    if scores != old:
        RESCORED.parent.mkdir(parents=True, exist_ok=True)
        with open(RESCORED, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["detector", "recording_id", "score"])
            w.writerows([DEEPFAKE_METHOD, k, v] for k, v in sorted(scores.items()))
    return scores


def load_rows() -> tuple[list[dict], int]:
    """Every attempt that can be judged, and how many can't."""
    with open(LOG_FILE, newline="", encoding="utf-8") as f:
        log = list(csv.DictReader(f))
    scores, rows = current_scores(log), []
    for r in log:
        if recording_id(r) not in scores or not r["verify_score"]:
            continue
        r["type"] = RENAME.get(r["attempt_type"], r["attempt_type"])
        r["spoof"] = scores[recording_id(r)]
        r["verify"] = float(r["verify_score"])
        r["live_ok"] = r["liveness"] in ("pass", "pending")  # "pending" rows predate the Whisper check
        r["spoof_ok"] = r["spoof"] >= SPOOF_THRESHOLD
        r["verify_ok"] = r["verify"] >= VERIFY_THRESHOLD
        # Blank for attempts from before the replay detector existed: not judged by it.
        r["replay_ok"] = (r.get("replay_decision") or "pass") == "pass"
        r["accepted"] = r["live_ok"] and r["spoof_ok"] and r["verify_ok"] and r["replay_ok"]
        r["raw_mic"] = r["time"] >= RAW_MIC_SINCE
        rows.append(r)
    return rows, len(log) - len(rows)


def results_table(rows: list[dict], left_out: int) -> str:
    sections = [
        f"Thresholds: speaker match >= {VERIFY_THRESHOLD:.2f}, deepfake check ({DETECTOR}) >= {SPOOF_THRESHOLD:+.2f}, "
        "liveness = Whisper heard the phrase (as logged at the time). Attempts from before the replay check "
        "existed are not judged by it; scripts/compare_pipelines.py tests all four checks on every recording.\n"
    ]
    if left_out:
        sections.append(f"{left_out} older attempts are left out: their audio wasn't saved, so {DETECTOR} can't score them.\n")
    for raw, title in ((True, "Raw mic (current app, since Dec 11)"),
                       (False, "Browser-filtered mic (before that)")):
        part = [r for r in rows if r["raw_mic"] == raw]
        if part:
            sections.append(f"### {title}\n\n{type_table(part)}")
    return "\n".join(sections)


def type_table(rows: list[dict]) -> str:
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    lines = [
        "| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match | Caught by replay check |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in [t for t in TYPES if t in by_type] + [t for t in by_type if t not in TYPES]:
        rs = by_type[t]
        acc = sum(r["accepted"] for r in rs)
        caught = Counter()
        for r in rs:
            caught["live"] += not r["live_ok"]
            caught["spoof"] += not r["spoof_ok"]
            caught["verify"] += not r["verify_ok"]
            caught["replay"] += not r["replay_ok"]
        lines.append(
            f"| {t} | {len(rs)} | {acc} | {len(rs) - acc} | {caught['live']} | {caught['spoof']} | {caught['verify']} | {caught['replay']} |"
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
        for raw in (False, True):  # hollow = browser-filtered mic (Dec 6), filled = raw mic
            vals = np.array([r[key] for r in rows if r["type"] == t and r["raw_mic"] == raw])
            if not len(vals):
                continue
            y = i + rng.uniform(-0.18, 0.18, len(vals))
            c = COLORS.get(t, INK_2)
            ax.scatter(vals, y, s=64, facecolor=c if raw else "white", edgecolor=c,
                       linewidth=2 if not raw else 1.5, zorder=3)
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
    rows, left_out = load_rows()
    table = results_table(rows, left_out)
    out_md = LOG_FILE.parent / "results.md"
    out_md.write_text(table, encoding="utf-8")
    print(table)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), dpi=150)
    strip(axes[0], rows, "verify", VERIFY_THRESHOLD, "Speaker match: is it the right person?",
          "ECAPA-TDNN similarity to the claimed user  (higher = more similar; pass at or right of the line)")
    strip(axes[1], rows, "spoof", SPOOF_THRESHOLD, "Deepfake check: is it real speech?",
          f"{DETECTOR} score  (higher = more likely real; pass at or right of the line)")
    from matplotlib.lines import Line2D
    key_marks = [
        Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=INK_2, markeredgecolor=INK_2,
               label="raw mic (current app)"),
        Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="white", markeredgecolor=INK_2,
               markeredgewidth=2, label="browser-filtered mic (Dec 6)"),
    ]
    if len({r["raw_mic"] for r in rows}) > 1:
        fig.legend(handles=key_marks, loc="upper right", frameon=False, fontsize=10, labelcolor=INK_2, ncol=2)
    fig.tight_layout(h_pad=3, rect=(0, 0, 1, 0.96))
    out_png = LOG_FILE.parent / "score_chart.png"
    fig.savefig(out_png, facecolor="white")
    print(f"Wrote {out_md.relative_to(ROOT)} and {out_png.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
