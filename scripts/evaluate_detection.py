"""Score labeled recordings with the detectors and save one CSV row per recording.

Usage (from the repo root):
    .venv\\Scripts\\python scripts/evaluate_detection.py                         app recordings, the app's detector
    .venv\\Scripts\\python scripts/evaluate_detection.py --detectors wav2vec2 original multi_window replay
    .venv\\Scripts\\python scripts/evaluate_detection.py --source local           data/genuine, data/ai_clone, ...
    .venv\\Scripts\\python scripts/evaluate_detection.py --source asvspoof2021 --detectors replay --limit 2000

Categories: genuine, impostor (both are live people), ai_clone, replay, replay_ai.
Higher scores mean "more genuine". A recording is predicted "live" when its score reaches
the threshold and "attack" otherwise.

The replay model is normally trained on the app recordings, so scoring those same clips with
it would be cheating. They are marked in_training=yes and left out of the summary. Use
scripts/compare_pipelines.py for a fair (cross-validated) test on the app recordings.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import config, datasets, detect, metrics, replay  # noqa: E402

OUT_DIR = ROOT / "experiments" / "evaluation"
# What each detector is supposed to catch. Being fooled by anything else isn't its failure.
TARGETS = {"wav2vec2": datasets.AI, "original": datasets.AI, "multi_window": datasets.AI, "replay": datasets.REPLAYED}
FIELDS = ["detector", "recording_id", "label", "speaker_id", "duration_s", "recording_device", "playback_device",
          "ai_model", "score", "threshold", "predicted", "correct", "inference_s", "n_windows", "window_scores",
          "window_mean", "window_median", "window_min", "window_max", "window_std", "in_training", "error"]


def run(recording, detector: str, threshold: float, aggregation: str, trained_on: set) -> dict:
    row = dict.fromkeys(FIELDS, "")
    row.update(detector=detector, recording_id=recording.recording_id, label=recording.label,
               speaker_id=recording.speaker, recording_device=recording.microphone,
               playback_device=recording.playback_device, ai_model=recording.generator,
               threshold=round(threshold, 4),
               in_training="yes" if detector == "replay" and recording.recording_id in trained_on else "no")
    try:
        row["duration_s"] = round(sf.info(str(recording.path)).duration, 2)
        if detector == "replay":
            started = time.perf_counter()
            score = replay.replay_score(recording.path)
            seconds = time.perf_counter() - started
        else:
            r = detect.analyze(recording.path, detector, aggregation)
            score, seconds = r.score, r.seconds
            row.update(n_windows=r.n_windows, window_scores=" ".join(f"{s:.4f}" for s in r.window_scores),
                       window_mean=round(r.mean, 4), window_median=round(r.median, 4),
                       window_min=round(r.minimum, 4), window_max=round(r.maximum, 4), window_std=round(r.std, 4))
    except Exception as e:  # a broken file shouldn't end a long run
        row["error"] = str(e)
        return row
    predicted = "live" if score >= threshold else "attack"
    truth = "live" if recording.is_live else "attack"
    row.update(score=round(score, 4), predicted=predicted, inference_s=round(seconds, 4),
               correct="yes" if predicted == truth else "no")
    return row


def summarize(rows: list[dict], detector: str) -> None:
    rows = [r for r in rows if r["detector"] == detector]
    failed = [r for r in rows if r["error"]]
    skipped = [r for r in rows if r["in_training"] == "yes"]
    rows = [r for r in rows if not r["error"] and r["in_training"] == "no"]
    print(f"\n{detector}: threshold {rows[0]['threshold'] if rows else '-'}")
    if failed:
        print(f"  {len(failed)} recording(s) failed, e.g. {failed[0]['recording_id']}: {failed[0]['error']}")
    if skipped:
        print(f"  {len(skipped)} recording(s) were used to train this detector and are not counted")
    for label in datasets.LABELS:
        part = [r for r in rows if r["label"] == label]
        if part:
            s = np.array([r["score"] for r in part])
            right = sum(r["correct"] == "yes" for r in part)
            note = "" if label in datasets.LIVE or label in TARGETS[detector] else "   (not this detector's job)"
            print(f"  {label:10s} n={len(part):<5d} score {s.min():+7.2f} / {np.median(s):+7.2f} / {s.max():+7.2f}"
                  f"   correct {right} of {len(part)}{note}")
    live = [r["score"] for r in rows if r["label"] in datasets.LIVE]
    attack = [r["score"] for r in rows if r["label"] in TARGETS[detector]]
    if live and attack:
        m = metrics.detector_metrics(live, attack, float(rows[0]["threshold"]))
        print(f"  on its own job: FAR {m['far']:.1%}, FRR {m['frr']:.1%}, EER {m['eer']:.1%}, AUC {m['auc']:.3f}")
    elif rows:
        wanted = " or ".join(sorted(TARGETS[detector]))
        print(f"  FAR, EER and AUC need live recordings and {wanted} recordings")
    if rows:
        t = np.array([r["inference_s"] for r in rows])
        print(f"  inference {t.mean():.2f} s +/- {t.std():.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["app", "local", "asvspoof2019", "asvspoof2021"], default="app")
    p.add_argument("--detectors", nargs="+", choices=list(TARGETS), default=[config.DEEPFAKE_METHOD])
    p.add_argument("--aggregation", choices=list(detect.AGGREGATIONS), default=config.AASIST_AGGREGATION)
    p.add_argument("--spoof-threshold", type=float, help="instead of the ones in pipeline/config.py")
    p.add_argument("--limit", type=int, default=0, help="at most this many live and this many attack recordings")
    p.add_argument("--output", type=Path)
    args = p.parse_args()

    try:
        recordings = datasets.load(args.source)
        if "replay" in args.detectors:
            model = replay.load_model()
            replay_threshold = replay.threshold_for(model)
            trained_on = set(model.metadata.get("training_ids", []))
        else:
            replay_threshold, trained_on = 0.0, set()
    except (FileNotFoundError, ValueError, replay.ReplayUnavailable) as e:
        sys.exit(str(e))
    if args.limit:
        recordings = datasets.balanced_subset(recordings, args.limit)
    if not recordings:
        sys.exit(f"No recordings found for --source {args.source}. See docs/detection.md for how to collect them.")
    for label in datasets.LABELS:
        if not any(r.label == label for r in recordings):
            print(f"No {label} recordings: that category is not evaluated.")

    rows = []
    for detector in args.detectors:
        threshold = (replay_threshold if detector == "replay" else config.SPOOF_THRESHOLDS[detector]
                     if args.spoof_threshold is None else args.spoof_threshold)
        rows += [run(r, detector, threshold, args.aggregation, trained_on)
                 for r in datasets.progress(recordings, detector)]
    out = args.output or OUT_DIR / f"{args.source}_scores.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    for detector in args.detectors:
        summarize(rows, detector)
    print(f"\nWrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
