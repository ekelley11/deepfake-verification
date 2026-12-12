"""Pick the replay detector's threshold and save it inside the trained model.

Usage (from the repo root, after scripts/train_replay.py):
    .venv\\Scripts\\python scripts/calibrate_replay.py --dataset app
    .venv\\Scripts\\python scripts/calibrate_replay.py --dataset asvspoof2019      (uses its dev partition)

A model looks better than it is on recordings it was trained on, so those are never used as
they are. With --dataset app, every recording is scored by a copy of the detector trained
WITHOUT it (cross-validation). With ASVspoof 2019 the separate dev partition is used.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import config, datasets, metrics, replay  # noqa: E402
from scripts.train_replay import SMALL, extract, usable  # noqa: E402


def held_out_scores(model, dataset: str, small: bool, n_folds: int):
    if dataset == "asvspoof2019":
        recordings = datasets.load(dataset, "dev")
        if small:
            recordings = datasets.balanced_subset(recordings, SMALL)
    else:
        recordings = usable(datasets.load(dataset))
        dev = [r for r in recordings if r.partition == "dev"]
        if dev:
            recordings = dev
    trained_on = set(model.metadata.get("training_ids", []))
    seen = [r for r in recordings if r.recording_id in trained_on]
    recordings, frames = extract(recordings, model.lfcc_cfg, model.gmm_cfg, "Scoring", for_training=False)
    live = np.array([r.is_live for r in recordings])
    if not live.any() or live.all():
        sys.exit("Calibration needs both live and replayed recordings.")
    if not seen:
        return live, np.array([model.score_features(f) for f in frames]), "recordings the model never saw"
    n = min(n_folds, int((~live).sum()))
    if n < 2:
        sys.exit("Need at least 2 replayed recordings to cross-validate.")
    split = datasets.folds(recordings, "source", n, model.gmm_cfg.seed)
    _, learn = extract(recordings, model.lfcc_cfg, model.gmm_cfg, "Training features")
    return live, replay.cross_val_scores(frames, live, split, model.lfcc_cfg, model.gmm_cfg, learn), f"{n}-fold cross-validation"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["app", "local", "asvspoof2019"], default="app")
    p.add_argument("--model", type=Path, default=config.REPLAY_MODEL)
    p.add_argument("--strategy", choices=["balanced", "max_frr"], default="balanced")
    p.add_argument("--max-frr", type=float, default=0.05)
    p.add_argument("--folds", type=int, default=6)
    p.add_argument("--small", action="store_true")
    args = p.parse_args()

    try:
        model = replay.ReplayModel.load(args.model)
    except replay.ReplayUnavailable as e:
        sys.exit(str(e))
    live, scores, how = held_out_scores(model, args.dataset, args.small, args.folds)
    g, a = scores[live], scores[~live]
    threshold = metrics.pick_threshold(g, a, args.strategy, args.max_frr)
    m = metrics.detector_metrics(g, a, threshold)

    print(f"\nScores from {how}. Higher = more like a live person.")
    print(f"  live   n={len(g):<4d} lowest {g.min():+.2f}   median {np.median(g):+.2f}")
    print(f"  replay n={len(a):<4d} highest {a.max():+.2f}  median {np.median(a):+.2f}")
    print(f"Threshold {threshold:+.2f}: replays let in {m['fn']} of {len(a)}, live people refused {m['fp']} of {len(g)}")
    print(f"EER {m['eer']:.1%}, AUC {m['auc']:.3f}")
    if len(a) < 20:
        lo, hi = m["far_ci"]
        print(f"With only {len(a)} replays, the true share let in could be anywhere from {lo:.0%} to {hi:.0%}.")

    model.threshold = threshold
    model.metadata["calibration"] = {
        "dataset": args.dataset, "method": how, "strategy": args.strategy, "n_live": len(g), "n_replay": len(a),
        "far": m["far"], "frr": m["frr"], "eer": m["eer"], "auc": m["auc"]}
    model.save(args.model)
    print(f"Saved the threshold in {args.model}. Restart the app to use it.")
    if config.REPLAY_THRESHOLD is not None:
        print(f"NOTE: REPLAY_THRESHOLD = {config.REPLAY_THRESHOLD} in pipeline/config.py overrides it.")


if __name__ == "__main__":
    main()
