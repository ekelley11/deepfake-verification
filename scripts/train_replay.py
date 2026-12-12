"""Train the LFCC-GMM replay detector.

Usage (from the repo root):
    .venv\\Scripts\\python scripts/train_replay.py --dataset app                     the team's recordings
    .venv\\Scripts\\python scripts/train_replay.py --dataset asvspoof2019 --small    quick test of the big set
    .venv\\Scripts\\python scripts/train_replay.py --dataset asvspoof2019 --components 512 --init random_from_data

Live = genuine and impostor recordings (both are real people at the microphone).
Replay = replay and replay_ai. File-upload AI clones never went through a loudspeaker, so
they are not used here.

A new model has no threshold: run scripts/calibrate_replay.py next. Until then the app
refuses every login.
"""
import argparse
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import config, datasets, replay  # noqa: E402
from pipeline.audio import load_untrimmed  # noqa: E402
from pipeline.features import LfccConfig  # noqa: E402

SMALL = 100  # recordings per class with --small


def usable(recordings):
    return [r for r in recordings if r.is_live or r.label in datasets.REPLAYED]


def extract(recordings, lfcc_cfg, gmm_cfg, label="Features", for_training=True):
    """Features per recording, skipping unreadable files. For training, pitch-shifted copies
    are added, and large sets keep a random sample of each recording's frames so memory stays
    under max_frames per class."""
    per_file = {live: max(20, gmm_cfg.max_frames // max(1, sum(r.is_live == live for r in recordings)))
                for live in (True, False)}
    rng = np.random.default_rng(gmm_cfg.seed)
    kept, frames = [], []
    for r in datasets.progress(recordings, label):
        try:
            wav = load_untrimmed(r.path)
            f = replay.training_features(wav, lfcc_cfg, gmm_cfg) if for_training \
                else replay.features(wav, lfcc_cfg, gmm_cfg.speech_only)
        except ValueError as e:
            print(f"\nSkipping {r.recording_id}: {e}")
            continue
        if for_training and len(f) > per_file[r.is_live]:
            f = f[np.sort(rng.choice(len(f), per_file[r.is_live], replace=False))]
        kept.append(r)
        frames.append(f)
    return kept, frames


def main() -> None:
    d, l = replay.GmmConfig(), LfccConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["app", "local", "asvspoof2019"], default="app")
    p.add_argument("--small", action="store_true", help=f"at most {SMALL} recordings per class")
    p.add_argument("--output", type=Path, default=config.REPLAY_MODEL)
    p.add_argument("--components", type=int, default=d.n_components)
    p.add_argument("--covariance", choices=["diag", "full", "tied", "spherical"], default=d.covariance_type)
    p.add_argument("--max-iter", type=int, default=d.max_iter)
    p.add_argument("--tol", type=float, default=d.tol)
    p.add_argument("--init", choices=["kmeans", "k-means++", "random_from_data"], default=d.init)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--max-frames", type=int, default=d.max_frames)
    p.add_argument("--all-frames", action="store_true", help="also learn from pauses, like the ASVspoof baseline")
    p.add_argument("--pitch-shifts", type=float, nargs="*",
                   help="semitones for extra training copies (default: 3 6 9 for team recordings, none for ASVspoof, "
                        "which already has plenty of speakers)")
    p.add_argument("--filters", type=int, default=l.n_filters)
    p.add_argument("--coeffs", type=int, default=l.n_coeffs)
    args = p.parse_args()

    shifts = args.pitch_shifts if args.pitch_shifts is not None else (
        () if args.dataset == "asvspoof2019" else d.pitch_shifts)
    lfcc_cfg = LfccConfig(n_filters=args.filters, n_coeffs=args.coeffs)
    gmm_cfg = replay.GmmConfig(
        n_components=args.components, covariance_type=args.covariance, max_iter=args.max_iter, tol=args.tol,
        init=args.init, seed=args.seed, max_frames=args.max_frames, speech_only=not args.all_frames,
        pitch_shifts=tuple(shifts))

    recordings = usable(datasets.load(args.dataset, "train" if args.dataset == "asvspoof2019" else ""))
    if args.dataset == "local" and any(r.partition for r in recordings):
        recordings = [r for r in recordings if r.partition == "train"]
    if args.small:
        recordings = datasets.balanced_subset(recordings, SMALL, args.seed)
    counts = Counter("live" if r.is_live else "replay" for r in recordings)
    print(f"{args.dataset}: {counts['live']} live and {counts['replay']} replayed recordings")
    if not counts["live"] or not counts["replay"]:
        sys.exit("Need both live and replayed recordings. See docs/detection.md for how to collect them.")
    if counts["replay"] < 20:
        print(f"WARNING: {counts['replay']} replays is very few. The detector learns the loudspeakers it "
              "has heard, so record more, on several devices.")

    recordings, frames = extract(recordings, lfcc_cfg, gmm_cfg)
    started = time.perf_counter()
    model = replay.train(
        {"live": [f for r, f in zip(recordings, frames) if r.is_live],
         "replay": [f for r, f in zip(recordings, frames) if not r.is_live]}, lfcc_cfg, gmm_cfg)
    model.metadata = {
        "trained_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
        "small_mode": args.small, "n_live": sum(r.is_live for r in recordings),
        "n_replay": sum(not r.is_live for r in recordings),
        "training_ids": [r.recording_id for r in recordings],
        "converged": {k: bool(g.converged_) for k, g in model.gmms.items()},
    }
    model.save(args.output)
    print(f"Trained in {time.perf_counter() - started:.1f} s. Saved {args.output}")
    if not all(model.metadata["converged"].values()):
        print("NOTE: training stopped before it settled. Try a higher --max-iter.")
    print(f"\nNext: .venv\\Scripts\\python scripts/calibrate_replay.py --dataset {args.dataset}")


if __name__ == "__main__":
    main()
