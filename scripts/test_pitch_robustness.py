"""Does the replay detector refuse people with higher-pitched voices?

Usage (from the repo root):
    .venv\\Scripts\\python scripts/test_pitch_robustness.py

The team's voices are all low (about 95-116 Hz). Loudspeakers lose bass, and higher voices
have little bass to lose, so the detector could confuse the two. This scores each speaker's
clips, raised by 0, 4, 8 and 12 semitones, with a model that never heard that speaker, with
and without pitch-shifted training copies. The tested shifts differ from the training ones.

Pitch shifting is a stand-in for other voices, not proof. Record real ones.
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import datasets, replay  # noqa: E402
from pipeline.audio import load_untrimmed  # noqa: E402
from pipeline.features import LfccConfig  # noqa: E402

TEST_SHIFTS = (0, 4, 8, 12)


def main() -> None:
    recordings = [r for r in datasets.with_impostor_speakers(datasets.load_app())
                  if r.is_live or r.label in datasets.REPLAYED]
    live = np.array([r.is_live for r in recordings])
    if live.sum() < 2 or (~live).sum() < 2:
        sys.exit("Need live and replayed app recordings.")
    waves = [load_untrimmed(r.path) for r in recordings]
    lfcc_cfg, base = LfccConfig(), replay.GmmConfig()
    test = {s: [replay.features(replay.shift_pitch(w, s), lfcc_cfg, base.speech_only) for w in waves] for s in TEST_SHIFTS}
    split = datasets.folds(recordings, "speaker")

    print(f"{len(split)} speakers, each tested by a model that never heard them. Higher = more like a live person.\n")
    print(f"{'training':28s} {'highest real replay':>20s}   " + "   ".join(f"lowest live +{s:<2d}" for s in TEST_SHIFTS))
    for name, cfg in (("original clips only", replace(base, pitch_shifts=())),
                      (f"plus copies at {', '.join(f'+{s:g}' for s in base.pitch_shifts)}", base)):
        learn = [replay.training_features(w, lfcc_cfg, cfg) for w in waves]
        scores = {s: np.full(len(waves), np.nan) for s in TEST_SHIFTS}
        for fold in split:
            rest = np.setdiff1d(np.arange(len(waves)), fold)
            model = replay.train({"live": [learn[i] for i in rest if live[i]],
                                  "replay": [learn[i] for i in rest if not live[i]]}, lfcc_cfg, cfg)
            for s in TEST_SHIFTS:
                for i in fold:
                    scores[s][i] = model.score_features(test[s][i])
        print(f"{name:28s} {scores[0][~live].max():>+20.1f}   " + "   ".join(f"{scores[s][live].min():>+15.1f}" for s in TEST_SHIFTS))
    print("\nA live person is refused when their score falls below the calibrated threshold "
          "(shown by scripts/calibrate_replay.py).")


if __name__ == "__main__":
    main()
