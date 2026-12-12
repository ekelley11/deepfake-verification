Thresholds: speaker match >= 0.45, deepfake check (wav2vec 2.0) >= +0.00, liveness = Whisper heard the phrase (as logged at the time). Attempts from before the replay check existed are not judged by it; scripts/compare_pipelines.py tests all four checks on every recording.

45 older attempts are left out: their audio wasn't saved, so wav2vec 2.0 can't score them.

### Raw mic (current app, since Dec 11)

| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match | Caught by replay check |
|---|---|---|---|---|---|---|---|
| Genuine | 47 | 40 | 7 | 3 | 1 | 3 | 0 |
| Impostor | 25 | 1 | 24 | 4 | 0 | 23 | 0 |
| L1 Replay | 10 | 4 | 6 | 2 | 0 | 1 | 4 |
| L2 AI clone | 9 | 2 | 7 | 0 | 7 | 4 | 0 |
| L2 AI clone (played) | 7 | 0 | 7 | 4 | 5 | 6 | 6 |

A rejected attempt can be caught by more than one check.

| Attempt | Speaker match (min / median / max) | Deepfake score (min / median / max) |
|---|---|---|
| Genuine | 0.09 / 0.68 / 0.80 | -2.42 / +8.34 / +10.18 |
| Impostor | -0.04 / 0.26 / 0.71 | +3.85 / +8.45 / +10.50 |
| L1 Replay | 0.32 / 0.52 / 0.59 | +0.47 / +2.42 / +6.84 |
| L2 AI clone | 0.35 / 0.48 / 0.66 | -10.57 / -9.76 / +4.70 |
| L2 AI clone (played) | 0.12 / 0.33 / 0.47 | -3.00 / -1.36 / +1.98 |
