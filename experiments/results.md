Thresholds: speaker match >= 0.45, deepfake check (wav2vec 2.0) >= +0.00, liveness = Whisper heard the phrase (as logged at the time). Attempts from before the replay check existed are not judged by it; scripts/compare_pipelines.py tests all four checks on every recording.

45 older attempts are left out: their audio wasn't saved, so wav2vec 2.0 can't score them.

### Raw mic (current app, since Dec 11)

| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match | Caught by replay check |
|---|---|---|---|---|---|---|---|
| Genuine | 43 | 36 | 7 | 3 | 1 | 3 | 0 |
| Impostor | 23 | 1 | 22 | 4 | 0 | 21 | 0 |
| L1 Replay | 9 | 4 | 5 | 2 | 0 | 1 | 3 |
| L2 AI clone | 2 | 0 | 2 | 0 | 2 | 0 | 0 |
| L2 AI clone (played) | 4 | 0 | 4 | 1 | 4 | 3 | 3 |

A rejected attempt can be caught by more than one check.

| Attempt | Speaker match (min / median / max) | Deepfake score (min / median / max) |
|---|---|---|
| Genuine | 0.09 / 0.68 / 0.80 | -2.42 / +8.03 / +10.18 |
| Impostor | -0.04 / 0.26 / 0.71 | +3.85 / +8.42 / +10.50 |
| L1 Replay | 0.32 / 0.51 / 0.58 | +0.47 / +2.88 / +6.84 |
| L2 AI clone | 0.48 / 0.53 / 0.58 | -10.57 / -8.34 / -6.12 |
| L2 AI clone (played) | 0.27 / 0.34 / 0.47 | -3.00 / -2.03 / -0.80 |
