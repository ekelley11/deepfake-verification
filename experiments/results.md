Thresholds: speaker match >= 0.45, deepfake check (wav2vec 2.0) >= +0.00, liveness = Whisper heard the phrase (as logged at the time). Attempts from before the replay check existed are not judged by it; scripts/compare_pipelines.py tests all four checks on every recording.

45 older attempts are left out: their audio wasn't saved, so wav2vec 2.0 can't score them.

### Raw mic (current app, since Dec 11)

| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match | Caught by replay check |
|---|---|---|---|---|---|---|---|
| Genuine | 44 | 37 | 7 | 3 | 1 | 3 | 0 |
| Impostor | 24 | 1 | 23 | 4 | 0 | 22 | 0 |
| L1 Replay | 9 | 4 | 5 | 2 | 0 | 1 | 3 |
| L2 AI clone | 4 | 0 | 4 | 0 | 4 | 2 | 0 |
| L2 AI clone (played) | 6 | 0 | 6 | 3 | 4 | 5 | 5 |

A rejected attempt can be caught by more than one check.

| Attempt | Speaker match (min / median / max) | Deepfake score (min / median / max) |
|---|---|---|
| Genuine | 0.09 / 0.68 / 0.80 | -2.42 / +8.04 / +10.18 |
| Impostor | -0.04 / 0.27 / 0.71 | +3.85 / +8.44 / +10.50 |
| L1 Replay | 0.32 / 0.51 / 0.58 | +0.47 / +2.88 / +6.84 |
| L2 AI clone | 0.35 / 0.44 / 0.58 | -10.57 / -10.01 / -6.12 |
| L2 AI clone (played) | 0.12 / 0.30 / 0.47 | -3.00 / -1.08 / +1.98 |
