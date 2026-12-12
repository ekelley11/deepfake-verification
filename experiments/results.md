Thresholds: speaker match >= 0.45, AASIST bona fide >= -5.50, liveness = Whisper heard the phrase (as logged at the time). Attempts from before the replay check existed are not judged by it; scripts/compare_pipelines.py tests all four checks on every recording.

### Raw mic (current app, since Dec 11)

| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match | Caught by replay check |
|---|---|---|---|---|---|---|---|
| Genuine | 33 | 29 | 4 | 3 | 1 | 1 | 0 |
| Impostor | 17 | 0 | 17 | 3 | 1 | 17 | 0 |
| L1 Replay | 6 | 4 | 2 | 2 | 1 | 0 | 0 |

A rejected attempt can be caught by more than one check.

| Attempt | Speaker match (min / median / max) | Deepfake score (min / median / max) |
|---|---|---|
| Genuine | 0.40 / 0.68 / 0.80 | -5.63 / -3.34 / -0.66 |
| Impostor | -0.04 / 0.23 / 0.43 | -6.95 / -2.65 / +1.26 |
| L1 Replay | 0.46 / 0.50 / 0.58 | -5.67 / -3.40 / +0.14 |

### Browser-filtered mic (Dec 6; AASIST scores ~2 lower, so the deepfake column is not comparable with the current threshold)

| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match | Caught by replay check |
|---|---|---|---|---|---|---|---|
| Genuine | 38 | 16 | 22 | 3 | 8 | 19 | 0 |
| Impostor | 1 | 0 | 1 | 0 | 0 | 1 | 0 |
| L1 Replay | 4 | 3 | 1 | 0 | 0 | 1 | 0 |
| L2 AI clone | 2 | 0 | 2 | 1 | 0 | 2 | 0 |

A rejected attempt can be caught by more than one check.

| Attempt | Speaker match (min / median / max) | Deepfake score (min / median / max) |
|---|---|---|
| Genuine | 0.07 / 0.46 / 0.81 | -6.55 / -4.60 / -2.14 |
| Impostor | 0.12 / 0.12 / 0.12 | -5.15 / -5.15 / -5.15 |
| L1 Replay | 0.41 / 0.46 / 0.51 | -4.13 / -3.27 / +0.63 |
| L2 AI clone | 0.21 / 0.22 / 0.24 | -5.02 / -4.47 / -3.92 |
