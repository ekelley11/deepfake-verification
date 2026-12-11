Thresholds: speaker match >= 0.45, AASIST bona fide >= -2.50, liveness = Whisper heard the phrase (as logged at the time).

### Raw mic (current app, since Dec 11)

| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match |
|---|---|---|---|---|---|---|
| Genuine | 15 | 8 | 7 | 1 | 7 | 1 |
| Impostor | 10 | 0 | 10 | 2 | 3 | 10 |
| L1 Replay | 4 | 3 | 1 | 0 | 1 | 0 |

A rejected attempt can be caught by more than one check.

| Attempt | Speaker match (min / median / max) | Deepfake score (min / median / max) |
|---|---|---|
| Genuine | 0.40 / 0.66 / 0.80 | -5.63 / -2.47 / -0.66 |
| Impostor | 0.07 / 0.19 / 0.33 | -4.08 / -2.02 / +1.26 |
| L1 Replay | 0.46 / 0.50 / 0.53 | -4.91 / -1.03 / +0.14 |

### Browser-filtered mic (Dec 6; AASIST scores ~2 lower, so the deepfake column is not comparable with the current threshold)

| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match |
|---|---|---|---|---|---|---|
| Genuine | 39 | 1 | 38 | 3 | 38 | 19 |
| Impostor | 2 | 0 | 2 | 1 | 2 | 2 |
| L1 Replay | 4 | 1 | 3 | 0 | 3 | 1 |
| L2 AI clone | 2 | 0 | 2 | 1 | 2 | 2 |

A rejected attempt can be caught by more than one check.

| Attempt | Speaker match (min / median / max) | Deepfake score (min / median / max) |
|---|---|---|
| Genuine | 0.07 / 0.49 / 0.81 | -6.55 / -4.60 / -2.14 |
| Impostor | 0.12 / 0.21 / 0.29 | -5.45 / -5.30 / -5.15 |
| L1 Replay | 0.41 / 0.46 / 0.51 | -4.13 / -3.27 / +0.63 |
| L2 AI clone | 0.21 / 0.22 / 0.24 | -5.02 / -4.47 / -3.92 |
