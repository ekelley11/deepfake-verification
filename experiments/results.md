Thresholds: speaker match >= 0.30, AASIST bona fide >= -2.50, liveness = Whisper heard the phrase (as logged at the time).

### Raw mic (current app, since Dec 11)

| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match |
|---|---|---|---|---|---|---|
| Genuine | 7 | 3 | 4 | 0 | 1 | 3 |
| Impostor | 1 | 0 | 1 | 0 | 0 | 1 |
| L1 Replay | 1 | 1 | 0 | 0 | 0 | 0 |

A rejected attempt can be caught by more than one check.

| Attempt | Speaker match (min / median / max) | Deepfake score (min / median / max) |
|---|---|---|
| Genuine | 0.12 / 0.40 / 0.72 | -4.73 / -1.50 / +1.26 |
| Impostor | 0.07 / 0.07 / 0.07 | -1.01 / -1.01 / -1.01 |
| L1 Replay | 0.53 / 0.53 / 0.53 | -1.90 / -1.90 / -1.90 |

### Browser-filtered mic (Dec 6; AASIST scores ~3 lower, so the deepfake column is not comparable with the current threshold)

| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match |
|---|---|---|---|---|---|---|
| Genuine | 40 | 1 | 39 | 4 | 39 | 17 |
| Impostor | 1 | 0 | 1 | 0 | 1 | 1 |
| L1 Replay | 4 | 1 | 3 | 0 | 3 | 0 |
| L2 AI clone | 2 | 0 | 2 | 1 | 2 | 2 |

A rejected attempt can be caught by more than one check.

| Attempt | Speaker match (min / median / max) | Deepfake score (min / median / max) |
|---|---|---|
| Genuine | 0.07 / 0.46 / 0.81 | -6.55 / -4.65 / -2.14 |
| Impostor | 0.12 / 0.12 / 0.12 | -5.15 / -5.15 / -5.15 |
| L1 Replay | 0.41 / 0.46 / 0.51 | -4.13 / -3.27 / +0.63 |
| L2 AI clone | 0.21 / 0.22 / 0.24 | -5.02 / -4.47 / -3.92 |
