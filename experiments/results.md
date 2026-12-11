Thresholds: speaker match >= 0.20, AASIST bona fide >= -7.00, liveness = Whisper heard the phrase.

| Attempt | Tries | Accepted | Rejected | Caught by liveness | Caught by deepfake check | Caught by speaker match |
|---|---|---|---|---|---|---|
| Genuine | 38 | 25 | 13 | 3 | 0 | 11 |
| Impostor | 1 | 0 | 1 | 0 | 0 | 1 |
| L1 Replay | 4 | 4 | 0 | 0 | 0 | 0 |
| L2 AI clone | 2 | 1 | 1 | 1 | 0 | 0 |

A rejected attempt can be caught by more than one check.

| Attempt | Speaker match (min / median / max) | Deepfake score (min / median / max) |
|---|---|---|
| Genuine | 0.07 / 0.46 / 0.81 | -6.55 / -4.60 / -2.14 |
| Impostor | 0.12 / 0.12 / 0.12 | -5.15 / -5.15 / -5.15 |
| L1 Replay | 0.41 / 0.46 / 0.51 | -4.13 / -3.27 / +0.63 |
| L2 AI clone | 0.21 / 0.22 / 0.24 | -5.02 / -4.47 / -3.92 |
