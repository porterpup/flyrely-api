# Same-day model without aircraft links: stage 1 and 2 results

Protocol: `PROTOCOL_SAMEDAY.md`. Code: `sameday.py`. Raw numbers: `results/sameday.json`. Nothing from 2026-09 on was loaded.

## Stage 1: passes at both horizons

2026-01..08, validation months that have been seen many times, so this is not holdout evidence.

| Model | AUC | Brier | ECE | Brier minus booking (95% CI) |
|---|---|---|---|---|
| Booking-only | 0.678 | 0.1698 | 0.043 | |
| Same-day, T-3h | 0.745 | 0.1527 | 0.005 | -0.0170 (-0.0191 to -0.0151) |
| Same-day, T-1h | 0.758 | 0.1489 | 0.002 | -0.0209 (-0.0230 to -0.0188) |

- Leaving out forecast weather costs little: A7's no-aircraft arm, which used it, had Brier 0.1519 at T-3h and 0.1486 at T-1h.
- The booking-only model here is refitted on this study's periods. It is not the model in the app.

## Stage 2: frozen model

`models/sameday_v1.joblib`; its sha256 is in `results/sameday.json`, and the replay refuses any other file.

## Live inputs, checked before any live flight was scored

Legs scheduled 2026-11-15..12-22 in the live store:

- Gate OUT is known for about 88% of flown flights and wheels-off for 98%. AAY, FFT, SCX and a few small carriers never send gate OUT.
- Where only wheels-off exists, the estimate (OFF minus the airport's median taxi-out) is within 5 minutes for 65% of flights; 5% are
  21 or more minutes too late. Labels and features for those carriers are therefore noisier.
- Gate OUT messages arrive late: median 13 minutes, and 5% after 100 minutes. The replay uses arrival times, so it includes this.
- With every message arriving on time, live features equal training features (`tests/test_sameday_live.py`).

## Not done yet

Stage 3, the live replay (about 30 minutes). It has been run end to end here on made-up live data only. The scored run has to run on the Mac, because the live store stays there:

    venv/bin/python scripts/sameday_replay.py --smoke 2026-12-23
    venv/bin/python scripts/sameday_replay.py

No user sees anything from this model, and nothing in the app calls it.
