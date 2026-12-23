# Protocol: same-day delay model without aircraft links

Written 2026-12-23, before any model here was fitted and before any live flight was scored. Follows the CHAIN result (STOP): the T-3h and
T-1h models have to work without knowing the aircraft.

## Model
- **Features:** booking-time features, trailing 7-day performance (`recent.py`), same-day network state (`network.py`). Nothing else:
  no aircraft, no METAR (not confirmed at H1), no forecast weather and no FAA programs (no live source is stored yet).
- **Learner:** `backtest.fit_calibrated`, unchanged hyperparameters. No tuning.

## Stage 1: offline check (BTS)
Same periods as every earlier study: fit 2025-01..06, calibrate 2025-07..12, evaluate 2026-01..08 (validation months, already seen many
times). Report AUC, Brier and ECE at T-3h and T-1h against a booking-only model on the same flights.
**Continue to stage 2** at a horizon if the 95% day-block CI of Brier(same-day) - Brier(booking) is below 0 and ECE <= 0.02.

## Stage 2: frozen serving model
Fit 2025-07..2026-02 (rates 2024-07..2025-06), calibrate 2026-03..08 (rates 2025-03..2026-02), serving rate tables 2025-09..2026-08.
Nothing from 2026-09 on is loaded. The artefact's sha256 is recorded in `results/sameday.json` and committed before stage 3.

## Stage 3: live replay on the FAA feed
- **Flights:** domestic scheduled legs in `live.sqlite`, scheduled out 2026-11-15 to 2026-12-22 (UTC), at airports and carriers the
  model knows. These are the months the roadmap set aside for feed checks; 2027-01 on stays clean.
- **As-of rule:** at cutoff c = scheduled departure - h, only facts with an archived receive time <= c are used. Cutoffs are rounded DOWN
  to 5 minutes, as a 5-minute job would see them.
- **Label (provisional):** gate OUT minus scheduled OUT >= 15 min. Flights with only wheels-off use OFF minus the airport's median
  taxi-out. Cancelled flights and flights with neither time are not scored, and are counted.
- **Rule, taken from roadmap P4:** pass at a horizon if live Brier <= stage 1 Brier + 0.010 AND the 95% day-block CI of
  Brier(same-day) - Brier(booking) on the same flights is below 0. ECE is reported, and must be <= 0.03 to show a percentage.
- **One scored run.** If it fails it is reported as a fail; a changed model needs a new protocol.
- Passing does not turn anything on. It allows a shadow job, and showing it to users stays the owner's decision.
