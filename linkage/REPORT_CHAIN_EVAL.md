# CHAIN evaluation: free aircraft linkage, 2026-11-16 to 2026-11-23

Protocol: `PROTOCOL_CHAIN.md`. Run 2026-12-23. **Verdict: STOP.** Neither horizon meets the bar.

| Horizon | Effective linkage | Bar | Precision | Bar |
|---|---|---|---|---|
| T-3h | 0.426 | 0.50 | 0.551 | 0.80 |
| T-1h | 0.560 | 0.70 | 0.713 | 0.90 |

- **Days used:** 11-16, 17, 19, 20, 21, 22, 23. 11-18 is excluded (SFDPS gap of 28.6 minutes) and replaced by 11-23, as the protocol says.
- **Population:** 115,603 legs; 3,270 (2.8%) had no truth and are excluded.
- **Per the rule:** keep M1 (the flight's own registration) and M2 (same flight number continuing) only. No re-tuning on these days.

## By carrier group

| Group | n | T-3h effective | T-3h precision | T-1h effective | T-1h precision |
|---|---|---|---|---|---|
| AAL | 15,269 | 0.354 | 0.476 | 0.561 | 0.714 |
| AAY | 1,009 | 0.137 | 0.771 | 0.149 | 0.838 |
| ASA | 4,071 | 0.380 | 0.501 | 0.465 | 0.633 |
| DAL | 16,167 | 0.572 | 0.643 | 0.608 | 0.713 |
| FFT | 3,334 | 0.431 | 0.688 | 0.444 | 0.754 |
| JBU | 3,784 | 0.414 | 0.627 | 0.607 | 0.814 |
| Regional | 33,100 | 0.403 | 0.480 | 0.542 | 0.666 |
| SWA | 21,493 | 0.418 | 0.662 | 0.659 | 0.879 |
| UAL | 14,106 | 0.440 | 0.518 | 0.465 | 0.578 |

## Why it fails

The walk depends on the pairing prior, which guesses wrong too often. Links whose last step was the prior were right 50% of the time at
T-3h and 60% at T-1h. The flight's own registration (M1) was right 92% and 98% of the time, but existed for only 0.7% of flights
at T-3h and 17.5% at T-1h.

## How it was run

- `linkage/studies/chain_measure.py`, unmodified, on the live store read-only.
- The store was first reduced to legs scheduled 2026-11-07 to 2026-11-25, and days were run one at a time with their counters summed,
  to fit in memory. The tool's own JSON was not kept; the tables here are its output.
- Check: the same method on the six days of the 2026-11-23 provisional run gives the same pooled coverage, precision and effective
  linkage to four decimals (96,079 scored legs against 96,070; the store gained 9 legs since).
