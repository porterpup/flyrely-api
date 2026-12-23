"""Stage 3 of backtest/PROTOCOL_SAMEDAY.md: replay the frozen same-day model over the live FAA store and score it once.

    python scripts/sameday_replay.py --smoke 2026-12-23   # one day, input coverage only, no delay outcome is computed
    python scripts/sameday_replay.py                      # the scored run (writes backtest/results/sameday_replay.json)

The store is opened read-only. The output holds totals only: no flights, registrations or icao24 values.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "backtest")]

from flyrely_features import live_state as ls  # noqa: E402
from flyrely_features._common import HORIZONS, build_counters  # noqa: E402
from flyrely_features.network import network_features  # noqa: E402
from flyrely_features.recent import recent_features  # noqa: E402

DAYS = ("2026-11-15", "2026-12-22")
STEP = 5                    # minutes between cutoffs
RECENT_STEP = 60            # trailing 7-day rates are rebuilt hourly
STATE_MIN, RECENT_DAYS = 36 * 60, 10
STAGE1 = ROOT / "backtest" / "results" / "sameday.json"
OUT = ROOT / "backtest" / "results" / "sameday_replay.json"
TOLERANCE, MAX_ECE = 0.010, 0.03


def load_artefact() -> dict:
    want = json.loads(STAGE1.read_text())["artefact"]
    raw = (ROOT / want["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != want["sha256"]:
        raise SystemExit("the model file is not the one frozen in stage 2")
    return joblib.load(ROOT / want["path"])


def airport_tz() -> dict:
    return pd.read_csv(ROOT / "models" / "airports_ref.csv", dtype=str).set_index("iata")["tz"].to_dict()


def booking_frame(q: pd.DataFrame, art: dict) -> pd.DataFrame:
    t = q["sched_local"]
    return pd.DataFrame({"Origin": q["origin"].astype(str), "Dest": q["dest"].astype(str), "Reporting_Airline": q["carrier"].astype(str),
                         "FlightDate": t.dt.normalize(), "dep_hour": t.dt.hour, "dow": t.dt.dayofweek + 1, "month": t.dt.month})


def live_features(d: pd.DataFrame, q: pd.DataFrame, h: str) -> pd.DataFrame:
    """Recent and network features of flights `q` at horizon `h`, each from what was known at its own cutoff.
    `d` must be sorted by scheduled time."""
    sched = d["sched_out_utc_m"].to_numpy()
    span = lambda lo, hi: d.iloc[np.searchsorted(sched, lo):np.searchsorted(sched, hi, side="right")]
    cut = np.floor((q["sched_out_utc_m"].to_numpy() - HORIZONS[h]) / STEP) * STEP
    hour = np.floor(cut / RECENT_STEP) * RECENT_STEP
    parts, taxi = [], {}
    for hr in np.unique(hour):
        at_hour = np.flatnonzero(hour == hr)
        past = span(hr - RECENT_DAYS * 1440, hr + ls.EARLY_MIN)
        dayno = hr // 1440
        if dayno not in taxi:
            taxi[dayno] = ls.taxi_medians(past, dayno * 1440)
        C = build_counters(ls.arrays_as_of(past, hr, taxi[dayno]))
        A = ls.query(q.iloc[at_hour])
        rec = pd.DataFrame(recent_features(A, C, np.arange(len(at_hour)), h), index=q.index[at_hour])
        net = []
        for c in np.unique(cut[at_hour]):
            i = at_hour[cut[at_hour] == c]
            C = build_counters(ls.arrays_as_of(span(c - STATE_MIN, c + ls.EARLY_MIN), c, taxi[dayno]))
            net.append(pd.DataFrame(network_features(ls.query(q.iloc[i]), C, np.arange(len(i)), np.full(len(i), c)), index=q.index[i]))
        parts.append(rec.join(pd.concat(net)))
    return pd.concat(parts).reindex(q.index).astype("float32")


def predict(m: dict, X: pd.DataFrame) -> np.ndarray:
    return m["calibrator"].predict(m["model"].predict_proba(X[m["features"]])[:, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "linkage" / "live.sqlite")
    ap.add_argument("--smoke", metavar="YYYY-MM-DD")
    a = ap.parse_args()
    if not a.smoke and OUT.exists():
        raise SystemExit(f"{OUT.name} exists: the replay is scored once")
    art = load_artefact()
    first, last = (a.smoke, a.smoke) if a.smoke else DAYS
    start, end = pd.Timestamp(first, tz="UTC"), pd.Timestamp(last, tz="UTC") + pd.Timedelta(days=1)
    groups = ls.Groups(art["airports"], art["carriers"], airport_tz())
    legs = ls.read_legs(a.db, start - pd.Timedelta(days=RECENT_DAYS + 1), end)
    d = ls.prepare(legs, groups).sort_values("sched_out_utc_m", kind="stable").reset_index(drop=True)
    lo, hi = [(t - ls.EPOCH) / pd.Timedelta(minutes=1) for t in (start, end)]
    q = d[(d["sched_out_utc_m"] >= lo) & (d["sched_out_utc_m"] < hi)]
    # a flight can only be predicted if the feed had shown it by then
    q = q[q["first_seen_recv_m"] <= q["sched_out_utc_m"] - HORIZONS["3h"] - STEP]
    print(f"{len(q):,} flights", flush=True)
    book = art["tables"].features(booking_frame(q, art)).astype("float32")
    X = {}
    for h in ("3h", "1h"):
        t = time.time()
        X[h] = book.join(live_features(d, q, h))
        print(h, f"features in {time.time() - t:.0f} s, missing share {X[h].isna().mean().mean():.4f}", flush=True)
    if a.smoke:
        for h, x in X.items():
            p = predict(art["models"][h], x)
            print(h, "mean", x.mean().round(2).to_dict(), "| prediction quantiles", np.quantile(p, [.05, .5, .95]).round(3))
        return
    score(art, q, book, X, ls.taxi_medians(d, np.inf))


def score(art, q, book, X, taxi):
    import backtest as bt
    import runup
    dep = ls.departure_minutes(q, taxi)
    delay = dep - q["sched_out_utc_m"].to_numpy()
    ok = ~q["cancelled"].to_numpy() & ~np.isnan(delay)
    frame = booking_frame(q, art).assign(cancelled=False, delayed=(delay >= 15).astype(float), disrupted=(delay >= 15).astype(float))[ok]
    frame["ym"] = frame["FlightDate"].dt.strftime("%Y-%m")
    stage1 = json.loads(STAGE1.read_text())
    p_book = predict(art["models"]["booking"], book)[ok]
    p_prod = bt.main.model_service.model.predict_proba(bt.committed_features(frame))[:, 1]
    res = {"protocol": "backtest/PROTOCOL_SAMEDAY.md", "days": DAYS, "flights": int(len(q)), "scored": int(ok.sum()),
           "cancelled": int(q["cancelled"].sum()), "no_departure_time": int((np.isnan(delay) & ~q["cancelled"].to_numpy()).sum()),
           "label_from_gate_out": round(float(q["out_utc_m"].notna().to_numpy()[ok].mean()), 4),
           "delay_rate": round(float(frame["delayed"].mean()), 4),
           "booking": runup.score(frame, p_book), "live_app_model": runup.score(frame, p_prod)}
    for h, x in X.items():
        p = predict(art["models"][h], x)[ok]
        r = runup.score(frame, p)
        r["brier_minus_booking"] = runup.brier_diff(frame, p, p_book)
        r["brier_minus_live_app_model"] = runup.brier_diff(frame, p, p_prod)
        r["pass"] = r["brier_delayed"] <= stage1[h]["brier_delayed"] + TOLERANCE and r["brier_minus_booking"]["ci95"][1] < 0
        r["percentage_allowed"] = r["pass"] and r["ece"] <= MAX_ECE
        res[h] = r
    OUT.write_text(json.dumps(res, indent=2, default=float))
    for k in ("live_app_model", "booking", "3h", "1h"):
        print(k, {m: res[k][m] for m in ("auc_delayed", "brier_delayed", "ece")}, res[k].get("pass", ""))


if __name__ == "__main__":
    main()
