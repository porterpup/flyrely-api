"""
Same-day model without aircraft links: stages 1 and 2 of backtest/PROTOCOL_SAMEDAY.md.

    python backtest/sameday.py            # writes results/sameday.json and models/sameday_v1.joblib
"""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd

import runup
from flyrely_features._common import HORIZONS, build_counters
from flyrely_features.booking import BookingTables
from flyrely_features.network import network_features
from flyrely_features.recent import recent_features

import backtest as bt

VERSION = "sameday_v1"
H = ("3h", "1h")
CHECK = {"fit": bt.PERIODS["fit"], "cal": bt.PERIODS["val"], "eval": bt.PERIODS["holdout"]}
SERVE = {"fit": {"rows": ("2025-07", "2026-02"), "rates": ("2024-07", "2025-06")},
         "cal": {"rows": ("2026-03", "2026-08"), "rates": ("2025-03", "2026-02")}}
SERVE_RATES = ("2025-09", "2026-08")
LOOKBACK = 12                      # days; the longest window is 7 days ending the day before the cutoff date


DF_COLS = ["Origin", "Dest", "Reporting_Airline", "FlightDate", "dep_hour", "dow", "month", "ym", "cancelled", "delayed",
           "disrupted", "Distance", "CRSElapsedTime"]
A_COLS = ["o_id", "d_id", "al_id", "rt_id", "fn_id", "day", "dep_local", "s_dep", "a_dep", "dep_delay", "cancelled", "d15"]


def load():
    """`runup.load`, keeping only what this study uses (the full tables do not fit in 16 GB next to the feature frames)."""
    df, A = runup.load()
    return df[DF_COLS].copy(), {k: A[k] for k in A_COLS}


def sameday_features(A, C, rows, h) -> dict:
    return {**recent_features(A, C, rows, h), **network_features(A, C, rows, A["s_dep"][rows] - HORIZONS[h])}


def monthly_features(df, A, rows, h) -> pd.DataFrame:
    """`sameday_features` one month at a time. Counters for all 32 months at once need more than 15 GB, and no feature
    looks back further than LOOKBACK days."""
    ym, parts = df["ym"].to_numpy()[rows], []
    for m in pd.unique(ym):
        r = rows[ym == m]
        near = np.flatnonzero((A["day"] >= A["day"][r].min() - LOOKBACK) & (A["day"] <= A["day"][r].max()))
        a = {k: v[near] for k, v in A.items()}
        f = sameday_features(a, build_counters(a), np.searchsorted(near, r), h)
        parts.append(pd.DataFrame(f, index=df.index[r]).astype("float32"))
    return pd.concat(parts)


def fit_period(df, A, periods) -> dict:
    """Booking-only and same-day models for one set of periods, with predictions on `eval` when it is given."""
    within = lambda w: np.flatnonzero(((df["ym"] >= w[0]) & (df["ym"] <= w[1])).to_numpy())
    rows = {k: within(v["rows"]) for k, v in periods.items()}
    book = {k: BookingTables(df.iloc[within(v["rates"])], lagged_route_stats=True).features(df.iloc[rows[k]]).astype("float32")
            for k, v in periods.items()}
    flown = {k: ~A["cancelled"][r] for k, r in rows.items()}
    y = {k: df["delayed"].to_numpy()[r][flown[k]] for k, r in rows.items()}
    out = {"rows": rows, "models": {}, "pred": {}}
    for h in ("booking",) + H:
        def X(k):       # one period at a time, to keep memory down
            return book[k] if h == "booking" else pd.concat([book[k], monthly_features(df, A, rows[k], h)], axis=1)
        X_cal = X("cal")[flown["cal"]]
        m, iso = bt.fit_calibrated(X("fit")[flown["fit"]], y["fit"], X_cal, y["cal"])
        out["models"][h] = {"model": m, "calibrator": iso, "features": list(X_cal.columns)}
        del X_cal
        if "eval" in rows:
            out["pred"][h] = iso.predict(m.predict_proba(X("eval"))[:, 1])
        print("fitted", h, flush=True)
    return out


def main():
    df, A = load()
    chk = fit_period(df, A, CHECK)
    ev = df.iloc[chk["rows"]["eval"]]
    res = {"protocol": "backtest/PROTOCOL_SAMEDAY.md", "check_periods": CHECK, "serve_periods": SERVE,
           "serve_rates": SERVE_RATES, "booking": runup.score(ev, chk["pred"]["booking"])}
    for h in H:
        r = runup.score(ev, chk["pred"][h])
        r["brier_minus_booking"] = runup.brier_diff(ev, chk["pred"][h], chk["pred"]["booking"])
        r["continue"] = r["brier_minus_booking"]["ci95"][1] < 0 and r["ece"] <= 0.02
        res[h] = r
        print(h, {k: r[k] for k in ("auc_delayed", "brier_delayed", "ece", "brier_minus_booking", "continue")}, flush=True)
    print("booking", res["booking"]["auc_delayed"], res["booking"]["brier_delayed"], res["booking"]["ece"], flush=True)

    srv = fit_period(df, A, SERVE)
    hist = df[(df["ym"] >= SERVE_RATES[0]) & (df["ym"] <= SERVE_RATES[1])]
    art = {"version": VERSION, "rates_as_of": SERVE_RATES[1], "models": srv["models"],
           "tables": BookingTables(hist, lagged_route_stats=True),
           "airports": sorted(set(hist["Origin"]) | set(hist["Dest"])), "carriers": sorted(set(hist["Reporting_Airline"]))}
    path = bt.ROOT / "models" / f"{VERSION}.joblib"
    joblib.dump(art, path, compress=3)
    res["artefact"] = {"path": f"models/{VERSION}.joblib", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (bt.RESULTS / "sameday.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
