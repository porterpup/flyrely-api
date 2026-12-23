"""Same-day state from the live FAA store (`data/linkage/live.sqlite`), in the shape the training code uses.

`arrays_as_of` turns the legs known at one moment into the array dict that `_common.build_counters` expects, so the live
features come from the same `network_features` / `recent_features` code as training. Rules:

- Only facts whose archived receive time is at or before `as_of` are used.
- Departure time is gate OUT; when only wheels-off is known it is OFF minus the airport's median taxi-out.
- A leg with no departure or cancellation `LOST_MIN` after its schedule is treated as gone on time, as training does for
  flights without a recorded delay. Otherwise a missed message would count as a waiting flight for ever.

No registration or icao24 is read. Times are minutes since `EPOCH`, in UTC; the features only use differences.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from linkage.carriers import ICAO_TO_IATA

EPOCH = pd.Timestamp("2026-01-01", tz="UTC")   # keeps minutes well under _common.T
LOST_MIN = 360
EARLY_MIN = 180
DEFAULT_TAXI = 16.0
MIN_TAXI_N = 30
TIMES = ("sched_out_utc", "out_utc", "out_recv", "off_utc", "off_recv", "cancelled_recv", "first_seen_recv")
_SQL = """SELECT leg_id, carrier_icao, flight_no, origin, dest, sched_out_utc, out_utc, out_recv, off_utc, off_recv,
                 cancelled, cancelled_recv, first_seen_recv
          FROM legs WHERE sched_out_utc >= ? AND sched_out_utc < ?
            AND (in_schedule = 1 OR flight_type = 'SCHEDULED') AND (flight_type IS NULL OR flight_type = 'SCHEDULED')"""


def to_minutes(s: pd.Series) -> np.ndarray:
    t = pd.to_datetime(s, utc=True, format="ISO8601")
    return ((t - EPOCH) / pd.Timedelta(minutes=1)).to_numpy(dtype="float64")


def read_legs(db_path, start, end) -> pd.DataFrame:
    """Scheduled legs with scheduled OUT in [start, end), read-only."""
    iso = lambda t: pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    db = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True, timeout=30)
    try:
        return pd.read_sql_query(_SQL, db, params=(iso(start), iso(end)))
    finally:
        db.close()


class Groups:
    """Fixed airport and carrier ids, and each airport's time zone. Legs outside them are dropped."""

    def __init__(self, airports, carriers, tz: dict):
        self.airports = pd.Index([a for a in sorted(airports) if isinstance(tz.get(a), str)])
        self.carriers = pd.Index(sorted(carriers))
        self.tz = tz


def prepare(legs: pd.DataFrame, groups: Groups) -> pd.DataFrame:
    """Numeric columns that do not depend on the as-of time."""
    d = legs.copy()
    d["carrier"] = d["carrier_icao"].map(ICAO_TO_IATA)
    d["o_id"] = groups.airports.get_indexer(d["origin"])
    d["d_id"] = groups.airports.get_indexer(d["dest"])
    d["al_id"] = groups.carriers.get_indexer(d["carrier"])
    d = d[(d["o_id"] >= 0) & (d["d_id"] >= 0) & (d["al_id"] >= 0)].reset_index(drop=True)
    for c in TIMES:
        d[f"{c}_m"] = to_minutes(d[c])
    d["cancelled"] = d["cancelled"].fillna(0).astype(bool)
    utc = pd.to_datetime(d["sched_out_utc"], utc=True, format="ISO8601")
    local = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    for ap, i in d.groupby("origin").groups.items():
        local.loc[i] = utc.loc[i].dt.tz_convert(groups.tz[ap]).dt.tz_localize(None).astype("datetime64[ns]")
    d["sched_local"] = local
    d["day"] = (local.dt.normalize() - EPOCH.tz_localize(None)).dt.days.astype(np.int64)
    d["dep_local"] = (local.dt.hour * 60 + local.dt.minute).astype(float)
    d["rt_id"] = d["o_id"] * len(groups.airports) + d["d_id"]
    d["fn_id"] = d["al_id"] * 100_000 + d["flight_no"].astype(np.int64)
    return d


def taxi_medians(d: pd.DataFrame, as_of: float) -> pd.Series:
    """Median OFF - OUT per origin id, from legs with both times received by `as_of`."""
    both = d[(d["out_recv_m"] <= as_of) & (d["off_recv_m"] <= as_of)]
    t = both["off_utc_m"] - both["out_utc_m"]
    t = t[(t >= 1) & (t <= 180)]
    g = t.groupby(both.loc[t.index, "o_id"])
    return g.median()[g.size() >= MIN_TAXI_N]


def departure_minutes(d: pd.DataFrame, taxi: pd.Series, as_of: float = np.inf) -> np.ndarray:
    """Gate departure as known at `as_of` (NaN when not known)."""
    out = np.where(d["out_recv_m"] <= as_of, d["out_utc_m"], np.nan)
    est = d["off_utc_m"].to_numpy() - d["o_id"].map(taxi).fillna(DEFAULT_TAXI).to_numpy()
    return np.where(np.isnan(out), np.where(d["off_recv_m"] <= as_of, est, np.nan), out)


def arrays_as_of(d: pd.DataFrame, as_of: float, taxi: pd.Series) -> dict:
    """`build_counters` input for the legs known at `as_of`. `d` comes from `prepare`. Legs due out in the next EARLY_MIN
    are kept because some have already left; those still at the gate count nowhere until their scheduled time."""
    k = d[(d["sched_out_utc_m"] <= as_of + EARLY_MIN) & (d["first_seen_recv_m"] <= as_of)]
    s = k["sched_out_utc_m"].to_numpy()
    cancelled = k["cancelled"].to_numpy() & (k["cancelled_recv_m"].to_numpy() <= as_of)
    dep = np.where(cancelled, np.nan, departure_minutes(k, taxi, as_of))
    lost = np.isnan(dep) & ~cancelled & (as_of - s > LOST_MIN)
    dep = np.where(lost, s, dep)
    waiting = np.isnan(dep) & ~cancelled
    delay = dep - s
    A = {c: k[c].to_numpy() for c in ("o_id", "d_id", "al_id", "rt_id", "fn_id", "day")}
    # A waiting flight must not look departed: its departure lies after every as-of query.
    A.update(s_dep=s, cancelled=cancelled, dep_delay=delay, a_dep=np.where(waiting, as_of + 1e5, dep),
             d15=np.nan_to_num(delay) >= 15)
    return A


def query(d: pd.DataFrame) -> dict:
    """The arrays `network_features` and `recent_features` need for the flights being predicted."""
    return {c: d[c].to_numpy() for c in ("o_id", "d_id", "al_id", "rt_id", "fn_id", "day", "dep_local")}
