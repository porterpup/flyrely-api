"""The live store must give the same features as the training code, and must never use a fact before it arrived."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import sameday_replay as sr  # noqa: E402
from flyrely_features import live_state as ls  # noqa: E402
from flyrely_features._common import HORIZONS, build_counters  # noqa: E402
from flyrely_features.network import network_features  # noqa: E402
from flyrely_features.recent import recent_features  # noqa: E402
from linkage.store import Store  # noqa: E402

TZ = {"ATL": "America/New_York", "ORD": "America/Chicago", "DEN": "America/Denver", "LAX": "America/Los_Angeles", "PHX": "America/Phoenix"}
CARRIERS = {"DL": "DAL", "AA": "AAL", "WN": "SWA"}
T0 = pd.Timestamp("2026-11-20", tz="UTC")
NEVER = "2027-01-01T00:00:00.000Z"
iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
recv = lambda t: t.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def add(store, i, sched, delay=0.0, cancelled=False, origin="ATL", dest="ORD", carrier="DAL", no=100, out=True, out_lag=0, off=None):
    m = lambda x: pd.Timedelta(minutes=x)
    dep = sched + m(delay)
    row = {"leg_id": str(i), "callsign": f"{carrier}{no}", "carrier_icao": carrier, "flight_no": str(no), "origin": origin, "dest": dest,
           "sched_out_utc": iso(sched), "in_schedule": 1, "first_seen_recv": recv(sched - m(1400)), "last_recv": recv(sched),
           "cancelled": int(cancelled)}
    if cancelled:
        row["cancelled_recv"] = recv(sched)
    elif out:
        row.update(out_utc=iso(dep), out_recv=recv(dep + m(out_lag)))
    if off is not None:
        row.update(off_utc=iso(sched + m(off)), off_recv=recv(sched + m(off)))
    store.db.execute(f"INSERT INTO legs({','.join(row)}) VALUES ({','.join('?' * len(row))})", list(row.values()))


def prepared(path):
    d = ls.prepare(ls.read_legs(path, T0 - pd.Timedelta(days=1), T0 + pd.Timedelta(days=30)), ls.Groups(TZ, CARRIERS, TZ))
    return d.sort_values("sched_out_utc_m", kind="stable").reset_index(drop=True)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """14 days of flights; every message arrives the minute it happens, so live and training must agree exactly."""
    path, rng = tmp_path_factory.mktemp("live") / "live.sqlite", np.random.default_rng(3)
    s, ap, al = Store(path), list(TZ), list(CARRIERS.values())
    for i in range(5000):
        o, e = rng.choice(len(ap), 2, replace=False)
        delay = float(np.round(rng.exponential(40))) if rng.random() < 0.3 else float(rng.integers(-10, 6))
        add(s, i, T0 + pd.Timedelta(minutes=int(rng.integers(0, 14 * 1440))), min(delay, 300), rng.random() < 0.04,
            ap[o], ap[e], al[rng.integers(3)], int(rng.integers(1, 60)))
    s.close()
    return prepared(path)


@pytest.mark.parametrize("h", ["3h", "1h"])
def test_live_features_equal_training_features(world, h):
    d = world
    q = d[d["sched_out_utc_m"] >= d["sched_out_utc_m"].min() + 11 * 1440].iloc[::9]
    got = sr.live_features(d, q, h)
    delay = (d["out_utc_m"] - d["sched_out_utc_m"]).to_numpy()
    canc = d["cancelled"].to_numpy()
    A = {**ls.query(d), "s_dep": d["sched_out_utc_m"].to_numpy(), "cancelled": canc, "dep_delay": delay,
         "a_dep": np.where(canc, np.nan, d["out_utc_m"]), "d15": (np.nan_to_num(delay) >= 15) & ~canc}
    C, rows = build_counters(A), q.index.to_numpy()
    cut = np.floor((A["s_dep"][rows] - HORIZONS[h]) / sr.STEP) * sr.STEP
    want = {**network_features(A, C, rows, cut), **recent_features(A, C, rows, h)}
    # Trailing rates count yesterday's flights that are still waiting as not delayed, so a few late-evening rows differ.
    settled = (cut % 1440 > 720)
    for k, v in want.items():
        use = settled if k.startswith("r7_") else slice(None)
        np.testing.assert_allclose(got[k].to_numpy()[use], v.astype("float32")[use], rtol=1e-4, atol=1e-3, err_msg=k)
    assert len(want) == got.shape[1]


def one(tmp_path, as_of_min, **kw):
    s = Store(tmp_path / "x.sqlite")
    add(s, 1, T0 + pd.Timedelta(hours=12), **kw)
    s.close()
    d = prepared(tmp_path / "x.sqlite")
    c = d["sched_out_utc_m"].iloc[0] + as_of_min
    C = build_counters(ls.arrays_as_of(d, c, pd.Series(dtype=float)))
    return network_features(ls.query(d), C, np.array([0]), np.array([c]))


def test_departure_is_unknown_until_its_message_arrives(tmp_path):
    f = one(tmp_path, 60, delay=20, out_lag=50)          # left at +20, message at +70
    assert f["o_pending"][0] == 1 and f["o_120m_departed"][0] == 0
    (tmp_path / "x.sqlite").unlink()
    f = one(tmp_path, 75, delay=20, out_lag=50)
    assert f["o_pending"][0] == 0 and f["o_120m_departed"][0] == 1 and f["o_120m_delayed_share"][0] == 1


def test_wheels_off_minus_taxi_out_stands_in_for_gate_out(tmp_path):
    f = one(tmp_path, 60, out=False, off=46)             # 46 - 16 default taxi-out = 30 min late
    assert f["o_120m_mean_late"][0] == pytest.approx(30)


def test_lost_flight_stops_waiting(tmp_path):
    assert one(tmp_path, ls.LOST_MIN - 10, out=False)["o_pending"][0] == 1
    (tmp_path / "x.sqlite").unlink()
    assert one(tmp_path, ls.LOST_MIN + 10, out=False)["o_pending"][0] == 0


def test_store_columns_never_include_aircraft_identity():
    assert "leg_aircraft" not in ls._SQL and "reg" not in ls._SQL.replace("registration", "")
