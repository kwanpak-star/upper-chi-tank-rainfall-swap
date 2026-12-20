"""Step 3 - hourly Sugawara tank model per sub-basin with Muskingum routing and reach loss.

Network (as in the earlier work):
  A1 -> E.5          A3 -> E.6C
  E.5 --reach 1 (K1, L1)--> E.23, plus A2
  E.23 --reach 2 (K2, L2)--> E.21, E.6C --reach 3 (K3, L3)--> E.21, plus A4

Tank structure (N = 2, 3 or 4 tanks), storages in mm:
  tank 1     runoff a1*max(S1 - h1 - dh1, 0) + a2*max(S1 - h1, 0); infiltration b1*S1 to tank 2
  tank k     runoff ak*max(Sk - hk, 0); infiltration bk*Sk to tank k+1      (middle tanks, k = 2..N-1)
  tank N     runoff aN*max(SN - hN, 0)                                      (no deep loss)
  ET         et * ETo, taken from tank 1, then from tank 2 for what tank 1 lacks
Sub-basin routing (v2): tank runoff of each sub-basin passes a linear reservoir of lag kc hours before its outlet.
Reach routing: Muskingum with X = 0 (a linear reservoir of lag K hours), outflow times (1 - L).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from numba import njit
import config as C

MODEL_VERSION = "v2"   # v1: no sub-basin routing, narrower bounds (results kept in output_v1/)

AREA_KM2 = {"A1": 4190.0, "A2": 2589.0, "A3": 405.0, "A4": 1693.0}   # from E21_subbasin.shp

# parameter bounds. v2: upper bounds widened where v1 calibrations sat on them (h1, h2, h3, b1, a4, reach K),
# and kc added: lag (hours) of a linear reservoir that routes each sub-basin's runoff to its outlet.
TANK_BOUNDS = {
    2: {"a1": (0.005, 0.3), "a2": (0.002, 0.2), "b1": (0.001, 0.3), "h1": (0, 100), "dh1": (0, 80),
        "a3": (0.0005, 0.05), "h2": (0, 200), "et": (0.0, 1.5), "kc": (1.0, 96.0)},
    3: {"a1": (0.005, 0.3), "a2": (0.002, 0.2), "b1": (0.001, 0.3), "h1": (0, 100), "dh1": (0, 80),
        "a3": (0.001, 0.1), "b2": (0.0005, 0.05), "h2": (0, 200),
        "a4": (0.0001, 0.05), "h3": (0, 300), "et": (0.0, 1.5), "kc": (1.0, 96.0)},
    4: {"a1": (0.005, 0.3), "a2": (0.002, 0.2), "b1": (0.001, 0.3), "h1": (0, 100), "dh1": (0, 80),
        "a3": (0.001, 0.1), "b2": (0.0005, 0.05), "h2": (0, 200),
        "a4": (0.0005, 0.05), "b3": (0.0002, 0.02), "h3": (0, 300),
        "a5": (0.0001, 0.01), "h4": (0, 200), "et": (0.0, 1.5), "kc": (1.0, 96.0)},
}
REACH_BOUNDS = {"K": (1.0, 600.0), "L": (0.0, 0.9)}


@njit(cache=True)
def tank_run(P, E, n, p):
    """P, E: rain and potential ET (mm/h). p: packed parameters (see pack()). Returns runoff mm/h."""
    a1, a2, b1, h1, dh1, et = p[0], p[1], p[2], p[3], p[4], p[5]
    S = np.zeros(n)
    S[0] = 10.0
    q = np.zeros(P.shape[0])
    for t in range(P.shape[0]):
        S[0] += P[t]
        # evapotranspiration
        e = et * E[t]
        take = min(e, S[0]); S[0] -= take; e -= take
        if n > 1 and e > 0:
            take = min(e, S[1]); S[1] -= take
        # tank 1
        r = a1 * max(S[0] - h1 - dh1, 0.0) + a2 * max(S[0] - h1, 0.0)
        r = min(r, S[0]); S[0] -= r
        inf = b1 * S[0]; S[0] -= inf
        qt = r
        # tanks 2..n
        for k in range(1, n):
            S[k] += inf
            a = p[6 + 3 * (k - 1)]; h = p[7 + 3 * (k - 1)]
            rk = a * max(S[k] - h, 0.0)
            rk = min(rk, S[k]); S[k] -= rk
            qt += rk
            if k < n - 1:
                b = p[8 + 3 * (k - 1)]
                inf = b * S[k]; S[k] -= inf
        q[t] = qt
    return q


@njit(cache=True)
def route(Qin, K, L):
    """Muskingum with X = 0 and hourly step, outflow reduced by the loss fraction L."""
    c = 1.0 / (K + 0.5)
    c0 = 0.5 * c; c1 = 0.5 * c; c2 = (K - 0.5) * c
    out = np.empty_like(Qin)
    out[0] = Qin[0]
    for t in range(1, Qin.shape[0]):
        out[t] = c0 * Qin[t] + c1 * Qin[t - 1] + c2 * out[t - 1]
    return out * (1.0 - L)


def pack(d, n):
    """dict of named parameters -> numba array: a1 a2 b1 h1 dh1 et, then per lower tank (a, h, b)."""
    v = [d["a1"], d["a2"], d["b1"], d["h1"], d["dh1"], d["et"]]
    if n == 2:
        v += [d["a3"], d["h2"], 0.0]
    elif n == 3:
        v += [d["a3"], d["h2"], d["b2"], d["a4"], d["h3"], 0.0]
    else:
        v += [d["a3"], d["h2"], d["b2"], d["a4"], d["h3"], d["b3"], d["a5"], d["h4"], 0.0]
    return np.array(v, dtype=np.float64)


def mmh_to_cms(q_mmh, area_km2):
    return q_mmh * area_km2 / 3.6


def load_forcing(rain_tag="corrected", method="DEL"):
    """Hourly areal rain of one method (mm/h, gaps filled with 0) and potential ET (mm/h)."""
    A = pd.read_csv(C.OUT / f"areal_rain_{rain_tag}.csv", parse_dates=["Datetime"], index_col="Datetime")
    P = {sb: A[f"{method}_{sb}"].fillna(0.0).values for sb in C.SUBBASINS}
    eto = pd.read_csv(C.ETO_FILE).set_index("station").loc["Chaiyaphum"].values   # mm/day by month
    E = eto[A.index.month.values - 1] / 24.0
    return A.index, P, E


def subbasin_q(P, E, n, d, sb):
    """Discharge (m3/s) at the outlet of sub-basin sb: tank runoff, converted, routed with lag d['kc']."""
    q = mmh_to_cms(tank_run(P, E, n, pack(d, n)), AREA_KM2[sb])
    return route(q, d["kc"], 0.0)


def simulate(params, n, P, E, upstream_obs=None):
    """params: {'A1': {...}, 'A2': {...}, 'A3': {...}, 'A4': {...}, 'reach': {'K1','L1','K2','L2','K3','L3'}}.
    Returns dict of simulated discharge (m3/s). With upstream_obs (dict of observed E.5, E.23, E.6C,
    gaps filled with simulation) the reaches are fed by observations instead of simulation."""
    q = {sb: subbasin_q(P[sb], E, n, params[sb], sb) for sb in C.SUBBASINS}
    r = params["reach"]
    out = {"E.5": q["A1"], "E.6C": q["A3"]}
    up5 = out["E.5"] if upstream_obs is None else np.where(np.isnan(upstream_obs["E.5"]), out["E.5"], upstream_obs["E.5"])
    out["E.23"] = route(up5, r["K1"], r["L1"]) + q["A2"]
    up23 = out["E.23"] if upstream_obs is None else np.where(np.isnan(upstream_obs["E.23"]), out["E.23"], upstream_obs["E.23"])
    up6 = out["E.6C"] if upstream_obs is None else np.where(np.isnan(upstream_obs["E.6C"]), out["E.6C"], upstream_obs["E.6C"])
    out["E.21"] = route(up23, r["K2"], r["L2"]) + route(up6, r["K3"], r["L3"]) + q["A4"]
    return out


def kge(sim, obs):
    m = ~np.isnan(obs) & ~np.isnan(sim)
    if m.sum() < 48:
        return np.nan
    s, o = sim[m], obs[m]
    r = np.corrcoef(s, o)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def nse(sim, obs):
    m = ~np.isnan(obs) & ~np.isnan(sim)
    s, o = sim[m], obs[m]
    return 1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum()


def pbias(sim, obs):
    m = ~np.isnan(obs) & ~np.isnan(sim)
    return 100 * (sim[m].sum() - obs[m].sum()) / obs[m].sum()


def period_mask(index, set_name):
    m = np.zeros(len(index), bool)
    for _, a, b in C.PERIODS[set_name]:
        m |= (index >= a) & (index <= b)
    return m
