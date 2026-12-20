"""Step 10: consistency and water-balance checks of the 3-tank v2 model (QC-corrected rain).

Writes to output/checks/:
  closure.csv         per parameter set and sub-basin: rain, actual ET, runoff, storage change and the
                      residual P - AET - R - dS (mm) over the whole record; also the largest difference
                      between this diagnostic run and model.tank_run (should be ~0)
  volumes.csv         per gauge and flood-season window: observed and simulated runoff depth (mm, over the
                      gauge's upstream area, only hours with an observation), rain depth, runoff coefficients,
                      and PBIAS
  reach1_balance.csv  observed E.23 minus observed E.5 per window (mm over A2), against A2 rain: a negative or
                      very small gain means water is lost between E.5 and E.23 whatever the model says
  losses.csv          per parameter set: water removed by each loss route over the whole record, in mm over
                      the sub-basin area: actual ET per sub-basin, reach losses L1-L3, and water left in storage
  bounds.csv          every calibrated parameter within 1 % of a bound, for all 54 sets
  event_E5_2022.csv   the 25 Sep - 10 Oct 2022 flood at E.5: A1 rain by method, observed and simulated peak
                      and volume (for the peak problem left open)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import model as M

N = 3
OUTD = C.OUT / "checks"
OUTD.mkdir(exist_ok=True)
UPSTREAM = {"E.5": ["A1"], "E.6C": ["A3"], "E.23": ["A1", "A2"], "E.21": ["A1", "A2", "A3", "A4"]}


@njit(cache=True)
def tank_diag(P, E, n, p):
    """Same as model.tank_run, also returning actual ET, and storage at the start and end (mm)."""
    a1, a2, b1, h1, dh1, et = p[0], p[1], p[2], p[3], p[4], p[5]
    S = np.zeros(n)
    S[0] = 10.0
    S0 = S.sum()
    q = np.zeros(P.shape[0]); aet = np.zeros(P.shape[0])
    for t in range(P.shape[0]):
        S[0] += P[t]
        e = et * E[t]
        take = min(e, S[0]); S[0] -= take; e -= take; aet[t] += take
        if n > 1 and e > 0:
            take = min(e, S[1]); S[1] -= take; aet[t] += take
        r = a1 * max(S[0] - h1 - dh1, 0.0) + a2 * max(S[0] - h1, 0.0)
        r = min(r, S[0]); S[0] -= r
        inf = b1 * S[0]; S[0] -= inf
        qt = r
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
    return q, aet, S0, S.sum()


def unpack(res):
    n = res["tanks"]; p = res["params"]; tn = list(M.TANK_BOUNDS[n])
    d = {sb: {k: p[f"{sb}_{k}"] for k in tn} for sb in C.SUBBASINS}
    d["reach"] = {k: p[k] for k in ("K1", "L1", "K2", "L2", "K3", "L3")}
    return d


def depth_mm(q_cms, area_km2):
    """Volume of an hourly discharge series as a depth (mm) over an area."""
    return np.nansum(q_cms) * 3.6 / area_km2


def main():
    forcing = {m: M.load_forcing("corrected", m) for m in ("AM", "THI", "DEL")}
    idx = forcing["DEL"][0]
    Q = pd.read_csv(C.Q_FILE, parse_dates=["Datetime"], index_col="Datetime").reindex(idx)
    wins = [(s, yr, a, b) for s in ("calibration", "validation") for yr, a, b in C.PERIODS[s]]
    area = {g: sum(M.AREA_KM2[sb] for sb in UPSTREAM[g]) for g in C.GAUGES}

    clos, vols, loss, bnd = [], [], [], []
    files = sorted((C.OUT / "calib").glob(f"corrected_*_{N}t_s*.json"))
    for f in files:
        res = json.loads(f.read_text()); m, s = res["method"], res["seed"]
        _, P, E = forcing[m]
        d = unpack(res)
        sim = M.simulate(d, N, P, E)
        for sb in C.SUBBASINS:
            q, aet, s0, s1 = tank_diag(P[sb], E, N, M.pack(d[sb], N))
            diff = np.abs(q - M.tank_run(P[sb], E, N, M.pack(d[sb], N))).max()
            Pt, At, Rt = P[sb].sum(), aet.sum(), q.sum()
            clos.append(dict(method=m, seed=s, subbasin=sb, P_mm=Pt, AET_mm=At, R_mm=Rt, dS_mm=s1 - s0,
                             residual_mm=Pt - At - Rt - (s1 - s0), max_diff_vs_model=diff))
            loss.append(dict(method=m, seed=s, item=f"AET {sb}", mm=At, over=sb))
            loss.append(dict(method=m, seed=s, item=f"storage gain {sb}", mm=s1 - s0, over=sb))
        # reach losses: what each reach removes from the water entering it
        r = d["reach"]
        up = {"L1": sim["E.5"], "L2": sim["E.23"], "L3": sim["E.6C"]}
        for L, Kk, over in (("L1", "K1", "A2"), ("L2", "K2", "A4"), ("L3", "K3", "A4")):
            lost = M.route(up[L], r[Kk], 0.0) * r[L]
            loss.append(dict(method=m, seed=s, item=f"reach loss {L}", mm=depth_mm(lost, M.AREA_KM2[over]), over=over))
        for sname, yr, a, b in wins:
            mk = (idx >= a) & (idx <= b)
            for g in C.GAUGES:
                o = Q[g].values[mk]; ok = ~np.isnan(o)
                sm = sim[g][mk]
                rain = sum(P[sb][mk][ok].sum() * M.AREA_KM2[sb] for sb in UPSTREAM[g]) / area[g]
                vo, vs = depth_mm(o[ok], area[g]), depth_mm(sm[ok], area[g])
                vols.append(dict(method=m, seed=s, set=sname, year=yr, gauge=g, hours_obs=int(ok.sum()),
                                 rain_mm=rain, obs_mm=vo, sim_mm=vs, rc_obs=vo / rain if rain > 0 else np.nan,
                                 rc_sim=vs / rain if rain > 0 else np.nan, PBIAS=100 * (vs - vo) / vo))
    for f in sorted((C.OUT / "calib").glob("*.json")):
        res = json.loads(f.read_text()); n = res["tanks"]
        for k, v in res["params"].items():
            lo, hi = M.TANK_BOUNDS[n][k[3:]] if k[:2] in C.SUBBASINS else M.REACH_BOUNDS[k[0]]
            side = "upper" if v >= hi - 0.01 * (hi - lo) else ("lower" if v <= lo + 0.01 * (hi - lo) else None)
            if side:
                bnd.append(dict(rain=res["rain"], method=res["method"], tanks=n, seed=res["seed"], param=k,
                                value=v, bound=side, lo=lo, hi=hi))

    pd.DataFrame(clos).to_csv(OUTD / "closure.csv", index=False, float_format="%.4g")
    pd.DataFrame(vols).to_csv(OUTD / "volumes.csv", index=False, float_format="%.4g")
    pd.DataFrame(loss).to_csv(OUTD / "losses.csv", index=False, float_format="%.4g")
    pd.DataFrame(bnd).to_csv(OUTD / "bounds.csv", index=False, float_format="%.4g")

    # reach 1 from observations only
    rows = []
    PA2 = {m: forcing[m][1]["A2"] for m in forcing}
    for sname, yr, a, b in wins:
        mk = (idx >= a) & (idx <= b)
        o5, o23 = Q["E.5"].values[mk], Q["E.23"].values[mk]
        ok = ~np.isnan(o5) & ~np.isnan(o23)
        gain = depth_mm(o23[ok] - o5[ok], M.AREA_KM2["A2"])
        row = dict(set=sname, year=yr, hours_both=int(ok.sum()), E5_mm_over_A1=depth_mm(o5[ok], M.AREA_KM2["A1"]),
                   gain_E23_minus_E5_mm_over_A2=gain,
                   ratio_E23_to_E5_volume=np.nansum(o23[ok]) / np.nansum(o5[ok]))
        for m in PA2:
            row[f"rain_A2_{m}_mm"] = PA2[m][mk][ok].sum()
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUTD / "reach1_balance.csv", index=False, float_format="%.4g")

    # the E.5 flood of late September 2022
    a, b = "2022-09-25", "2022-10-10"
    mk = (idx >= a) & (idx <= b); o = Q["E.5"].values[mk]; ok = ~np.isnan(o)
    ev = []
    for f in files:
        res = json.loads(f.read_text()); m = res["method"]
        _, P, E = forcing[m]
        q = M.simulate(unpack(res), N, P, E)["E.5"][mk]
        ev.append(dict(method=m, seed=res["seed"], rain_A1_mm=P["A1"][mk].sum(), obs_peak=np.nanmax(o),
                       sim_peak=q.max(), obs_mm=depth_mm(o[ok], M.AREA_KM2["A1"]), sim_mm=depth_mm(q[ok], M.AREA_KM2["A1"])))
    pd.DataFrame(ev).to_csv(OUTD / "event_E5_2022.csv", index=False, float_format="%.4g")
    print("written:", ", ".join(p.name for p in sorted(OUTD.glob("*.csv"))))


if __name__ == "__main__":
    main()
