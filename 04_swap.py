"""Step 5: rainfall-swap experiment.

Every calibrated parameter set (output/calib/, 54 sets) is run with every rainfall input
(2 rain versions x 3 areal methods = 6 inputs), so 324 runs. Running a parameter set with a
rain input it was not calibrated with separates the effect of the rain input (parameters fixed)
from the effect of calibrating on that rain (parameters change).

Output: output/swap/swap_long.csv, one row per parameter set x rain input x gauge x period
(period = calibration, validation, or one year). Columns:
  cal_rain, cal_method, tanks, seed   - how the parameter set was calibrated
  run_rain, run_method                - rain input used for this run
  gauge, period, KGE, r, alpha, beta, NSE, PBIAS, n_hours
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import model as M

CAL_DIR = C.OUT / "calib"
SWAP_DIR = C.OUT / "swap"
SWAP_DIR.mkdir(exist_ok=True)
RAINS = ["corrected", "original"]
METHODS = ["AM", "THI", "DEL"]


def unpack(res):
    n = res["tanks"]; p = res["params"]; tn = list(M.TANK_BOUNDS[n])
    d = {sb: {k: p[f"{sb}_{k}"] for k in tn} for sb in C.SUBBASINS}
    d["reach"] = {k: p[k] for k in ("K1", "L1", "K2", "L2", "K3", "L3")}
    return d


def metrics(sim, obs):
    m = ~np.isnan(obs) & ~np.isnan(sim)
    out = dict(KGE=np.nan, r=np.nan, alpha=np.nan, beta=np.nan, NSE=np.nan, PBIAS=np.nan, n_hours=int(m.sum()))
    if m.sum() < 48:
        return out
    s, o = sim[m], obs[m]
    if s.std() == 0:
        return out
    r = np.corrcoef(s, o)[0, 1]; a = s.std() / o.std(); b = s.mean() / o.mean()
    out.update(KGE=1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2), r=r, alpha=a, beta=b,
               NSE=1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum(),
               PBIAS=100 * (s.sum() - o.sum()) / o.sum())
    return out


def main():
    files = sorted(CAL_DIR.glob("*.json"))
    if len(files) == 0:
        sys.exit("no calibration results in output/calib/ - run 03_calibrate.py first")
    forcing = {(r, m): M.load_forcing(r, m) for r in RAINS for m in METHODS}
    idx = forcing[("corrected", "DEL")][0]
    q = pd.read_csv(C.Q_FILE, parse_dates=["Datetime"], index_col="Datetime").reindex(idx)
    periods = {s: M.period_mask(idx, s) for s in ("calibration", "validation")}
    for s in ("calibration", "validation"):
        for yr, a, b in C.PERIODS[s]:
            periods[yr] = (idx >= a) & (idx <= b)
    obs = {g: {p: np.where(mk, q[g].values, np.nan) for p, mk in periods.items()} for g in C.GAUGES}

    rows = []
    for f in files:
        res = json.loads(f.read_text())
        params, n = unpack(res), res["tanks"]
        for (rr, rm), (_, P, E) in forcing.items():
            sim = M.simulate(params, n, P, E)
            for g in C.GAUGES:
                for p in periods:
                    rows.append(dict(cal_rain=res["rain"], cal_method=res["method"], tanks=n, seed=res["seed"],
                                     run_rain=rr, run_method=rm, gauge=g, period=p,
                                     **metrics(sim[g], obs[g][p])))
    df = pd.DataFrame(rows)
    df.to_csv(SWAP_DIR / "swap_long.csv", index=False, float_format="%.4f")
    print(f"{len(files)} parameter sets x {len(forcing)} rain inputs = {len(files) * len(forcing)} runs -> {SWAP_DIR}")


if __name__ == "__main__":
    main()
