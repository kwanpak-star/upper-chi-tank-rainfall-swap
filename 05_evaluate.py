"""Step 7: calibration and validation performance of every calibrated parameter set.

Each parameter set from output/calib/ is run with the rainfall it was calibrated with
(rain tag + areal method), over the whole record, in cascade mode (upstream reaches fed by
simulated, not observed, discharge - the same set-up as calibration).

Metrics per gauge: KGE (and its parts r, alpha = sd ratio, beta = mean ratio), NSE, PBIAS,
for the pooled calibration windows, the pooled validation windows and each year alone.

Outputs (output/eval/):
  metrics_long.csv     one row per run x gauge x period (period = calibration, validation or a year)
  summary_matched.csv  validation and calibration KGE per rain tag x method x tanks x gauge
                       (mean, min, max over the 3 optimiser seeds)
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
EVAL_DIR = C.OUT / "eval"
EVAL_DIR.mkdir(exist_ok=True)


def unpack(res):
    n = res["tanks"]; p = res["params"]; tn = list(M.TANK_BOUNDS[n])
    d = {sb: {k: p[f"{sb}_{k}"] for k in tn} for sb in C.SUBBASINS}
    d["reach"] = {k: p[k] for k in ("K1", "L1", "K2", "L2", "K3", "L3")}
    return d


def kge_parts(sim, obs):
    m = ~np.isnan(obs) & ~np.isnan(sim)
    if m.sum() < 48:
        return dict(KGE=np.nan, r=np.nan, alpha=np.nan, beta=np.nan, NSE=np.nan, PBIAS=np.nan, n_hours=int(m.sum()))
    s, o = sim[m], obs[m]
    r = np.corrcoef(s, o)[0, 1] if s.std() > 0 else np.nan
    a = s.std() / o.std(); b = s.mean() / o.mean()
    k = 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2) if not np.isnan(r) else np.nan
    return dict(KGE=k, r=r, alpha=a, beta=b,
                NSE=1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum(),
                PBIAS=100 * (s.sum() - o.sum()) / o.sum(), n_hours=int(m.sum()))


def main():
    files = sorted(CAL_DIR.glob("*.json"))
    if not files:
        sys.exit("no calibration results in output/calib/ - run 03_calibrate.py first")
    forcing = {}
    obs_all = None
    periods = {"calibration": None, "validation": None}
    rows = []
    for f in files:
        res = json.loads(f.read_text())
        tag, method, n, seed = res["rain"], res["method"], res["tanks"], res["seed"]
        if (tag, method) not in forcing:
            forcing[(tag, method)] = M.load_forcing(tag, method)
        idx, P, E = forcing[(tag, method)]
        if obs_all is None:
            q = pd.read_csv(C.Q_FILE, parse_dates=["Datetime"], index_col="Datetime").reindex(idx)
            obs_all = {g: q[g].values for g in C.GAUGES}
            for s in periods:
                periods[s] = M.period_mask(idx, s)
            for s in ("calibration", "validation"):
                for yr, a, b in C.PERIODS[s]:
                    periods[yr] = (idx >= a) & (idx <= b)
        sim = M.simulate(unpack(res), n, P, E)
        for g in C.GAUGES:
            for pname, mask in periods.items():
                o = np.where(mask, obs_all[g], np.nan)
                rows.append(dict(rain=tag, method=method, tanks=n, seed=seed, gauge=g, period=pname,
                                 **kge_parts(sim[g], o)))
    long = pd.DataFrame(rows)
    long.to_csv(EVAL_DIR / "metrics_long.csv", index=False, float_format="%.4f")

    pooled = long[long.period.isin(["calibration", "validation"])]
    summ = (pooled.groupby(["rain", "method", "tanks", "gauge", "period"]).KGE
            .agg(["mean", "min", "max"]).unstack("period"))
    summ.columns = [f"KGE_{p}_{s}" for s, p in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(EVAL_DIR / "summary_matched.csv", index=False, float_format="%.3f")
    print(f"{len(files)} parameter sets evaluated -> {EVAL_DIR}")


if __name__ == "__main__":
    main()
