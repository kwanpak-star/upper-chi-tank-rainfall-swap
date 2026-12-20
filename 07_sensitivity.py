"""Step 9: global sensitivity (Sobol' first- and total-order indices) of the 3-tank v2 model.

For each areal rain method (AM, THI, DEL; QC-corrected rain), all 54 parameters of the network
(12 per sub-basin x 4 + reach K1, L1, K2, L2, K3, L3) are sampled uniformly within their calibration
bounds (model.py). The output is a bounded KGE, KGE' = KGE / (2 - KGE) (range -1 to 1), at each gauge
over the six flood-season windows pooled (2020-2025). The bounding keeps a few very poor random
parameter sets from dominating the variance.

Estimator: scipy.stats.sobol_indices (Saltelli 2002 sampling; Saltelli 2010 first-order and Jansen
total-order estimators), n = 1024 base samples -> n * (d + 2) = 57,344 model runs per method.
95 % confidence intervals by bootstrap (200 resamples).

Outputs (output/sensitivity/):
  sobol_indices.csv          method, gauge, param, S1, ST, CI bounds, ST - S1 (interaction share)
  sobol_outputs_<method>.npz the KGE' of every model run (so the indices can be recomputed)
Run time: about 5 min per method with 2 cores, under 1 min with 12.
Usage: python 07_sensitivity.py [n_base] [--workers N]
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc, sobol_indices, uniform

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import model as M

N_TANKS = 3
import argparse, os
_ap = argparse.ArgumentParser()
_ap.add_argument("n_base", nargs="?", type=int, default=1024, help="base sample size, a power of 2 (default 1024)")
_ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                 help="parallel processes (default: all cores but one)")
_ARGS = _ap.parse_args() if __name__ == "__main__" else _ap.parse_args([])
N_BASE = _ARGS.n_base
WORKERS = _ARGS.workers
SEED = 2026
OUTD = C.OUT / "sensitivity"
OUTD.mkdir(exist_ok=True)

TN = list(M.TANK_BOUNDS[N_TANKS])
NAMES = [f"{sb}_{k}" for sb in C.SUBBASINS for k in TN] + ["K1", "L1", "K2", "L2", "K3", "L3"]
BOUNDS = [M.TANK_BOUNDS[N_TANKS][k] for sb in C.SUBBASINS for k in TN] + \
         [M.REACH_BOUNDS[r[0]] for r in ("K1", "L1", "K2", "L2", "K3", "L3")]

_G = {}   # per-worker forcing and observations


def _init(method):
    idx, P, E = M.load_forcing("corrected", method)
    q = pd.read_csv(C.Q_FILE, parse_dates=["Datetime"], index_col="Datetime").reindex(idx)
    mask = M.period_mask(idx, "calibration") | M.period_mask(idx, "validation")
    _G.update(P=P, E=E, obs={g: np.where(mask, q[g].values, np.nan) for g in C.GAUGES})


def _one(x):
    p = dict(zip(NAMES, x))
    d = {sb: {k: p[f"{sb}_{k}"] for k in TN} for sb in C.SUBBASINS}
    d["reach"] = {k: p[k] for k in ("K1", "L1", "K2", "L2", "K3", "L3")}
    sim = M.simulate(d, N_TANKS, _G["P"], _G["E"])
    out = []
    for g in C.GAUGES:
        k = M.kge(sim[g], _G["obs"][g])
        k = -1.0 if not np.isfinite(k) else k / (2.0 - k)
        out.append(k)
    return out


def main():
    rows = []
    for method in ("AM", "THI", "DEL"):
        t0 = time.time()
        with Pool(WORKERS, initializer=_init, initargs=(method,)) as pool:
            kept_x, kept_y = [], []

            def func(x):                      # x: (d, n) -> (4 gauges, n)
                y = np.array(pool.map(_one, list(x.T), chunksize=256)).T
                kept_x.append(x); kept_y.append(y)
                return y
            dists = [uniform(loc=lo, scale=hi - lo) for lo, hi in BOUNDS]
            res = sobol_indices(func=func, n=N_BASE, dists=dists, rng=np.random.default_rng(SEED))
        np.savez_compressed(OUTD / f"sobol_outputs_{method}.npz", names=np.array(NAMES), gauges=np.array(C.GAUGES),
                            x=np.concatenate(kept_x, axis=1), kge_bounded=np.concatenate(kept_y, axis=1))
        ci = res.bootstrap(confidence_level=0.95, n_resamples=200)
        for gi, g in enumerate(C.GAUGES):
            for pi, nm in enumerate(NAMES):
                rows.append(dict(method=method, gauge=g, param=nm,
                                 S1=res.first_order[gi, pi], ST=res.total_order[gi, pi],
                                 S1_lo=ci.first_order.confidence_interval.low[gi, pi],
                                 S1_hi=ci.first_order.confidence_interval.high[gi, pi],
                                 ST_lo=ci.total_order.confidence_interval.low[gi, pi],
                                 ST_hi=ci.total_order.confidence_interval.high[gi, pi]))
        print(f"{method}: {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df["interaction"] = df.ST - df.S1
    df.to_csv(OUTD / "sobol_indices.csv", index=False, float_format="%.4f")
    print("written", OUTD / "sobol_indices.csv")


if __name__ == "__main__":
    main()
