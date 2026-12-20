"""Steps 4 and 6 - calibrate the tank-Muskingum model by Differential Evolution.

One job = one rain data version (corrected / original) x one areal rain method x one tank number x one seed.
Calibration runs gauge by gauge from upstream (cascade: downstream stages are fed by the simulated
upstream discharge):
  stage 1  A1               -> E.5
  stage 2  A3               -> E.6C
  stage 3  A2 + K1, L1      -> E.23   (inflow: simulated E.5)
  stage 4  A4 + K2, L2, K3, L3 -> E.21 (inflow: simulated E.23 and E.6C)
Objective: KGE over the calibration windows (config.PERIODS), maximised.

Each finished job writes output/calib/<rain>_<method>_<tanks>t_s<seed>.json with the parameters, the
stage KGEs, and the final DE population of every stage (for the equifinality analysis).
Finished jobs are skipped, so the script can be stopped and started again.

Run all jobs (2 at a time):   python 03_calibrate.py
Run a subset:                 python 03_calibrate.py --rain corrected --methods DEL --tanks 2 --seeds 1
"""
import sys, json, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.optimize import differential_evolution
import config as C
import model as M

CAL_DIR = C.OUT / "calib"
CAL_DIR.mkdir(exist_ok=True)
SIM_END = "2024-11-08"           # last calibration window ends 2024-11-07; later hours are not needed here


def load_obs(index):
    q = pd.read_csv(C.Q_FILE, parse_dates=["Datetime"], index_col="Datetime").reindex(index)
    mask = M.period_mask(index, "calibration")
    return {g: np.where(mask, q[g].values, np.nan) for g in C.GAUGES}


def stage_problem(stage, n, P, E, obs, fixed):
    """Return (names, bounds, objective) of one stage. `fixed` holds results of earlier stages."""
    tb = M.TANK_BOUNDS[n]
    tnames = list(tb)
    if stage == 1:
        sb, gauge, extra = "A1", "E.5", []
    elif stage == 2:
        sb, gauge, extra = "A3", "E.6C", []
    elif stage == 3:
        sb, gauge, extra = "A2", "E.23", ["K1", "L1"]
    else:
        sb, gauge, extra = "A4", "E.21", ["K2", "L2", "K3", "L3"]
    names = [f"{sb}_{k}" for k in tnames] + extra
    bounds = [tb[k] for k in tnames] + [M.REACH_BOUNDS[e[0]] for e in extra]
    area = M.AREA_KM2[sb]; Psb = P[sb]; o = obs[gauge]

    def f(x):
        d = dict(zip(tnames, x[:len(tnames)]))
        q = M.subbasin_q(Psb, E, n, d, sb)
        if stage == 3:
            q = q + M.route(fixed["sim_E.5"], x[-2], x[-1])
        elif stage == 4:
            q = q + M.route(fixed["sim_E.23"], x[-4], x[-3]) + M.route(fixed["sim_E.6C"], x[-2], x[-1])
        k = M.kge(q, o)
        return 2.0 if np.isnan(k) else 1.0 - k
    return names, bounds, f, sb, gauge


def run_job(job):
    rain, method, n, seed, maxiter, popsize = job
    out = CAL_DIR / f"{rain}_{method}_{n}t_s{seed}.json"
    if out.exists():
        if json.loads(out.read_text()).get("model_version") == M.MODEL_VERSION:
            return str(out), "skipped"
        sys.exit(f"{out.name} is from an older model version. Move output/calib (and output/swap, eval, compare) "
                 f"to output_v1/ before running the new calibration.")
    t0 = time.time()
    idx, P, E = M.load_forcing(rain, method)
    keep = idx < SIM_END
    idx = idx[keep]; P = {k: v[keep] for k, v in P.items()}; E = E[keep]
    obs = load_obs(idx)
    res = {"model_version": M.MODEL_VERSION, "rain": rain, "method": method, "tanks": n, "seed": seed,
           "maxiter": maxiter, "popsize": popsize,
           "params": {}, "stage_kge": {}, "population": {}}
    fixed = {}
    for stage in (1, 2, 3, 4):
        names, bounds, f, sb, gauge = stage_problem(stage, n, P, E, obs, fixed)
        r = differential_evolution(f, bounds, seed=seed * 100 + stage, maxiter=maxiter, popsize=popsize,
                                   tol=1e-6, polish=False, updating="deferred", init="latinhypercube")
        res["params"].update(dict(zip(names, map(float, r.x))))
        res["stage_kge"][gauge] = float(1 - r.fun)
        res["population"][gauge] = {"names": names, "x": r.population.tolist() if hasattr(r, "population") else [],
                                    "kge": (1 - r.population_energies).tolist() if hasattr(r, "population_energies") else []}
        # simulated discharge of this stage, for the next stage
        tn = list(M.TANK_BOUNDS[n])
        d = {k: res["params"][f"{sb}_{k}"] for k in tn}
        q = M.subbasin_q(P[sb], E, n, d, sb)
        p = res["params"]
        if stage == 3:
            q = q + M.route(fixed["sim_E.5"], p["K1"], p["L1"])
        if stage == 4:
            q = q + M.route(fixed["sim_E.23"], p["K2"], p["L2"]) + M.route(fixed["sim_E.6C"], p["K3"], p["L3"])
        fixed[f"sim_{gauge}"] = q
    res["seconds"] = round(time.time() - t0, 1)
    out.write_text(json.dumps(res))
    return str(out), f"{res['seconds']} s, KGE " + ", ".join(f"{g} {v:.3f}" for g, v in res["stage_kge"].items())


def unpack(res):
    """JSON result -> parameter dict for model.simulate()."""
    n = res["tanks"]; p = res["params"]; tn = list(M.TANK_BOUNDS[n])
    d = {sb: {k: p[f"{sb}_{k}"] for k in tn} for sb in C.SUBBASINS}
    d["reach"] = {k: p[k] for k in ("K1", "L1", "K2", "L2", "K3", "L3")}
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rain", nargs="+", default=["corrected", "original"])
    ap.add_argument("--methods", nargs="+", default=["AM", "THI", "DEL"])
    ap.add_argument("--tanks", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--popsize", type=int, default=15)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    jobs = [(r, m, n, s, a.maxiter, a.popsize) for r in a.rain for n in a.tanks for m in a.methods for s in a.seeds]
    print(f"{len(jobs)} jobs, {a.workers} at a time", flush=True)
    with Pool(a.workers) as pool:
        for i, (path, msg) in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {Path(path).name}: {msg}", flush=True)


if __name__ == "__main__":
    main()
