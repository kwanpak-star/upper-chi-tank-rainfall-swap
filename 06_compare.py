"""Step 8: what explains the differences in KGE? (uses output/swap/swap_long.csv from 04_swap.py)

Writes to output/compare/:
  variance_shares.csv   share of KGE variance (per gauge) explained by each factor, for the QC-corrected
                        rain, from a balanced ANOVA-type decomposition of per-year KGE.
                        Factors: year (6), run_method = rain input (3), cal_method = rain the parameters
                        were calibrated with (3), tanks (3), seed (3, nested in cal_method x tanks),
                        and their two-way interactions. Done for all 6 years and for the 2 validation years.
  swap_matrix.csv       mean validation KGE for every run_method x cal_method x tanks x gauge (corrected rain)
  loss_solutions.csv    A2 ET factor and reach loss L1 of every parameter set, with its loss type
  data_error.csv        validation KGE for calibration rain x run rain (corrected / original),
                        per method, tanks and gauge (mean of 3 seeds)
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

SWAP = C.OUT / "swap" / "swap_long.csv"
OUTD = C.OUT / "compare"
OUTD.mkdir(exist_ok=True)
YEARS_ALL = ["2020", "2021", "2023", "2024", "2022", "2025"]
YEARS_VAL = ["2022", "2025"]
MAIN = ["year", "run_method", "cal_method", "tanks"]


def cell_ss(d, factors, y="KGE"):
    """Sum of squares explained by the full factorial of `factors` (cell means minus grand mean)."""
    g = d[y].mean()
    if not factors:
        return 0.0
    m = d.groupby(list(factors))[y].transform("mean")
    return float(((m - g) ** 2).sum())


def decompose(d, y="KGE"):
    """Balanced decomposition: main effects, all two-way interactions of MAIN, seed nested in cal x tanks."""
    tot = float(((d[y] - d[y].mean()) ** 2).sum())
    terms = {}
    for k in (1, 2):
        for A in itertools.combinations(MAIN, k):
            ss = 0.0
            for j in range(len(A) + 1):
                for B in itertools.combinations(A, j):
                    ss += (-1) ** (len(A) - len(B)) * cell_ss(d, B, y)
            terms[" x ".join(A)] = ss
    terms["seed (within cal_method x tanks)"] = (cell_ss(d, ["cal_method", "tanks", "seed"], y)
                                                 - cell_ss(d, ["cal_method", "tanks"], y))
    terms["residual (higher-order)"] = tot - sum(terms.values())
    return {k: v / tot for k, v in terms.items()}, tot


def main():
    S = pd.read_csv(SWAP, dtype={"period": str})
    cor = S[(S.cal_rain == "corrected") & (S.run_rain == "corrected")].rename(columns={"period": "year"})

    rows = []
    for label, years in (("all 6 years", YEARS_ALL), ("validation years", YEARS_VAL)):
        for g in C.GAUGES:
            d = cor[(cor.gauge == g) & cor.year.isin(years)].dropna(subset=["KGE"])
            shares, tot = decompose(d)
            for k, v in shares.items():
                rows.append(dict(years=label, gauge=g, term=k, share=v, n=len(d), total_ss=tot))
    pd.DataFrame(rows).to_csv(OUTD / "variance_shares.csv", index=False, float_format="%.4f")

    val = S[S.period == "validation"]
    sm = (val[(val.cal_rain == "corrected") & (val.run_rain == "corrected")]
          .groupby(["gauge", "tanks", "cal_method", "run_method"]).KGE.agg(["mean", "min", "max"]).reset_index())
    sm.to_csv(OUTD / "swap_matrix.csv", index=False, float_format="%.3f")

    de = (val[val.run_method == val.cal_method]
          .groupby(["gauge", "cal_method", "tanks", "cal_rain", "run_rain"]).KGE.mean().reset_index())
    de.to_csv(OUTD / "data_error.csv", index=False, float_format="%.3f")

    lrows = []
    for f in sorted((C.OUT / "calib").glob("*.json")):
        r = json.loads(f.read_text()); p = r["params"]
        lrows.append(dict(rain=r["rain"], method=r["method"], tanks=r["tanks"], seed=r["seed"],
                          A2_et=p["A2_et"], L1=p["L1"], K1=p["K1"], L2=p["L2"], L3=p["L3"],
                          loss_type="reach loss" if p["L1"] >= 0.2 else "ET"))
    L = pd.DataFrame(lrows)
    e23 = (val[(val.gauge == "E.23") & (val.run_rain == val.cal_rain) & (val.run_method == val.cal_method)]
           [["cal_rain", "cal_method", "tanks", "seed", "KGE"]]
           .rename(columns={"cal_rain": "rain", "cal_method": "method", "KGE": "KGE_val_E23"}))
    L.merge(e23, on=["rain", "method", "tanks", "seed"]).to_csv(OUTD / "loss_solutions.csv", index=False,
                                                                 float_format="%.4f")
    print("written:", ", ".join(p.name for p in sorted(OUTD.glob("*.csv"))))


if __name__ == "__main__":
    main()
