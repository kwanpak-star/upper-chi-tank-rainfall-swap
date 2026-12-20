"""Step 1 - quality control of hourly rainfall and discharge.

Writes to output/:
  rain_qc_corrected.csv        hourly rain with suspect station-years set to missing (main input)
  rain_qc_original.csv         hourly rain as received (for the data-error experiment)
  qc_rain_station_summary.csv  completeness per year, ratio to neighbours, annual mean
  qc_rain_suspect_station_years.csv
  qc_discharge_summary.csv     availability per year, max, spike check
  discharge_qc.csv             discharge with the level shifts in config.DISCHARGE_SHIFTS corrected (used by all later steps)
  qc_discharge_shifts.csv      the corrections made
  qc_rain_completeness.png     completeness of each gauge per year

Run:  python 01_qc.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # find config.py next to this script
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C


def runs_of_identical(s, n=12):
    v = s.where(s > 0)
    grp = (v != v.shift()).cumsum()
    size = v.groupby(grp).transform("size")
    return int(((size >= n) & v.notna()).sum())


def rain_qc(rain):
    checks = {"negative": int((rain < 0).sum().sum()),
              "sentinel_-999": int((rain == -999).sum().sum()),
              "above_100_mm_h": int((rain > 100).sum().sum()),
              "hours_in_runs_>=12_identical": sum(runs_of_identical(rain[c]) for c in rain)}
    rain = rain.mask(rain < 0).mask(rain > 100)

    daily = rain.resample("D").sum(min_count=24)          # complete days only
    year = daily.index.year
    ratio = {}
    for c in daily:
        other = daily.drop(columns=c).mean(axis=1)
        ok = daily[c].notna() & other.notna()
        for y in sorted(set(year)):
            k = ok & (year == y)
            if k.sum() >= C.QC_MIN_DAYS:
                ratio[(c, y)] = daily[c][k].sum() / other[k].sum()
    R = pd.Series(ratio).unstack()
    rel = R.div(R.median(axis=1), axis=0)

    rows = []
    for (c, y), v in rel.stack().items():
        if v < C.QC_LOW_RATIO:
            k = year == y
            other = daily.drop(columns=c).mean(axis=1)
            rows.append({"station": c, "year": int(y), "station_mm": round(daily[c][k].sum()),
                         "neighbour_mean_mm": round(other[k].sum()), "ratio_vs_usual": round(v, 2)})
    suspect = pd.DataFrame(rows).sort_values("ratio_vs_usual")

    corrected = rain.copy()
    for _, r in suspect.iterrows():
        corrected.loc[corrected.index.year == r.year, r.station] = np.nan

    comp = rain.notna().groupby(rain.index.year).mean().T * 100
    summary = pd.DataFrame({
        "ratio_to_neighbours_median": R.median(axis=1).round(2),
        "annual_mean_mm": daily.groupby(year).sum(min_count=300).mean().round(0),
        "n_suspect_years": suspect.groupby("station").size(),
    }).fillna({"n_suspect_years": 0}).join(comp.round(1).add_prefix("complete_pct_"))
    return checks, suspect, summary, rain, corrected, comp


def discharge_qc(q):
    rows = []
    for g in q:
        s = q[g]
        jump = (s - s.shift()).abs()
        rel_jump = jump / s.rolling(25, center=True, min_periods=5).median()
        spikes = int(((rel_jump > 3) & (jump > 20)).sum())
        r = {"gauge": g, "available_pct": round(s.notna().mean() * 100, 1),
             "max_m3s": s.max(), "mean_m3s": round(s.mean(), 1), "possible_spikes": spikes}
        for y, v in s.notna().groupby(s.index.year).mean().items():
            r[f"available_pct_{y}"] = round(v * 100, 1)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    rain = pd.read_csv(C.RAIN_FILE, parse_dates=["Datetime"], index_col="Datetime")
    q = pd.read_csv(C.Q_RAW_FILE, parse_dates=["Datetime"], index_col="Datetime")
    log = []
    for g, a, b, off, why in C.DISCHARGE_SHIFTS:
        seg = (q.index >= a) & (q.index <= b)
        before = q.loc[seg, g].copy()
        q.loc[seg, g] = q.loc[seg, g] + off
        log.append(dict(gauge=g, first=a, last=b, hours=int(seg.sum()), offset_m3s=off,
                        min_before=before.min(), max_before=before.max(), reason=why))
    q.to_csv(C.Q_FILE, float_format="%.3f")
    pd.DataFrame(log).to_csv(C.OUT / "qc_discharge_shifts.csv", index=False)
    print(f"discharge level shifts corrected: {len(log)} -> {C.Q_FILE.name}")

    checks, suspect, summary, rain_orig, rain_corr, comp = rain_qc(rain)
    print("rain checks:", checks)
    print(f"suspect station-years set to missing: {len(suspect)}")
    print(suspect.to_string(index=False))

    rain_orig.to_csv(C.OUT / "rain_qc_original.csv")
    rain_corr.to_csv(C.OUT / "rain_qc_corrected.csv")
    suspect.to_csv(C.OUT / "qc_rain_suspect_station_years.csv", index=False)
    summary.to_csv(C.OUT / "qc_rain_station_summary.csv", index_label="station")

    dq = discharge_qc(q)
    dq.to_csv(C.OUT / "qc_discharge_summary.csv", index=False)
    print(dq.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.2, 6.5))
    im = ax.imshow(comp.values, aspect="auto", cmap="viridis", vmin=0, vmax=100)
    ax.set_xticks(range(comp.shape[1]), comp.columns)
    ax.set_yticks(range(comp.shape[0]), comp.index, fontsize=6)
    for _, r in suspect.iterrows():
        i, j = list(comp.index).index(r.station), list(comp.columns).index(r.year)
        ax.plot(j, i, "x", color="red", ms=6, mew=1.5)
    ax.set_xlabel("Year")
    ax.set_title("Hourly data completeness (%); x = suspect station-year set to missing", loc="left", fontsize=9)
    fig.colorbar(im, ax=ax, label="Complete hours (%)")
    fig.savefig(C.OUT / "qc_rain_completeness.png", dpi=300, bbox_inches="tight")
    print("written to", C.OUT)


if __name__ == "__main__":
    main()
