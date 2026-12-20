"""Step 2 - hourly areal rainfall per sub-basin by three methods, and a leave-one-station-out test.

Methods
  AM   arithmetic mean of the gauges inside the sub-basin or within AM_BUFFER_KM of its boundary
  THI  Thiessen polygons: each cell of a 1-km grid over the sub-basin takes the nearest available gauge
  DEL  linear interpolation on the Delaunay triangulation of the available gauges; grid cells outside
       the triangulation take the nearest gauge (so DEL equals THI there)
Weights are recomputed for every pattern of available gauges, so a missing gauge is never read as zero.

Writes to output/:
  areal_rain_corrected.csv     hourly areal rain, columns <method>_<sub-basin> (mm/h), QC-corrected gauges
  areal_rain_original.csv      the same from the uncorrected gauges (data-error experiment)
  areal_weights_full.csv       gauge weights per sub-basin when all gauges report
  areal_rain_totals.csv        mean annual areal rain per method and sub-basin
  loso_by_station.csv          hourly and daily RMSE, MAE, bias, correlation of each method at each gauge
  loso_paired.csv              paired comparison of methods (Wilcoxon over gauges, day-block bootstrap)

Run:  python 02_areal_rain.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import shapefile
from shapely.geometry import shape, Point
from shapely import contains_xy
from scipy.spatial import Delaunay, cKDTree
from scipy.stats import wilcoxon
import config as C

GRID_KM = 1.0
AM_BUFFER_KM = 15.0
METHODS = ["AM", "THI", "DEL"]


# ---------- geometry ----------
def load_geometry():
    co = pd.read_csv(C.RAIN_COORDS)
    r = shapefile.Reader(str(C.SUBBASIN_SHP))
    polys = {sr.record["Subbasin_s"]: shape(sr.shape.__geo_interface__) for sr in r.shapeRecords()}
    lon0 = np.mean([p.centroid.x for p in polys.values()])
    lat0 = np.mean([p.centroid.y for p in polys.values()])
    kx, ky = 111.32 * np.cos(np.deg2rad(lat0)), 110.57          # km per degree (local plane)
    to_km = lambda lon, lat: ((np.asarray(lon) - lon0) * kx, (np.asarray(lat) - lat0) * ky)
    return co, polys, to_km


def grid_cells(poly, to_km):
    """Centres of 1-km cells inside the polygon, in km."""
    minx, miny, maxx, maxy = poly.bounds
    x0, y0 = to_km(minx, miny); x1, y1 = to_km(maxx, maxy)
    xs = np.arange(x0 + GRID_KM / 2, x1, GRID_KM); ys = np.arange(y0 + GRID_KM / 2, y1, GRID_KM)
    gx, gy = np.meshgrid(xs, ys)
    kx = (x1 - x0) / (maxx - minx); ky = (y1 - y0) / (maxy - miny)
    lon = minx + (gx - x0) / kx; lat = miny + (gy - y0) / ky
    inside = contains_xy(poly, lon.ravel(), lat.ravel())
    return np.c_[gx.ravel()[inside], gy.ravel()[inside]]


# ---------- point weights for a set of available gauges ----------
def thiessen_weights(pts, targets):
    """Each target takes its nearest gauge. Returns (n_targets, n_gauges)."""
    idx = cKDTree(pts).query(targets)[1]
    W = np.zeros((len(targets), len(pts))); W[np.arange(len(targets)), idx] = 1.0
    return W


def delaunay_weights(pts, targets):
    """Barycentric weights; targets outside the hull (or with < 3 gauges) take the nearest gauge."""
    W = thiessen_weights(pts, targets)
    if len(pts) < 3:
        return W
    tri = Delaunay(pts)
    s = tri.find_simplex(targets)
    ok = s >= 0
    if ok.any():
        T = tri.transform[s[ok]]
        b = np.einsum("ijk,ik->ij", T[:, :2], targets[ok] - T[:, 2])
        bc = np.c_[b, 1 - b.sum(axis=1)]
        verts = tri.simplices[s[ok]]
        Wk = np.zeros((ok.sum(), len(pts)))
        np.put_along_axis(Wk, verts, bc, axis=1)
        W[ok] = Wk
    return W


# ---------- areal rainfall ----------
def areal_rain(R, gxy, cells, am_members):
    stations = list(R.columns)
    vals = R.values
    avail = ~np.isnan(vals)
    pats, inv = np.unique(avail, axis=0, return_inverse=True)
    inv = inv.ravel()
    out = {f"{m}_{sb}": np.full(len(R), np.nan) for m in METHODS for sb in cells}
    full_w = {}
    for p_i, pat in enumerate(pats):
        rows = np.where(inv == p_i)[0]
        if pat.sum() == 0:
            continue
        idx = np.where(pat)[0]
        V = np.nan_to_num(vals[np.ix_(rows, idx)])
        for sb, cxy in cells.items():
            w_thi = thiessen_weights(gxy[idx], cxy).mean(axis=0)
            w_del = delaunay_weights(gxy[idx], cxy).mean(axis=0)
            mem = [k for k, j in enumerate(idx) if stations[j] in am_members[sb]]
            if mem:
                w_am = np.zeros(len(idx)); w_am[mem] = 1 / len(mem)
            else:                                           # no AM gauge reporting: nearest reporting gauge to the centroid
                w_am = thiessen_weights(gxy[idx], cxy.mean(axis=0, keepdims=True))[0]
            for m, w in (("AM", w_am), ("THI", w_thi), ("DEL", w_del)):
                out[f"{m}_{sb}"][rows] = V @ w
                if pat.all():
                    full_w[(m, sb)] = pd.Series(w, index=[stations[j] for j in idx])
    return pd.DataFrame(out, index=R.index), pd.DataFrame(full_w).fillna(0).round(4)


# ---------- leave-one-station-out ----------
def loso(R, gxy, am_members, station_sb):
    stations = list(R.columns); vals = R.values; avail = ~np.isnan(vals)
    pred = {m: np.full(vals.shape, np.nan) for m in METHODS}
    pats, inv = np.unique(avail, axis=0, return_inverse=True); inv = inv.ravel()
    for p_i, pat in enumerate(pats):
        rows = np.where(inv == p_i)[0]
        idx = np.where(pat)[0]
        if len(idx) < 2:
            continue
        for j in idx:
            others = idx[idx != j]
            V = np.nan_to_num(vals[np.ix_(rows, others)])
            tgt = gxy[[j]]
            pred["THI"][rows, j] = V @ thiessen_weights(gxy[others], tgt)[0]
            pred["DEL"][rows, j] = V @ delaunay_weights(gxy[others], tgt)[0]
            sb = station_sb.get(stations[j])
            if sb:                                   # AM: other gauges of the same sub-basin set
                mem = [k for k, o in enumerate(others) if stations[o] in am_members[sb]]
                if mem:
                    pred["AM"][rows, j] = V[:, mem].mean(axis=1)
    return {m: pd.DataFrame(p, index=R.index, columns=stations) for m, p in pred.items()}


def scores(obs, prd):
    ok = obs.notna() & prd.notna()
    o, p = obs[ok], prd[ok]
    if len(o) < 100:
        return dict(n=len(o), RMSE=np.nan, MAE=np.nan, bias=np.nan, corr=np.nan)
    return dict(n=len(o), RMSE=np.sqrt(((p - o) ** 2).mean()), MAE=(p - o).abs().mean(),
                bias=(p - o).mean(), corr=np.corrcoef(o, p)[0, 1])


def main():
    co, polys, to_km = load_geometry()
    R = pd.read_csv(C.OUT / "rain_qc_corrected.csv", parse_dates=["Datetime"], index_col="Datetime")
    R0 = pd.read_csv(C.OUT / "rain_qc_original.csv", parse_dates=["Datetime"], index_col="Datetime")
    co = co.set_index("station").loc[R.columns]
    gxy = np.c_[to_km(co.lon.values, co.lat.values)]
    cells = {sb: grid_cells(polys[sb], to_km) for sb in C.SUBBASINS}
    print("grid cells per sub-basin (~km2):", {k: len(v) for k, v in cells.items()})

    am_members, station_sb = {}, {}
    for sb in C.SUBBASINS:
        p = polys[sb]
        d = {s: p.distance(Point(co.loc[s, "lon"], co.loc[s, "lat"])) * 111.0 for s in R.columns}
        am_members[sb] = [s for s, v in d.items() if v <= AM_BUFFER_KM]
        for s in am_members[sb]:
            station_sb.setdefault(s, sb)
    print("AM gauges:", am_members)

    for tag, data in (("corrected", R), ("original", R0)):
        A, W = areal_rain(data, gxy, cells, am_members)
        A.to_csv(C.OUT / f"areal_rain_{tag}.csv", float_format="%.4f")
        if tag == "corrected":
            W.to_csv(C.OUT / "areal_weights_full.csv")
            tot = A.groupby(A.index.year).sum(min_count=1).mean().round(0)
            tot.to_frame("mean_annual_mm").to_csv(C.OUT / "areal_rain_totals.csv")
            print("mean annual areal rain (mm):"); print(tot.to_string())
        print(tag, "hours with no gauge:", int(A.iloc[:, 0].isna().sum()))

    P = loso(R, gxy, am_members, station_sb)
    D = R.resample("D").sum(min_count=24)
    rows = []
    for s in R.columns:
        r = {"station": s, "am_subbasin": station_sb.get(s, ""),
             "nn_km": round(np.sort(np.hypot(*(gxy - gxy[list(R.columns).index(s)]).T))[1], 1)}
        for m in METHODS:
            for lvl, o, p in (("h", R[s], P[m][s]), ("d", D[s], P[m][s].resample("D").sum(min_count=24))):
                for k, v in scores(o, p).items():
                    r[f"{lvl}_{k}_{m}"] = v
        rows.append(r)
    L = pd.DataFrame(rows)
    L.to_csv(C.OUT / "loso_by_station.csv", index=False, float_format="%.4f")

    pairs = []
    rng = np.random.default_rng(1)
    for a, b in (("AM", "THI"), ("AM", "DEL"), ("THI", "DEL")):
        for lvl in ("h", "d"):
            x, y = L[f"{lvl}_RMSE_{a}"], L[f"{lvl}_RMSE_{b}"]
            ok = x.notna() & y.notna()
            stat = wilcoxon(x[ok], y[ok])
            pairs.append({"level": lvl, "pair": f"{a} vs {b}", "n_stations": int(ok.sum()),
                          "median_diff": (x[ok] - y[ok]).median(), "first_better_count": int((x[ok] < y[ok]).sum()),
                          "wilcoxon_p": stat.pvalue})
        # day-block bootstrap of pooled hourly RMSE difference (gauges where both methods predict)
        cols = [s for s in R.columns if P[a][s].notna().any() and P[b][s].notna().any()]
        e_a = (P[a][cols] - R[cols]) ** 2; e_b = (P[b][cols] - R[cols]) ** 2
        ok = e_a.notna() & e_b.notna()
        da = e_a.where(ok).resample("D").sum(); db = e_b.where(ok).resample("D").sum(); dn = ok.resample("D").sum()
        sa, sb_, sn = da.sum(axis=1).values, db.sum(axis=1).values, dn.sum(axis=1).values
        diffs = []
        for _ in range(1000):
            k = rng.integers(0, len(sa), len(sa))
            diffs.append(np.sqrt(sa[k].sum() / sn[k].sum()) - np.sqrt(sb_[k].sum() / sn[k].sum()))
        pairs.append({"level": "h pooled bootstrap", "pair": f"{a} vs {b}", "n_stations": len(cols),
                      "median_diff": np.sqrt(sa.sum() / sn.sum()) - np.sqrt(sb_.sum() / sn.sum()),
                      "ci_lo": np.percentile(diffs, 2.5), "ci_hi": np.percentile(diffs, 97.5)})
    pd.DataFrame(pairs).to_csv(C.OUT / "loso_paired.csv", index=False, float_format="%.4g")
    print(pd.DataFrame(pairs).to_string(index=False))
    print("median hourly RMSE:", {m: round(L[f"h_RMSE_{m}"].median(), 3) for m in METHODS})


if __name__ == "__main__":
    main()
