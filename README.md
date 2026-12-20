# Upper Chi tank model: rainfall-swap and variance-decomposition framework

Code for the study *[title to be finalised]* by Kwanchai Pakoksung (Khon Kaen University).

The framework tests which areal rainfall method (arithmetic mean AM, Thiessen THI, Delaunay interpolation DEL) and how many tanks (2, 3 or 4) suit an hourly Sugawara tank model. It separates the effect of the rainfall used to run the model from the effect of the rainfall used to calibrate it. The test basin is the Upper Chi River Basin, Thailand (four gauges: E.5, E.6C, E.23, E.21; 2020–2025).

The workflow has five parts:

1. Annual rainfall quality control and correction of discharge level shifts
2. Hourly areal rainfall by AM, THI and DEL, with a leave-one-station-out test
3. Cascade calibration with Differential Evolution (KGE objective, 3 seeds)
4. A full rainfall-swap matrix: every parameter set run with every rainfall input
5. Balanced variance decomposition of per-year KGE, Sobol sensitivity analysis and water-balance checks

## Requirements

Python 3.10 or later. The results were produced with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, numba 0.68, shapely 2.2, pyshp 3.2 and matplotlib 3.11.

```
pip install -r requirements.txt
```

scipy 1.11 or later is needed for `scipy.stats.sobol_indices`, and shapely 2.0 or later for `shapely.contains_xy`.

## Input data (folder `data/`)

| File | Content | Source |
|---|---|---|
| `rain_hourly_clean_selected.csv` | Hourly rainfall, 42 gauges, 2020–2025 (mm/h) | Hydro-Informatics Institute (HII) open data |
| `rain_station_coords.csv` | `station, lon, lat` of the 42 gauges | HII |
| `discharge_hourly_clean.csv` | Hourly discharge at E.5, E.23, E.6C, E.21 (m³/s) | Royal Irrigation Department (RID) |
| `Runoff_station_coor.csv` | Coordinates of the four discharge gauges | RID |
| `eto_RID_ModifiedPenman.csv` | Monthly reference evapotranspiration (mm/day), Modified Penman | RID |
| `E21_subbasin.shp` (+ `.dbf`, `.shx`, `.prj`) | Sub-basins A1–A4, WGS84 | This study |

Hourly rainfall is available from the HII open data catalogue: http://tiservice.hii.or.th/opendata/data_catalog/hourly_rain/

Discharge and evapotranspiration data were obtained from RID: https://hyd-app-db.rid.go.th/hydro3hd_admsl.html

[Author: state here whether the RID files are included in this repository or must be requested from RID.]

## How to run

All settings (file paths, calibration and validation windows, QC threshold, discharge corrections) are in `config.py`. The model (tank model, sub-basin linear reservoir, Muskingum reaches with loss fractions) is in `model.py`.

Run the scripts in order from the repository folder:

```
python 01_qc.py               # rainfall QC, discharge level-shift correction
python 02_areal_rain.py       # AM, THI, DEL areal rainfall; leave-one-station-out test
python 03_calibrate.py        # 54 calibrations (3 methods x 3 tank numbers x 3 seeds x 2 rainfall versions)
python 04_swap.py             # rainfall swap: 324 runs
python 05_evaluate.py         # KGE, r, alpha, beta, NSE, PBIAS per gauge, period and year
python 06_compare.py          # variance decomposition and swap matrix
python 07_sensitivity.py 2048 # Sobol indices, n = 2048 base samples
python 08_checks.py           # water balance, volumes, parameters on bounds
```

`03_calibrate.py` and `07_sensitivity.py` accept `--workers N` to run in parallel. With 2 cores, calibration takes about 1.5–2 h and can be resumed if stopped. With n = 2048, the Sobol analysis runs 114,688 model runs per rainfall method.

## Outputs (folder `output/`)

| Folder or file | Content |
|---|---|
| `qc_*.csv`, `rain_qc_*.csv`, `discharge_qc.csv` | QC results and corrected inputs |
| `areal_rain_*.csv`, `loso_*.csv` | Areal rainfall and leave-one-station-out scores |
| `calib/` | Calibrated parameters, one JSON file per set |
| `swap/` | Per-year KGE of every rainfall-swap run |
| `eval/` | Calibration and validation metrics |
| `compare/` | Variance shares, swap matrix, loss solutions |
| `sensitivity/` | Sobol first- and total-order indices with bootstrap confidence intervals |
| `checks/` | Water-balance closure, volumes, parameters on bounds |

## Reproducibility

Every random step uses a fixed seed. Differential Evolution uses `seed x 100 + stage` for each calibration stage, so the same input files give the same parameters.

## Citation

Code: Pakoksung, K. Upper Chi tank model: rainfall-swap and variance-decomposition framework (v1.0). Zenodo. https://doi.org/10.5281/zenodo.25456084

Article: [Author: add the article reference after publication.]

## Licence

MIT (see `LICENSE`).

## Contact

Kwanchai Pakoksung, Department of Civil Engineering, Faculty of Engineering, Khon Kaen University. kwanpak@kku.ac.th
