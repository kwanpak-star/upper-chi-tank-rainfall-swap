# Upper Chi tank–Muskingum study: code and inputs

Research question: once parameter compensation and year-to-year variability are accounted for,
do the areal rainfall method (AM, Thiessen, Delaunay) and the number of tanks (2, 3, 4) still matter,
and how do errors in the rain data hide in the calibrated parameters?

## Requirements
Python 3.10+ with numpy, pandas, scipy, matplotlib, pyshp, shapely, numba
```
pip install numpy pandas scipy matplotlib pyshp shapely numba
```

## Inputs (folder `data/`)
| file | content | status |
|---|---|---|
| rain_hourly_clean_selected.csv | hourly rain, 42 gauges, 2020–2025 (mm/h) | included |
| discharge_hourly_clean.csv | hourly discharge E.5, E.23, E.6C, E.21 (m³/s), spikes removed | included |
| E21_subbasin.shp (+ .dbf .shx .prj) | 4 sub-basin polygons A1–A4, WGS84 | included |
| Runoff_station_coor.csv | coordinates of the 4 discharge gauges | included |
| rain_station_coords.csv | `station, lon, lat` of the 42 gauges, from rg_E21basin.csv (same positions in the 2020 and 2022 metadata) | included |
| eto_RID_ModifiedPenman.csv | monthly mean reference ET (mm/day); Chaiyaphum row used | included |

Note: `Selected_Discharge.csv` (used by the earlier v03 runs) still holds 13 spikes that
`discharge_hourly_clean.csv` removed (e.g. E.21 1,187.9 m³/s on 2021-10-02 20:00), so the clean file is used here.

## Steps
Step numbers follow the study design; script numbers follow the order you run them.

| step | script to run | what it does | status |
|---|---|---|---|
| 1 | 01_qc.py | rain and discharge QC; sets suspect station-years to missing; corrects the discharge level shifts listed in config.DISCHARGE_SHIFTS and writes output/discharge_qc.csv, which all later steps read | ready |
| 2 | 02_areal_rain.py | AM, THI, DEL areal rain per sub-basin + leave-one-station-out test | ready |
| 3 | model.py (not run by itself) | tank (2/3/4) + sub-basin routing (kc) + Muskingum reach routing and loss; network A1→E.5, A3→E.6C, A2+E.5→E.23, A4+all→E.21 | v2 |
| 4 | 03_calibrate.py | Differential Evolution, KGE, 3 seeds, QC-corrected rain, all methods × tanks | ready |
| 6 | 03_calibrate.py (same run) | same calibration with the original rain (data-error experiment) | ready |
| 5 | 04_swap.py | run every parameter set with every rain input | after 4 and 6 |
| 7 | 05_evaluate.py | calibration/validation KGE, r, alpha, beta, NSE, PBIAS per gauge, period and year | after 4 and 6 |
| 8 | 06_compare.py | variance decomposition, swap matrix, data-error table, loss solutions | after 5 |
| 9 | 07_sensitivity.py | Sobol first- and total-order indices | to come |
| 10 | 08_checks.py | water-balance closure, consistency checks | to come |

Run order, from this folder (`python3` on Linux/Mac, `python` on Windows):
```
python 01_qc.py
python 02_areal_rain.py
python 03_calibrate.py      # 54 jobs (steps 4 and 6), about 1.5-2 h with 2 cores; resumable
python 04_swap.py
python 05_evaluate.py
python 06_compare.py
```
Results go to `output/`.

## Model version v2 (sub-basin routing)
v1 sent each sub-basin's tank runoff straight to its outlet. For the 4,190 km² sub-basin A1 this gave
one-hour spikes (up to about 1,950 m³/s at E.5 on 2022-09-30, observed 357 m³/s). v2 routes each
sub-basin's runoff through a linear reservoir with lag `kc` (1-96 h, calibrated), and widens the upper
bounds that v1 calibrations sat on: h1 to 100, h2 to 200, h3 to 300 mm, b1 to 0.3, a4 (3 tanks) to 0.05,
reach K to 600 h.

Before running v2, move the v1 results out of the way (03_calibrate.py stops if it finds v1 files):
`output/calib`, `output/swap`, `output/eval`, `output/compare` → `output_v1/`.
