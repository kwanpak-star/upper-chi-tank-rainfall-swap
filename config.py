"""Shared settings for the Upper Chi tank-model study.

Every script imports this file. Change paths or settings here, not in the scripts.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# ---- input files (put them in data/) ----
RAIN_FILE = DATA / "rain_hourly_clean_selected.csv"      # hourly rain, one column per gauge (mm/h)
Q_RAW_FILE = DATA / "discharge_hourly_clean.csv"         # hourly discharge E.5, E.23, E.6C, E.21 (m3/s), 13 spikes removed
Q_FILE = OUT / "discharge_qc.csv"                        # written by 01_qc.py: Q_RAW_FILE with the level shifts below corrected

# Level shifts in the discharge records: a segment recorded with a constant offset (an abrupt jump with no
# rain or upstream cause, then values that continue the earlier trend once the offset is added back).
# (gauge, first hour, last hour, offset added in m3/s, reason)
DISCHARGE_SHIFTS = [
    ("E.23", "2022-09-28 00:00", "2022-10-01 10:00", 162.6,
     "drop of 162.6 m3/s in one hour at 00:00 while E.5 and the rain were rising; segment ends at a 4-hour gap, "
     "after which the record resumes at 427.8 m3/s"),
]
SUBBASIN_SHP = DATA / "E21_subbasin.shp"                 # 4 sub-basin polygons (WGS84), field Subbasin_s
RAIN_COORDS = DATA / "rain_station_coords.csv"           # columns: station, lon, lat  (full precision) -- STILL NEEDED
ETO_FILE = DATA / "eto_RID_ModifiedPenman.csv"           # reference ET -- STILL NEEDED

GAUGES = ["E.5", "E.23", "E.6C", "E.21"]
SUBBASINS = ["A1", "A2", "A3", "A4"]

# ---- rainfall QC ----
# A station-year is treated as missing when its rain total is below this share of what the
# station usually records relative to the mean of all other gauges (zeros recorded during outages).
QC_LOW_RATIO = 0.5
QC_MIN_DAYS = 200          # a year needs at least this many complete days to be judged

# ---- calibration / validation periods (same windows as the earlier v03 runs) ----
PERIODS = {
    "calibration": [("2020", "2020-08-01 07:00", "2020-12-01 09:00"),
                    ("2021", "2021-08-23 16:00", "2021-12-27 19:00"),
                    ("2023", "2023-09-06 23:00", "2023-12-01 18:00"),
                    ("2024", "2024-07-15 03:00", "2024-11-07 12:00")],
    "validation": [("2022", "2022-07-24 08:00", "2022-11-29 16:00"),
                   ("2025", "2025-08-16 00:00", "2025-12-06 18:00")],
}
