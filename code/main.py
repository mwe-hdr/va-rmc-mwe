import pandas as pd
import pyodbc
import numpy as np
import os
import sys
import time
from pathlib import Path
import shutil

# --------------------------------------------------
# PROJECT PATH RESOLUTION
# --------------------------------------------------

# This file = mwe.01/code/main.py
CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = DATA_DIR / "runs"
INPUT_BASE_DIR = DATA_DIR / "input"
OUTPUT_BASE_DIR = DATA_DIR / "output"

# Ensure base dirs exist
for d in [DATA_DIR, RUNS_DIR, INPUT_BASE_DIR, OUTPUT_BASE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

START_TIME = time.perf_counter()

start_year = 2023
end_year   = 2025   # inclusive range

YEAR_PREFIX = f"{start_year}_{end_year}"

# Timestamped run folder
timestamp = time.strftime("%Y%m%d_%H%M%S")

run_dir = RUNS_DIR / f"run_{timestamp}"
input_dir = run_dir / "inputs"
output_dir = run_dir / "outputs"
code_dir = run_dir / "code"

for d in [run_dir, input_dir, output_dir, code_dir]:
    d.mkdir(parents=True, exist_ok=True)

log_file = run_dir / "logfile.txt"

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line + "\n")

# Save a copy of this script into run/code
try:
    shutil.copy(__file__, code_dir / "main.py")
except:
    pass

log("🚀 Script started")
log(f"📁 Run directory: {run_dir}")

# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

log("🔌 Connecting to SQL Server...")

conn = pyodbc.connect(
    "DRIVER={ODBC Driver 18 for SQL Server};"
    "SERVER=OMAPI-HCADB19;"
    "DATABASE=CLIENT;"
    "Trusted_Connection=yes;"
    "TrustServerCertificate=yes;"
)

log("✅ Connected to database")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_sql("SELECT * FROM rmc.emergency", conn)
log(f"✅ Loaded {len(df):,} records from database")
df_raw = df.copy()

# --------------------------------------------------
# PSYCH VS NON-PSYCH SPLIT
# --------------------------------------------------

# df_psych = df[df["patient_type"] == "Psych"].copy()
# df_non_psych = df[df["patient_type"] != "Psych"].copy()

df = df[df["patient_type"] == "Psych"].copy()
df_raw = df[df["patient_type"] == "Psych"].copy()

# --------------------------------------------------
# CANONICAL START/END 
# --------------------------------------------------

log("🛠️ Creating canonical start/end timestamps (ED → TRIAGE → VISIT fallback)")

# Convert all relevant columns to datetime once
for col in [
    "ed_start_dtm", "ed_end_dtm",
    "triage_start_dtm", "triage_stop_dtm",
    "visit_dtm"
]:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")

# --------------------------------------------------
# DEFINE FALLBACK MASKS
# --------------------------------------------------

# ED missing (both null)
ed_missing_mask = df["ed_start_dtm"].isna() & df["ed_end_dtm"].isna()

# TRIAGE incomplete (either start OR stop missing)
triage_incomplete_mask = (
    df["triage_start_dtm"].isna() | df["triage_stop_dtm"].isna()
)

# VISIT fallback (new rule)
visit_fallback_mask = ed_missing_mask & triage_incomplete_mask

# --------------------------------------------------
# INITIALIZE WITH ED
# --------------------------------------------------

df["start_dtm"] = df["ed_start_dtm"]
df["end_dtm"]   = df["ed_end_dtm"]

# --------------------------------------------------
# FALLBACK 1: TRIAGE (only if ED missing AND triage complete)
# --------------------------------------------------

triage_valid_mask = ed_missing_mask & ~triage_incomplete_mask

df.loc[triage_valid_mask, "start_dtm"] = df.loc[triage_valid_mask, "triage_start_dtm"]
df.loc[triage_valid_mask, "end_dtm"]   = df.loc[triage_valid_mask, "triage_stop_dtm"]

# --------------------------------------------------
# FALLBACK 2: VISIT (new logic)
# --------------------------------------------------

visit_valid_mask = visit_fallback_mask & df["visit_dtm"].notna()

df.loc[visit_valid_mask, "start_dtm"] = df.loc[visit_valid_mask, "visit_dtm"]
df.loc[visit_valid_mask, "end_dtm"]   = (
    df.loc[visit_valid_mask, "visit_dtm"] + pd.Timedelta(minutes=1)
)

# --------------------------------------------------
# LOGGING
# --------------------------------------------------

log("✅ Canonical timestamps created")
log(f"   ↪ TRIAGE fallback applied to {triage_valid_mask.sum():,} records")
log(f"   ↪ VISIT fallback applied to {visit_valid_mask.sum():,} records")

# --------------------------------------------------
# SAVE ENRICHED INPUT SNAPSHOT
# --------------------------------------------------

# Raw extract (true source snapshot)
raw_input_path = input_dir / f"{YEAR_PREFIX}_rmc_client_raw_extract.csv"
df_raw.to_csv(raw_input_path, index=False)

# After transformations
processed_input_path = input_dir / f"{YEAR_PREFIX}_rmc_client_enriched.csv"

# --------------------------------------------------
# DERIVED TIMING METRICS (minutes)
# door-to-triage = triage_start - visit_dtm
# triage-to-provider = ed_start - triage_stop
# provider-to-disposition = ed_end - ed_start
# boarding_time = boarding_end - boarding_start
# total_los = end_dtm - start_dtm
# --------------------------------------------------

# Ensure datetime-like columns are present (they were converted above where possible)
def diff_minutes(later, earlier):
    return (later - earlier).dt.total_seconds() / 60

if 'triage_start_dtm' in df.columns and 'visit_dtm' in df.columns:
    df['door_to_triage_minutes'] = diff_minutes(pd.to_datetime(df['triage_start_dtm']), pd.to_datetime(df['visit_dtm']))
else:
    df['door_to_triage_min'] = None

if 'ed_start_dtm' in df.columns and 'triage_stop_dtm' in df.columns:
    df['triage_to_provider_minutes'] = diff_minutes(pd.to_datetime(df['ed_start_dtm']), pd.to_datetime(df['triage_stop_dtm']))
else:
    df['triage_to_provider_min'] = None

if 'ed_end_dtm' in df.columns and 'ed_start_dtm' in df.columns:
    df['provider_to_disposition_minutes'] = diff_minutes(pd.to_datetime(df['ed_end_dtm']), pd.to_datetime(df['ed_start_dtm']))
else:
    df['provider_to_disposition_min'] = None

if 'boarding_start_dtm' in df.columns and 'boarding_end_dtm' in df.columns:
    df['boarding_time_minutes'] = diff_minutes(pd.to_datetime(df['boarding_end_dtm']), pd.to_datetime(df['boarding_start_dtm']))
else:
    df['boarding_time_min'] = None

# total LOS (end_dtm - start_dtm) — these columns should exist from canonical logic
df['total_los_minutes'] = diff_minutes(pd.to_datetime(df['end_dtm']), pd.to_datetime(df['start_dtm']))

# Round numeric minutes to 2 decimals and coerce non-numeric to NaN
for col in ['door_to_triage_minutes','triage_to_provider_minutes','provider_to_disposition_minutes','boarding_time_minutes','total_los_minutes']:
    df[col] = pd.to_numeric(df[col], errors='coerce').round(2)

df.to_csv(processed_input_path, index=False)

log(f"📥 Saved raw input snapshot : {raw_input_path}")
log(f"📥 Saved enriched input snapshot (with canonical timestamps): {processed_input_path}")

# --------------------------------------------------
# SANKY VARS
# --------------------------------------------------

def simplify_disposition(x):
    x = str(x).lower()
    if "admit" in x:
        return "Admit"
    elif "discharge" in x:
        return "Discharge"
    elif "lwbs" in x:
        return "LWBS"
    elif "psych" in x:
        return "Psych"
    elif "ob" in x:
        return "OB"
    else:
        return "Other"

df_flow = df.copy()

# Flags for stage completion
df_flow["has_triage"] = df_flow["triage_start_dtm"].notna()
df_flow["has_ed"]     = df_flow["ed_start_dtm"].notna()

# Simplify disposition
df_flow["disposition_simple"] = df_flow["disch_disp_desc"].apply(simplify_disposition)

links = []

# ----------------------------------------
# 1. Arrival → Triage / No Triage
# ----------------------------------------
links.append({
    "source": "Arrival",
    "target": "Triage",
    "value": df_flow["has_triage"].sum()
})

links.append({
    "source": "Arrival",
    "target": "No Triage",
    "value": (~df_flow["has_triage"]).sum()
})

# ----------------------------------------
# 2. Triage → ED or Exit
# ----------------------------------------
triage_df = df_flow[df_flow["has_triage"]]

links.append({
    "source": "Triage",
    "target": "ED Treatment",
    "value": triage_df["has_ed"].sum()
})

links.append({
    "source": "Triage",
    "target": "Left Before ED",
    "value": (~triage_df["has_ed"]).sum()
})

# ----------------------------------------
# 3. ED → Disposition
# ----------------------------------------
ed_df = df_flow[df_flow["has_ed"]]

disp_counts = ed_df["disposition_simple"].value_counts()

for disp, count in disp_counts.items():
    links.append({
        "source": "ED Treatment",
        "target": disp,
        "value": count
    })

links_df = pd.DataFrame(links)

import plotly.graph_objects as go

labels = list(set(links_df["source"]).union(set(links_df["target"])))
label_map = {label: i for i, label in enumerate(labels)}

fig = go.Figure(data=[go.Sankey(
    node = dict(
        pad=15,
        thickness=20,
        label=labels
    ),
    link = dict(
        source=links_df["source"].map(label_map),
        target=links_df["target"].map(label_map),
        value=links_df["value"]
    )
)])

fig.show()

# --------------------------------------------------
# DATETIME PREP
# --------------------------------------------------

df['start_dtm'] = pd.to_datetime(df['start_dtm'], errors='coerce')
df['end_dtm']   = pd.to_datetime(df['end_dtm'], errors='coerce')

# Drop only records where we truly cannot recover
df = df.dropna(subset=['start_dtm', 'end_dtm'])

# --------------------------------------------------
# FIX NEGATIVE OR ZERO-LENGTH VISITS
# --------------------------------------------------

invalid_duration_mask = df['end_dtm'] < df['start_dtm']

# Impute end = start + 140 minute
df.loc[invalid_duration_mask, 'end_dtm'] = (
    df.loc[invalid_duration_mask, 'start_dtm'] + pd.Timedelta(minutes=140)
)

# Optional: also catch exact-equal timestamps (0-minute stays)
zero_length_mask = df['end_dtm'] == df['start_dtm']

df.loc[zero_length_mask, 'end_dtm'] = (
    df.loc[zero_length_mask, 'start_dtm'] + pd.Timedelta(minutes=1)
)

# Logging
log(f"🛠️ Fixed {invalid_duration_mask.sum():,} negative-duration records")
log(f"🛠️ Fixed {zero_length_mask.sum():,} zero-length records")

# --------------------------------------------------
# DEFINE MULTI-YEAR CALENDAR
# --------------------------------------------------

year_start = pd.Timestamp(f"{start_year}-01-01 00:00:00")
year_end   = pd.Timestamp(f"{end_year}-12-31 23:59:00")

intervals = pd.date_range(start=year_start, end=year_end, freq="1min")

log(f"📅 Calendar built: {year_start} → {year_end} ({len(intervals):,} minutes)")

# --------------------------------------------------
# FILTER RECORDS
# --------------------------------------------------

df = df[
    (df['start_dtm'] <= year_end) &
    (df['end_dtm'] >= year_start)
].copy()

log(f"🔎 Records overlapping range: {len(df):,}")

# --------------------------------------------------
# NORMALIZE ACUITY
# --------------------------------------------------

df['acuity_name'] = (
    df['acuity_level']
    .astype(str)
    .str.strip()
    .replace({'': np.nan})
    .map({
        'Non-Urgent': '5-Non-Urgent',
        'Less Urgent': '4-Less Urgent',
        'Urgent': '3-Urgent',
        'Emergent': '2-Emergent',
        'Immediate': '1-Immediate',
    })
    .fillna('0-Unknown')
)

acuities = df['acuity_name'].unique()

# --------------------------------------------------
# CLIP VISITS
# --------------------------------------------------

df['start'] = df['start_dtm'].clip(lower=year_start, upper=year_end)
df['end']   = df['end_dtm'].clip(lower=year_start, upper=year_end)
df['end']   = df['end'] + pd.Timedelta(minutes=1)

# --------------------------------------------------
# EVENT ENGINE
# --------------------------------------------------

start_events = df[['acuity_name', 'start']].rename(columns={'start': 'interval'})
start_events['delta'] = 1

end_events = df[['acuity_name', 'end']].rename(columns={'end': 'interval'})
end_events['delta'] = -1

events = pd.concat([start_events, end_events])

events = events[
    (events['interval'] >= year_start) &
    (events['interval'] <= year_end)
]

events = (
    events.groupby(['acuity_name', 'interval'], as_index=False)['delta']
    .sum()
    .sort_values(['acuity_name', 'interval'])
)

# --------------------------------------------------
# BUILD TIME GRID
# --------------------------------------------------

base = pd.MultiIndex.from_product(
    [acuities, intervals],
    names=['acuity_name', 'interval']
).to_frame(index=False)

ts = base.merge(events, on=['acuity_name', 'interval'], how='left')
ts['delta'] = ts['delta'].fillna(0)

# --------------------------------------------------
# BASELINE CARRYOVER
# --------------------------------------------------

initial_counts = (
    df[
        (df['start_dtm'] < year_start) &
        (df['end_dtm'] >= year_start)
    ]
    .groupby('acuity_name')
    .size()
)

# --------------------------------------------------
# FINAL CENSUS
# --------------------------------------------------

ts['census'] = ts.groupby('acuity_name')['delta'].cumsum()
ts['census'] += ts['acuity_name'].map(initial_counts).fillna(0)

rmc_emergency_ts = ts[['acuity_name', 'interval', 'census']]

rmc_emergency_ts["census"] = (
    pd.to_numeric(rmc_emergency_ts["census"], errors="coerce")
    .round()
    .astype("Int64")
)

# --------------------------------------------------
# NON-ACUITY ROLLUP (collapse across acuity)
# --------------------------------------------------

rmc_emergency_rollup = (
    rmc_emergency_ts
    .groupby("interval", as_index=False)["census"]
    .sum()
)

# Ensure clean integer typing
rmc_emergency_rollup["census"] = (
    pd.to_numeric(rmc_emergency_rollup["census"], errors="coerce")
    .round()
    .astype("Int64")
)

# --------------------------------------------------
# EXPORT OUTPUTS (Run folder)
# --------------------------------------------------

# --- ACUITY VERSION ---
acuity_output = output_dir / f"{YEAR_PREFIX}_rmc_emergency_ts.acuity.csv"
rmc_emergency_ts.to_csv(acuity_output, index=False)

log(f"📤 Saved acuity output: {acuity_output} ({len(rmc_emergency_ts):,} rows)")

# --- NON-ACUITY ROLLUP ---
rollup_output = output_dir / f"{YEAR_PREFIX}_rmc_emergency_ts.non-acuity-rollup.csv"
rmc_emergency_rollup.to_csv(rollup_output, index=False)

log(f"📤 Saved rollup output: {rollup_output} ({len(rmc_emergency_rollup):,} rows)")

# Per-acuity
for acuity, sub_df in rmc_emergency_ts.groupby('acuity_name'):
    safe_name = acuity.replace(' ', '_').replace('-', '_')
    file_path = output_dir / f"{YEAR_PREFIX}_rmc_ed_{safe_name}.csv"
    sub_df.to_csv(file_path, index=False)
    log(f"📤 Saved acuity file: {file_path}")  

# --------------------------------------------------
# OPTIONAL: COPY FINAL OUTPUTS TO BASE /data/output
# --------------------------------------------------

# for file in output_dir.glob("*.csv"):
#     shutil.copy(file, OUTPUT_BASE_DIR / file.name)

# log(f"📦 Copied outputs to: {OUTPUT_BASE_DIR}")

# --------------------------------------------------
# EXPORT PER-YEAR OUTPUTS
# --------------------------------------------------

log("📆 Creating per-year outputs...")

# Add year column once
rmc_emergency_ts["year"] = rmc_emergency_ts["interval"].dt.year

for year, year_df in rmc_emergency_ts.groupby("year"):

    # ---- FULL YEAR FILE ----
    year_output = output_dir / f"{year}_rmc_emergency_ts.csv"
    year_df.drop(columns=["year"]).to_csv(year_output, index=False)

    log(f"📤 Saved yearly output: {year_output} ({len(year_df):,} rows)")

    # ---- PER-ACUITY WITHIN YEAR ----
    for acuity, sub_df in year_df.groupby("acuity_name"):
        safe_name = acuity.replace(" ", "_").replace("-", "_")

        file_path = output_dir / f"{year}_rmc_ed_{safe_name}.csv"
        sub_df.drop(columns=["year"]).to_csv(file_path, index=False)

        log(f"📤 Saved yearly acuity file: {file_path}")

    # ---- NON-ACUITY YEAR ROLLUP ----
    year_rollup = (
        year_df
        .groupby("interval", as_index=False)["census"]
        .sum()
    )

    year_rollup_output = output_dir / f"{year}_rmc_emergency_ts.non-acuity-rollup.csv"
    year_rollup.to_csv(year_rollup_output, index=False)

    log(f"📤 Saved yearly rollup: {year_rollup_output}")

# --------------------------------------------------
# FINALIZE
# --------------------------------------------------

elapsed = time.perf_counter() - START_TIME
log(f"✅ Completed in {elapsed:.2f} seconds test git test git")