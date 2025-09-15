import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--worker-id", type=int, default=0, help="Slurm-prosessi-ID (0..num_workers-1)")
parser.add_argument("--num-workers", type=int, default=1, help="Rinnakkaisten prosessien määrä")
args, _ = parser.parse_known_args()
WORKER_ID = args.worker_id
NUM_WORKERS = args.num_workers
# ------------------------------------------------------

import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from inference import predict_temperature_from_emissions
from utils import unstandardize

def calcmean(ds):
    weights = np.cos(np.deg2rad(ds.lat))
    ds_weighted = ds.weighted(weights)
    return ds_weighted.mean(("lon", "lat"))

CKPT = "runs/exp3/checkpoints/ckpt_epoch_1170.pt"
COND = "../CESM2-LESN_emulator/co2_final.nc"
COND_VAR = "CO2_em_anthro"
TMP = "cond_year"
OUTDIR = "predicted"
TARGET_FILE = "../CESM2-LESN_emulator/splits/fold_1/climate_data_train_fold1.nc"
TARGET_VAR  = "TREFHT"

# Lataa targetin skaalaus
with xr.open_dataset(TARGET_FILE) as ds:
    da0 = ds[TARGET_VAR].load()
    t_mean = float(da0.mean().values)
    t_std  = float(da0.std().values)

import os
os.makedirs(OUTDIR, exist_ok=True)

# Jaetaan vuodet neljän prosessin kesken: kukin prosessi tekee vuodet, joille (Y-1850) % NUM_WORKERS == WORKER_ID
for YEAR in range(1850, 2101):
    if (YEAR - 1850) % NUM_WORKERS != WORKER_ID:
        continue

    OUT = f"{OUTDIR}/pred_TREFHT_{YEAR}.nc"
    print(f"[worker {WORKER_ID}/{NUM_WORKERS}] YEAR={YEAR} -> {OUT}")
    print("mean:", t_mean, "std:", t_std)

    # 1) Vuoden alihilaus
    with xr.open_dataset(COND) as ds:
        ds_year = ds.sel(year=[YEAR]).isel(member_id=[0])
        ds_year.to_netcdf(TMP+"_"+str(YEAR)+".nc")

    # 2) Inferenssi
    da = predict_temperature_from_emissions(
        ckpt_path=CKPT,
        cond_file=TMP+"_"+str(YEAR)+".nc",
        cond_var=COND_VAR,
        out_path=OUT,            # kirjoita tulos
        device="auto",
        batch_size=8,
        stack_dim="year",
        member_dim="member_id",
        lat_name="lat",
        lon_name="lon",
        normalize_cond=True,
        target_mean=None,
        target_std=None,
    )
    da = unstandardize(da, t_mean, t_std) - 273.1
    da.to_netcdf(OUT)
