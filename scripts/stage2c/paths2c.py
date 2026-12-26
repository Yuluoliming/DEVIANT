"""Stage 2C paths; DEVIANT_2C_DEV=1 redirects every output to a separate dev area (code shake-down on the partial new MC only,
never used for results)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEV = bool(os.environ.get("DEVIANT_2C_DEV"))
DAT = ROOT / "data" / "stage2c"
DDAT = DAT / "dev" if DEV else DAT
RD = DDAT / "replicas"
TOYD = DDAT / "toys"
DSD = DDAT / "toyds"
NEW = DDAT / "ks_mc_new.parquet"
OUT = ROOT / "outputs" / "stage2c" / ("dev" if DEV else "")
K_TOY = int(os.environ.get("DEVIANT_2C_K", "8"))
