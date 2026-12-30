"""Paths shared by every script, relative to the repository root.

Raw NYC Department of Finance downloads stay outside the repo. Point NYC_RAW_DIR at the
folder that holds them (assessment roll folders such as fy26_tc1/, and 01.sales_data/);
it defaults to data/raw/ inside the repo.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
RAW_DIR = Path(os.environ.get("NYC_RAW_DIR", DATA_DIR / "raw"))
INTERIM_DIR = DATA_DIR / "interim"
