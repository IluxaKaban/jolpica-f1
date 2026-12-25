import sys
from pathlib import Path

BASE = Path(__file__).parent

RAW = BASE / "raw"
DATA = BASE / "data"
CHARTS = BASE / "charts"

for folder in (RAW, DATA, CHARTS):
    folder.mkdir(exist_ok=True)

API_URL = "https://api.jolpi.ca/ergast/f1/results.json"
LIMIT = 100
PAUSE = 1.0