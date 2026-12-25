import json
import pandas as pd

from config import DATA, RAW


def to_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


files = sorted(RAW.glob("results_*.json"))
if not files:
    raise SystemExit(f"no files in {RAW}; run 01_collect.py first")

rows = []
total_api = None
for path in files:
    data = json.loads(path.read_text(encoding="utf-8"))["MRData"]
    total_api = int(data.get("total", 0))
    for race in data["RaceTable"]["Races"]:
        circuit = race.get("Circuit", {})
        for r in race.get("Results", []):
            drv = r.get("Driver", {})
            fastest = r.get("FastestLap", {})
            rows.append({
                "season": to_int(race.get("season")),
                "round": to_int(race.get("round")),
                "race": race.get("raceName"),
                "date": race.get("date"),
                "circuit_id": circuit.get("circuitId"),
                "circuit": circuit.get("circuitName"),
                "country": circuit.get("Location", {}).get("country"),
                "driver_id": drv.get("driverId"),
                "driver": f'{drv.get("givenName", "")} {drv.get("familyName", "")}'.strip(),
                "nationality": drv.get("nationality"),
                "team": r.get("Constructor", {}).get("name"),
                "grid": to_int(r.get("grid")),
                "finish": to_int(r.get("position")),
                "points": to_float(r.get("points")),
                "laps": to_int(r.get("laps")),
                "status": r.get("status"),
                "fastest_rank": to_int(fastest.get("rank")),
            })

df = pd.DataFrame(rows)

before = len(df)
df = df.drop_duplicates(subset=["season", "round", "driver_id"])
df = df.sort_values(["season", "round", "finish"]).reset_index(drop=True)

df.to_csv(DATA / "results.csv", index=False, encoding="utf-8")

print(f"files: {len(files)}")
print(f"rows: {len(df)} (dupes removed: {before - len(df)}), api total: {total_api}")
print(f"seasons: {df.season.min()}-{df.season.max()}, races: {df.groupby(['season', 'round']).ngroups}")
print("missing:")
print(df.isna().sum()[df.isna().sum() > 0].to_string() or "none")
print(f"saved: {DATA / 'results.csv'}")