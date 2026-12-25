import argparse
import json
import math
import time

import requests

from config import API_URL, LIMIT, PAUSE, RAW

parser = argparse.ArgumentParser()
parser.add_argument("--max-pages", type=int, default=None, help="limit number of pages")
args = parser.parse_args()

session = requests.Session()
session.headers["User-Agent"] = "student-f1-project/1.0"


def fetch(offset):
    for attempt in range(1, 7):
        try:
            resp = session.get(API_URL, params={"limit": LIMIT, "offset": offset}, timeout=60)
            if resp.status_code == 429:
                wait = 60 * attempt
                print(f"rate limit, waiting {wait}s")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as err:
            wait = 5 * attempt
            print(f"error: {err}, retry in {wait}s")
            time.sleep(wait)
    raise SystemExit(f"failed offset={offset}")


def path_for(offset):
    return RAW / f"results_{offset:06d}.json"


first_path = path_for(0)
if first_path.exists():
    first = json.loads(first_path.read_text(encoding="utf-8"))
else:
    first = fetch(0)
    first_path.write_text(json.dumps(first, ensure_ascii=False), encoding="utf-8")

total = int(first["MRData"]["total"])
pages = math.ceil(total / LIMIT)
if args.max_pages:
    pages = min(pages, args.max_pages)
print(f"total={total}, pages={pages}")

downloaded = 0
for i in range(pages):
    offset = i * LIMIT
    path = path_for(offset)
    if path.exists():
        continue
    data = fetch(offset)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.rename(path)
    downloaded += 1
    print(f"page {i + 1}/{pages} saved")
    time.sleep(PAUSE)

print(f"done: {downloaded} new pages -> {RAW}")