"""Fetch road geometry + tags from OpenStreetMap (Overpass API) and cache the raw JSON in data/osm/raw/.
Data (c) OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright).

    python data/osm_fetch.py
"""
import json
import os
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "osm", "raw")
MIRRORS = ["https://overpass-api.de/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
UA = {"User-Agent": "sim-autonomy-research/0.1"}

# key -> (description, Overpass QL selecting the road's ways + regulatory nodes on them, within a bbox)
ROADS = {
    "thamarassery_ghat": ("Thamarassery Churam (Wayanad ghat), NH 766, Kerala, India",
                          'way["highway"]["ref"~"766"](11.49,75.92,11.60,76.05)'),
    "b500_black_forest": ("B 500 Schwarzwaldhochstrasse, Baden-Wuerttemberg, Germany",
                          'way["highway"]["ref"="B 500"](48.55,8.12,48.78,8.32)'),
}


def query(ql_ways):
    q = f"[out:json][timeout:60];({ql_ways};)->.w;.w out tags geom;node(w.w)[\"highway\"~\"traffic_signals|stop|give_way\"];out;"
    last = None
    for attempt in range(6):
        for url in MIRRORS:
            try:
                r = requests.post(url, data={"data": q}, headers=UA, timeout=90)
                if r.status_code == 200 and r.text.lstrip().startswith("{"):
                    return r.json()
                last = f"{url}: HTTP {r.status_code}"
            except requests.RequestException as e:
                last = f"{url}: {e}"
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Overpass failed: {last}")


def main(keys=None):
    os.makedirs(RAW, exist_ok=True)
    for key in keys or ROADS:
        desc, ql = ROADS[key]
        path = os.path.join(RAW, f"{key}.json")
        if os.path.exists(path):
            print(f"{key}: cached")
            continue
        data = query(ql)
        data["_meta"] = dict(key=key, description=desc, query=ql, fetched=time.strftime("%Y-%m-%d %H:%M:%S"),
                             attribution="(c) OpenStreetMap contributors, ODbL 1.0")
        json.dump(data, open(path, "w"))
        ways = [e for e in data["elements"] if e["type"] == "way"]
        nodes = [e for e in data["elements"] if e["type"] == "node"]
        print(f"{key}: {len(ways)} ways, {len(nodes)} regulatory nodes")
        time.sleep(2)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
