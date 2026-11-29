"""Post-hoc OSM highway-tag candidates for frozen A73 eval frames.

Overpass is permitted by the owner. These are nearest-way proxies, not verified
road classes: parallel carriageways, overpasses and GPS error remain ambiguous.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import requests

ENDPOINT = "https://overpass-api.de/api/interpreter"
USER_AGENT = "FA26AI71-A73-Research/1.0 (local academic road stratification)"


def distance_to_way(lat: float, lon: float, geometry: list[dict]) -> float:
    scale_x = 111_320 * math.cos(math.radians(lat))
    scale_y = 111_320
    pts = [((p["lon"] - lon) * scale_x, (p["lat"] - lat) * scale_y) for p in geometry]
    if not pts:
        return float("inf")
    best = min(math.hypot(x, y) for x, y in pts)
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        t = min(1.0, max(0.0, -(ax * dx + ay * dy) / (dx * dx + dy * dy))) if dx or dy else 0.0
        best = min(best, math.hypot(ax + t * dx, ay + t * dy))
    return best


def coarse_group(highway: str, ref: str) -> str:
    if highway in {"motorway", "motorway_link", "trunk", "trunk_link"}:
        return "expressway_or_trunk_proxy"
    if highway in {"primary", "primary_link"} and "QL" in ref.upper():
        return "national_route_ref_proxy"
    if highway in {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link"}:
        return "major_road_proxy"
    if highway in {"residential", "living_street", "service", "unclassified"}:
        return "local_road_proxy"
    return "other_highway_tag"


def run(args: argparse.Namespace) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    with args.split.open(encoding="utf-8-sig", newline="") as stream:
        eval_rows = [r for r in csv.DictReader(stream) if r["split"] == "eval" and r["source"] == "A73"
                     and r["lat"] and r["lon"]]
    sample = eval_rows[::4]
    if eval_rows and eval_rows[-1] not in sample:
        sample.append(eval_rows[-1])
    ways = {}
    failed_batches = []
    requests_sent = 0
    for start in range(0, len(sample), 25):
        index = start // 25
        cache = args.out / f"overpass_batch_{index:02d}.json"
        if cache.exists():
            data = json.loads(cache.read_text(encoding="utf-8"))
        else:
            query = "[out:json][timeout:70];(" + "".join(
                f'way(around:100,{r["lat"]},{r["lon"]})["highway"];' for r in sample[start:start + 25]) + ");out tags geom;"
            if requests_sent:
                time.sleep(10)
            try:
                requests_sent += 1
                response = requests.post(ENDPOINT, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=90)
                response.raise_for_status()
                data = response.json()
                if not isinstance(data.get("elements"), list):
                    raise ValueError("Overpass response lacks elements list")
                cache.write_text(json.dumps({"endpoint": ENDPOINT, "query": query,
                                             "response": data}, ensure_ascii=False), encoding="utf-8")
            except (requests.RequestException, ValueError) as exc:
                failed_batches.append({"batch": index, "error": f"{type(exc).__name__}: {exc}"})
                if isinstance(exc, requests.HTTPError) and getattr(exc.response, "status_code", None) == 429:
                    break
                continue
        payload = data.get("response", data)
        for way in payload["elements"]:
            if way.get("type") == "way" and isinstance(way.get("geometry"), list):
                ways[way["id"]] = way
    result = []
    for row in eval_rows:
        lat, lon = float(row["lat"]), float(row["lon"])
        nearest = min(((distance_to_way(lat, lon, way["geometry"]), way) for way in ways.values()),
                      key=lambda item: item[0], default=(float("inf"), None))
        distance, way = nearest
        matched = way is not None and distance <= 40
        tag = way.get("tags", {}) if matched else {}
        highway, ref = tag.get("highway", ""), tag.get("ref", "")
        result.append({"frame_file": row["frame_file"], "lat": row["lat"], "lon": row["lon"],
                       "osm_way_id": way["id"] if matched else "", "distance_m": round(distance, 1) if matched else "",
                       "highway_tag": highway, "ref": ref,
                       "road_proxy": coarse_group(highway, ref) if matched else "unknown"})
    with (args.out / "eval_osm_road.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    summary = {"schema": "a73-eval-osm-road-proxy-v1", "endpoint": ENDPOINT,
               "eval_a73_frames": len(eval_rows), "query_centres": len(sample), "ways": len(ways),
               "matched_within_40m": sum(bool(r["osm_way_id"]) for r in result),
               "requests_sent_this_run": requests_sent,
               "road_proxy_counts": dict(Counter(r["road_proxy"] for r in result)),
               "failed_batches": failed_batches,
               "limitations": "OSM nearest way is not a verified road identity; GPS/parallel roads/overpasses can misassign. Split remains frozen."}
    (args.out / "eval_osm_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
