"""amendment 59 step 7: compact road table of the app (S12) from the offline OSM extract of scripts/phone/osm_divided.py.

  python scripts/phone/osm_road_asset.py --area E:/week_runs/a59/osm_area.json \
      --out apps/android/app/src/proto/assets/osm_divided_hcm.bin

Writes <out> (binary) and <out without .bin>.json (header). Binary, little-endian:
  magic "OSMD", u32 version (1), u32 n_ways, u32 n_nodes,
  n_ways x { i64 way_id, u8 flags, u32 n_pts },
  n_nodes x { f32 x_east_m, f32 y_north_m }   (all ways back to back, local ENU around the bbox centre, osm_divided.to_enu)
flags: bit0 oneway=yes, bit1 oneway=-1, bit2 dual_carriageway=yes, bit3 divided_way.
`divided_way` = osm_divided.WayIndex.divided() (no GPS bearing) is true at a segment midpoint of the way. It is informational: the app decides
`divided` per fix with the same rule as osm_divided.py (oneway or dual way, and another oneway segment within 40 m whose direction differs by
> 150 deg), from the oneway flags and the geometry here, so the decision depends on the fix and not only on the way.
All highway ways of the extract are kept (two-way roads take part in the nearest-way match).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import osm_divided as od  # noqa: E402

MAGIC = b"OSMD"
VERSION = 1
F_ONEWAY, F_REVERSE, F_DUAL, F_DIVIDED = 1, 2, 4, 8
DEFAULT_AREA = "E:/week_runs/a59/osm_area.json"
DEFAULT_OUT = "apps/android/app/src/proto/assets/osm_divided_hcm.bin"


def way_polylines(ways: list[dict], lat0: float, lon0: float) -> list[np.ndarray]:
    """Per way the (n, 2) float32 ENU polyline (x east, y north, metres) of its nodes."""
    out = []
    for w in ways:
        nd = np.asarray(w["nodes"], float)
        x, y = od.to_enu(nd[:, 0], nd[:, 1], lat0, lon0)
        out.append(np.stack([x, y], axis=1).astype(np.float32))
    return out


def divided_way_flags(index: od.WayIndex) -> np.ndarray:
    """bool per way: divided() at a segment midpoint of the way (bearing unknown). Only oneway segments can be the opposite carriageway."""
    ow = np.nonzero(index.oneway == 1)[0]
    ox1, oy1, ox2, oy2 = index.x1[ow], index.y1[ow], index.x2[ow], index.y2[ow]
    ow_way, ow_brg = index.way[ow], index.bearing[ow]
    res = np.zeros(len(index.ways), bool)
    for j in np.nonzero(index.way_oneway[index.way] | index.dual[index.way])[0]:
        w = int(index.way[j])
        if res[w]:
            continue
        px, py = (index.x1[j] + index.x2[j]) / 2.0, (index.y1[j] + index.y2[j]) / 2.0
        r = od.PARALLEL_DIST_M
        m = (np.minimum(ox1, ox2) - r <= px) & (np.maximum(ox1, ox2) + r >= px) & (np.minimum(oy1, oy2) - r <= py) & (np.maximum(oy1, oy2) + r >= py)
        k = np.nonzero(m & (ow_way != w))[0]
        if not len(k):
            continue
        ax, ay, bx, by = ox1[k], oy1[k], ox2[k], oy2[k]
        dx, dy = bx - ax, by - ay
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        d = np.hypot(px - (ax + t * dx), py - (ay + t * dy))
        k = k[d <= r]
        if len(k) and bool(np.any(od.ang_diff(ow_brg[k], index.bearing[j]) > od.OPPOSITE_DEG)):
            res[w] = True
    return res


def build(area: dict) -> tuple[bytes, dict]:
    ways = area["ways"]
    bb = area["meta"]["bbox"]
    lat0, lon0 = (bb["lat_min"] + bb["lat_max"]) / 2.0, (bb["lon_min"] + bb["lon_max"]) / 2.0
    index = od.WayIndex(ways, lat0, lon0)
    div = divided_way_flags(index)
    polys = way_polylines(ways, lat0, lon0)
    head = [MAGIC, struct.pack("<III", VERSION, len(ways), int(sum(len(p) for p in polys)))]
    for k, w in enumerate(ways):
        fl = (F_ONEWAY if w["oneway"] == "yes" else F_REVERSE if w["oneway"] == "-1" else 0) | (F_DUAL if w["dual_carriageway"] else 0) \
            | (F_DIVIDED if div[k] else 0)
        head.append(struct.pack("<qBI", int(w["id"]), fl, len(polys[k])))
    blob = b"".join(head) + b"".join(p.astype("<f4").tobytes() for p in polys)
    info = {"version": VERSION, "format": "OSMD v1: header, ways {i64 id,u8 flags,u32 n}, nodes {f32 x,f32 y} ENU metres", "origin_lat": lat0,
            "origin_lon": lon0, "m_per_deg": od.M_PER_DEG, "ways": len(ways), "nodes": int(sum(len(p) for p in polys)),
            "segments": int(len(index.x1)), "oneway_ways": int(sum(w["oneway"] != "no" for w in ways)),
            "dual_carriageway_ways": int(sum(bool(w["dual_carriageway"]) for w in ways)), "divided_ways": int(div.sum()),
            "bbox": bb, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(),
            "regenerate": f"python scripts/phone/osm_road_asset.py --area {DEFAULT_AREA} --out {DEFAULT_OUT}"}
    return blob, info


def read_asset(path: Path) -> list[dict]:
    """Inverse of build(): [{id, flags, xy (n, 2) float32}] (tests / debugging)."""
    b = Path(path).read_bytes()
    if b[:4] != MAGIC:
        raise ValueError("not an OSMD asset")
    ver, nw, nn = struct.unpack_from("<III", b, 4)
    if ver != VERSION:
        raise ValueError(f"asset version {ver}")
    off, hdr = 16, []
    for _ in range(nw):
        hdr.append(struct.unpack_from("<qBI", b, off))
        off += 13
    pts = np.frombuffer(b, "<f4", count=nn * 2, offset=off).reshape(-1, 2)
    out, p = [], 0
    for wid, fl, n in hdr:
        out.append({"id": wid, "flags": fl, "xy": pts[p:p + n]})
        p += n
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--area", type=Path, default=Path(DEFAULT_AREA))
    ap.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    a = ap.parse_args(argv)
    blob, info = build(json.loads(a.area.read_text(encoding="utf-8")))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(blob)
    a.out.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
