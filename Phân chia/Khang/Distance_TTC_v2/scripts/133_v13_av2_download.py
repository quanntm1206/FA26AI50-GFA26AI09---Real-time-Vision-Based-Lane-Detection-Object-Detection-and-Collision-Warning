"""v13: download the external test set — Argoverse 2 Sensor VAL, ring_front_center camera + cuboids + poses + calibration only
(no LiDAR, no other cameras, no map). Anonymous public S3 over HTTPS (bucket `argoverse`, no credentials).

Log choice: all val log ids are listed, sorted, and N_LOGS are drawn with numpy default_rng(seed); the list is written to
protocols/v13_av2_logs.json (it goes into the locked protocol). Downloading is not "opening": no label is read here.

  python scripts/133_v13_av2_download.py [--n 25] [--seed 17] [--workers 16] [--max-gb 30]
"""

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, path_of  # noqa: E402

BUCKET_URL = "https://s3.amazonaws.com/argoverse"  # public bucket (Argoverse user guide: s5cmd --no-sign-request)
PREFIX = "datasets/av2/sensor/val/"
CAMERA = "ring_front_center"
FILES = [
    "annotations.feather",
    "city_SE3_egovehicle.feather",
    "calibration/intrinsics.feather",
    "calibration/egovehicle_SE3_sensor.feather",
]
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
RETRIES = 4


def list_s3(prefix, delimiter=None):
    """Yield (key, size) or common prefixes (when delimiter) of an anonymous ListObjectsV2."""
    token = None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if delimiter:
            q["delimiter"] = delimiter
        if token:
            q["continuation-token"] = token
        with urllib.request.urlopen(
            f"{BUCKET_URL}?{urllib.parse.urlencode(q)}", timeout=60
        ) as r:
            root = ET.fromstring(r.read())
        if delimiter:
            for p in root.findall("s3:CommonPrefixes/s3:Prefix", NS):
                yield p.text
        else:
            for c in root.findall("s3:Contents", NS):
                yield c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)
        if root.find("s3:IsTruncated", NS).text != "true":
            return
        token = root.find("s3:NextContinuationToken", NS).text


def fetch(key, dst: Path, size=None):
    if dst.exists() and (size is None or dst.stat().st_size == size):
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BUCKET_URL}/{urllib.parse.quote(key)}"
    for i in range(RETRIES):
        try:
            tmp = dst.with_suffix(dst.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                f.write(r.read())
            tmp.replace(dst)
            return dst.stat().st_size
        except Exception:  # noqa: BLE001 — network retry
            if i == RETRIES - 1:
                raise
            time.sleep(2 * (i + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-gb", type=float, default=30.0)
    a = ap.parse_args()
    cfg = load_config()
    out = path_of(cfg, "argoverse2") / "sensor" / "val"
    logs = sorted(p[len(PREFIX) :].strip("/") for p in list_s3(PREFIX, "/"))
    pick = sorted(
        np.random.default_rng(a.seed).choice(logs, size=a.n, replace=False).tolist()
    )
    lst = PROJECT_DIR / "protocols" / "v13_av2_logs.json"
    lst.write_text(
        json.dumps(
            {
                "source": f"{BUCKET_URL}/{PREFIX}",
                "n_val_logs": len(logs),
                "seed": a.seed,
                "rule": "sorted val log ids, numpy.random.default_rng(seed).choice(size=n, replace=False), sorted",
                "camera": CAMERA,
                "logs": pick,
            },
            indent=1,
        )
    )
    print(f"{len(logs)} val logs, picked {len(pick)} -> {lst}")
    total = 0
    for i, log in enumerate(pick):
        jobs = [(f"{PREFIX}{log}/{f}", out / log / f, None) for f in FILES]
        cam = f"{PREFIX}{log}/sensors/cameras/{CAMERA}/"
        jobs += [
            (k, out / log / k[len(PREFIX) + len(log) + 1 :], s) for k, s in list_s3(cam)
        ]
        with ThreadPoolExecutor(a.workers) as ex:
            total += sum(ex.map(lambda j: fetch(*j), jobs))
        print(
            f"[{i + 1}/{len(pick)}] {log}: {len(jobs)} files, total {total / 1e9:.2f} GB",
            flush=True,
        )
        if total / 1e9 > a.max_gb:
            sys.exit(f"stopped: over --max-gb {a.max_gb}")
    print("done")


if __name__ == "__main__":
    main()
