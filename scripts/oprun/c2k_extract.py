"""amendment 58 B: comma2k19 raw_log (openpilot 0.5.2 cereal) -> per-segment radar lead and liveCalibration csv. Run with the WSL c2k_venv (pycapnp).

  ~/c2k_venv/bin/python scripts/oprun/c2k_extract.py CEREAL_DIR CHUNK_ZIP INDEX_WSL OUT_DIR
Writes OUT_DIR/<cNNN>_radar.csv (t, status, dRel, vRel, yRel; t = logMonoTime - frame_times[0], as c2k_radar_label.py / c2k_events.py)
and OUT_DIR/<cNNN>_calib.csv (t, e0..e11 = extrinsicMatrix, w0..w8 = warpMatrix2, calStatus).
"""
import bz2
import sys
import zipfile
from pathlib import Path

import capnp
import numpy as np

capnp.remove_import_hook()
CEREAL, ZIP, INDEX, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
log = capnp.load(CEREAL + "/log.capnp", imports=[CEREAL])
z = zipfile.ZipFile(ZIP)
OUT.mkdir(parents=True, exist_ok=True)
for line in INDEX.read_text().splitlines():
    if not line.strip():
        continue
    n, p = line.split(" ", 1)
    seg = Path(p.strip())
    ft0 = float(np.load(seg / "global_pose/frame_times")[0])
    name = f"Chunk_1/{seg.parts[-2].replace('_', '|', 1)}/{seg.parts[-1]}/raw_log.bz2"
    radar, cal = [], []
    for ev in log.Event.read_multiple_bytes(bz2.decompress(z.read(name))):
        w = ev.which()
        t = ev.logMonoTime / 1e9 - ft0
        if w == "live20":
            L = ev.live20.leadOne
            radar.append((t, int(bool(L.status)), float(L.dRel), float(L.vRel), float(L.yRel)))
        elif w == "liveCalibration":
            c = ev.liveCalibration
            cal.append([t, *[float(v) for v in c.extrinsicMatrix], *[float(v) for v in c.warpMatrix2], int(c.calStatus)])
    np.savetxt(OUT / f"{n}_radar.csv", np.array(radar, float).reshape(-1, 5), delimiter=",", header="t,status,dRel,vRel,yRel", comments="", fmt="%.4f")
    hdr = "t," + ",".join(f"e{i}" for i in range(12)) + "," + ",".join(f"w{i}" for i in range(9)) + ",calStatus"
    np.savetxt(OUT / f"{n}_calib.csv", np.array(cal, float).reshape(-1, 23), delimiter=",", header=hdr, comments="", fmt="%.6f")
    print(n, len(radar), len(cal), flush=True)
