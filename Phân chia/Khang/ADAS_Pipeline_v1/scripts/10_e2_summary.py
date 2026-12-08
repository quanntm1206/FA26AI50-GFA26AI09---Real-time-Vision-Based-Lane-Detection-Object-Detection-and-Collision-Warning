"""Summarise E2 phone runs (protocols/protocol_e2_phone.json metrics) into one JSON.

  python scripts/10_e2_summary.py --m1 <outputs/..._phone_m1_...> [...] --m2 <outputs/..._phone_m2_...> [...]

M1 folder: frames.jsonl + run.json from the app. M2 folder: the phone side (stream.jsonl, acks.jsonl, run.json) and the
PC runner output it points to (outputs/<utc>_run_phone_m2_<tag>/frames.jsonl, found by tag). Latency: p50 / p95 after
20 warm-up frames.
"""

import argparse
import datetime
import json
from pathlib import Path

import numpy as np

WARMUP = 20
HERE = Path(__file__).resolve().parents[1]


def pct(v):
    v = np.asarray([x for x in v if x is not None], float)
    if not len(v):
        return None
    return {
        "p50": float(np.percentile(v, 50)),
        "p95": float(np.percentile(v, 95)),
        "mean": float(v.mean()),
        "n": int(len(v)),
    }


def jl(p: Path):
    return (
        [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if p.exists()
        else []
    )


def gps_block(rows):
    v = [r.get("ego_speed_mps") for r in rows]
    thw = [r.get("thw_s") for r in rows if r.get("thw_s") is not None]
    return {
        "frames_with_speed": sum(x is not None for x in v),
        "fcw_frames": {
            n: sum(r["fcw_level"] == k for r in rows)
            for k, n in enumerate(["Safe", "Warning", "Critical"])
        },
        "fcw_muted_low_speed_frames": sum(
            bool(r.get("fcw_muted_low_speed")) for r in rows
        ),
        "thw_s": pct(thw),
        "thw_below_0.6s_frames": sum(t < 0.6 for t in thw),
        "thw_below_2.5s_frames": sum(t < 2.5 for t in thw),
    }


def m1(d: Path):
    rows = jl(d / "frames.jsonl")
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    body = rows[WARMUP:] if len(rows) > WARMUP else rows
    stages = sorted({k for r in body for k in r["ms"]})
    lat = {k: pct([r["ms"].get(k) for r in body]) for k in stages}
    lat["decode"] = pct([r.get("ms_decode") for r in body])
    lat["decode+process"] = pct(
        [(r.get("ms_decode") or 0) + r["ms"]["e2e"] for r in body]
    )
    therm = [r["thermal"] for r in rows if "thermal" in r]
    return {
        "folder": d.name,
        "n_frames": len(rows),
        "wall_s": run.get("wall_s"),
        "throughput_fps": (len(rows) / run["wall_s"]) if run.get("wall_s") else None,
        "ep": run.get("ep"),
        "parallel": run.get("parallel"),
        "latency_ms": lat,
        "thermal_start": run.get("thermal_start"),
        "thermal_end": run.get("thermal_end"),
        "thermal_series": therm,
        "error": run.get("error"),
        "gps": gps_block(rows),
    }


def m2(d: Path):
    stream = jl(d / "stream.jsonl")
    acks = jl(d / "acks.jsonl")
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    # the PC runner prints "wrote N frames -> <folder>" into the phone folder's pc_runner.log
    log = (d / "pc_runner.log").read_text(encoding="utf-8", errors="replace") if (d / "pc_runner.log").exists() else ""
    hits = [ln.split("-> ", 1)[1].strip() for ln in log.splitlines() if ln.startswith("wrote ") and "-> " in ln]
    pc_dir = Path(hits[-1]) if hits else None
    pc_rows = jl(pc_dir / "frames.jsonl") if pc_dir else []
    pc_run = json.loads((pc_dir / "run.json").read_text()) if pc_dir and (pc_dir / "run.json").exists() else {}
    n, sent = len(stream), sum(bool(r["sent"]) for r in stream)
    body = acks[WARMUP:] if len(acks) > WARMUP else acks
    return {
        "folder": d.name,
        "pc_folder": pc_dir.name if pc_dir else None,
        "frames_due": n,
        "sent": sent,
        "dropped": run.get("dropped"),
        "sent_share": sent / n if n else None,
        "wall_s": run.get("wall_s"),
        "processed_fps": (len(acks) / run["wall_s"]) if run.get("wall_s") else None,
        "rtt_ms": pct([a["rtt_ms"] for a in body]),
        "pc_ms": pct([a["pc_ms"] for a in body]),
        "phone_decode_ms": pct([r["decode_ms"] for r in stream[WARMUP:]]),
        "pc_pipeline_e2e_ms": (pc_run.get("latency_ms") or {}).get("e2e"),
        "detector_backend": pc_run.get("detector_backend"),
        "gps": gps_block(pc_rows) if pc_rows else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1", nargs="*", default=[])
    ap.add_argument("--m2", nargs="*", default=[])
    a = ap.parse_args()
    res = {
        "protocol": "protocols/protocol_e2_phone.json",
        "warmup_frames": WARMUP,
        "m1": [m1(Path(p)) for p in a.m1],
        "m2": [m2(Path(p)) for p in a.m2],
    }
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = HERE / "outputs" / f"{utc}_e2_summary.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])
    print("wrote", out)


if __name__ == "__main__":
    main()
