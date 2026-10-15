"""G5 phone<->PC parity for lane events (protocol lane_events_protocol_v1): build a bench set, run the PC reference
on the same JPEGs, compare with the phone BenchActivity results.

  make   : export 10 fps 1280x720 JPEG frames of one A73 session window + manifest.json (BenchManifest schema,
           camera profile + sidecar already scaled to 1280x720 so phone and PC use identical numbers)
  pc     : PC reference (CLRNet ONNX app crop -> C16 marking every 3rd frame -> LaneEventEngine) on those JPEGs
  parity : phone results.json vs pc.json -> event / per-frame marking / per-frame state agreement (G5)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVENT_TOL_MS = 500
G5 = {"events": 0.90, "marking": 0.95, "state": 0.95}


def scaled_profile(profile_path: Path, width: int = 1280):
    sys.path.insert(0, str(REPO / "src"))
    from adas_baselines.app.lane_events import load_camera_profile  # noqa: PLC0415

    p = load_camera_profile(profile_path)
    s = width / float(p.image_width)
    return dataclasses.replace(p, image_width=width, image_height=int(round(p.image_height * s)),
                               fx=p.fx * s, fy=p.fy * s, cx=p.cx * s, cy=p.cy * s)


def cmd_make(a: argparse.Namespace) -> int:
    import cv2  # noqa: PLC0415

    video = Path(a.drive_root) / "Movies" / "LaneTeach" / f"LaneTeach_{a.session}.mp4"
    if not video.is_file():
        raise SystemExit(f"video not found: {video}")
    prof = scaled_profile(Path(a.profiles) / f"{a.session}.json")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    step = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 29.97) / 10.0)))
    # same frame grid as the full-session run (every `step`-th frame from 0), restricted to the window
    t0, t1 = a.start_s * 1000.0, (a.start_s + a.seconds) * 1000.0
    items, fi = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        pos = cap.get(cv2.CAP_PROP_POS_MSEC)
        take = fi % step == 0
        fi += 1
        if pos > t1:
            break
        if not take or pos < t0:
            continue
        ok, bgr = cap.retrieve()
        if not ok:
            raise SystemExit(f"decode failed at {pos} ms")
        bgr = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
        name = f"f{len(items):05d}.jpg"
        cv2.imwrite(str(out / name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        items.append({"id": f"{a.session}_{len(items):05d}", "file": name, "t_ms": int(round(pos)), "tasks": ["lane_events"]})
    cap.release()
    d = prof.to_dict()
    d["distortion_coefficients"] = list(d["distortion_coefficients"])
    manifest = {"set": a.set, "session": a.session, "start_s": a.start_s, "seconds": a.seconds,
                "camera_profile": d, "items": items}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(items)} frames -> {out}")
    return 0


def _mark(decision) -> list | None:
    """Voted marking as [type, multiplicity]; a decision without a type (voter undecided) == no decision (phone: null)."""
    if decision is None or getattr(decision, "type", None) is None:
        return None
    return [decision.type, decision.multiplicity]


def _norm(m):
    return None if (m is None or m[0] is None) else m


def _providers(ort):
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    av = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in av]


def cmd_pc(a: argparse.Namespace) -> int:
    import cv2  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415

    sys.path.insert(0, str(REPO / "src"))
    from adas_baselines.app.lane_events import LaneEventEngine, _profile_from_mapping  # noqa: PLC0415
    from adas_baselines.app.marking_ref import MarkingRef, ego_geometry_indices  # noqa: PLC0415
    from adas_baselines.app.phone_lane import run_clrnet  # noqa: PLC0415

    bench = Path(a.bench)
    man = json.loads((bench / "manifest.json").read_text(encoding="utf-8"))
    eng = LaneEventEngine(_profile_from_mapping(man["camera_profile"]))
    mref = MarkingRef()
    clr = ort.InferenceSession(a.clrnet, providers=_providers(ort))
    mk_sess = ort.InferenceSession(a.marking, providers=_providers(ort))
    frames, events, last = [], [], None
    for n, it in enumerate(man["items"]):
        bgr = cv2.imread(str(bench / it["file"]))
        if bgr is None:
            raise SystemExit(f"cannot read {it['file']}")
        lanes = run_clrnet(clr, bgr)
        if n % 3 == 0:  # phone BenchRunner: marking on items 1, 4, 7, ... even without lanes (miss pushed to voter)
            last = mref.process(bgr, lanes, onnx_session=mk_sess)
        geo = ego_geometry_indices(lanes, bgr.shape[1], bgr.shape[0]) if lanes else None
        li, ri = (geo[0], geo[1]) if geo is not None else (-1, -1)
        ml = last.results["left"].voted if last and "left" in last.results else None
        mr = last.results["right"].voted if last and "right" in last.results else None
        fe = eng.update(int(it["t_ms"]) * 1_000_000, lanes, li, ri, ml, mr).to_dict()
        frames.append({"t_ms": it["t_ms"], "state": fe["position_state"],
                       "mark_left": _mark(ml), "mark_right": _mark(mr),
                       # diagnostics: raw per-frame decision on marking frames (before the voter)
                       "frame_left": _mark(last.results["left"].decision) if (n % 3 == 0 and last) else None,
                       "frame_right": _mark(last.results["right"].decision) if (n % 3 == 0 and last) else None})
        events += [{"kind": e["type"], "t_ms": e["timestamp_ns"] // 1_000_000} for e in fe["events"]]
    Path(a.out).write_text(json.dumps({"frames": frames, "events": events}, indent=1), encoding="utf-8")
    print(f"PC: {len(frames)} frames, {len(events)} events -> {a.out}")
    return 0


def _phone(results: Path) -> dict:
    doc = json.loads(results.read_text(encoding="utf-8"))
    frames, events, lat = [], [], []
    for row in doc["items"]:
        le = row.get("lane_events")
        if le is None:
            raise SystemExit(f"phone item {row.get('id')} has no lane_events ({row.get('error')})")

        def mk(side):
            v = (le.get(f"marking_{side}") or {}).get("voted") or {}
            return None if v.get("type") is None else [v.get("type"), v.get("multiplicity")]

        frames.append({"t_ms": le["t_ms"], "state": le.get("held_state"), "mark_left": mk("left"), "mark_right": mk("right")})
        events += [{"kind": e["kind"], "t_ms": e["t_ns"] // 1_000_000} for e in le.get("events", [])]
        # per-frame cost: CLRNet + engine every frame, C16 marking on every 3rd item (its ms is repeated on the others)
        lat.append(le["lane_ms"] + le["lane_events_ms"] + (le["mark_ms"] if len(frames) % 3 == 1 else 0.0))
    return {"frames": frames, "events": events, "latency_ms": lat}


def _match_events(a: list[dict], b: list[dict]) -> int:
    used, n = set(), 0
    for x in a:
        best = None
        for j, y in enumerate(b):
            if j in used or y["kind"] != x["kind"] or abs(y["t_ms"] - x["t_ms"]) > EVENT_TOL_MS:
                continue
            if best is None or abs(y["t_ms"] - x["t_ms"]) < abs(b[best]["t_ms"] - x["t_ms"]):
                best = j
        if best is not None:
            used.add(best)
            n += 1
    return n


def parity(phone: dict, pc: dict) -> dict:
    pf, cf = phone["frames"], pc["frames"]
    if [f["t_ms"] for f in pf] != [f["t_ms"] for f in cf]:
        raise SystemExit("phone and PC frame lists differ")
    n = len(cf)
    mk_same = sum((_norm(p["mark_left"]) == _norm(c["mark_left"])) + (_norm(p["mark_right"]) == _norm(c["mark_right"]))
                  for p, c in zip(pf, cf))
    st_same = sum(p["state"] == c["state"] for p, c in zip(pf, cf))
    m = _match_events(pc["events"], phone["events"])
    denom = max(len(pc["events"]), len(phone["events"]))
    ev_rate = m / denom if denom else 1.0
    lat = sorted(phone.get("latency_ms", []))
    r = {"n_frames": n, "pc_events": len(pc["events"]), "phone_events": len(phone["events"]), "events_matched": m,
         "event_rate": ev_rate, "marking_rate": mk_same / (2 * n), "state_rate": st_same / n,
         "phone_latency_ms_p50": lat[len(lat) // 2] if lat else None,
         "phone_latency_ms_p95": lat[int(0.95 * (len(lat) - 1))] if lat else None}
    r["gates"] = {"events": ev_rate >= G5["events"], "marking": r["marking_rate"] >= G5["marking"],
                  "state": r["state_rate"] >= G5["state"]}
    r["G5"] = all(r["gates"].values())
    return r


def cmd_parity(a: argparse.Namespace) -> int:
    pc = json.loads(Path(a.pc).read_text(encoding="utf-8"))
    r = parity(_phone(Path(a.phone)), pc)
    Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--session", required=True)
    m.add_argument("--start-s", type=float, required=True)
    m.add_argument("--seconds", type=float, default=180.0)
    m.add_argument("--drive-root", required=True)
    m.add_argument("--profiles", required=True)
    m.add_argument("--set", required=True)
    m.add_argument("--out", required=True)
    p = sub.add_parser("pc")
    p.add_argument("--bench", required=True)
    p.add_argument("--clrnet", required=True)
    p.add_argument("--marking", required=True)
    p.add_argument("--out", required=True)
    q = sub.add_parser("parity")
    q.add_argument("--phone", required=True)
    q.add_argument("--pc", required=True)
    q.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"make": cmd_make, "pc": cmd_pc, "parity": cmd_parity}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
