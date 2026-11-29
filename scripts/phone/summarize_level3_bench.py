"""amendment 58 step 6 (level 3): collate the OpModelBench results pulled by run_level3_bench.ps1 into bench.json.
  python scripts/phone/summarize_level3_bench.py E:/week_runs/a58/level3
Per variant: p50 / p95 (of all timed inferences, pooled over the passes), mean ms, effective Hz, per-run table, CPU fallback info, battery drop
(per run and over the whole variant), max battery / skin temperature (skin from the 10 s `dumpsys thermalservice` samples of the script),
and whether the phone was on battery for every timed run (BatteryManager EXTRA_PLUGGED at run start / end / every 25 inferences, plus dumpsys flags).
The `latency` section has the layout of plot_phone_bench.py (`<id>_lat_<variant>` -> total_ms.p50) so the same chart script draws it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ORDER = ["op_qdq_htp", "op_fp32_cpu", "app_lane_htp", "app_det"]


def pooled(runs: list[dict]) -> dict:
    lat = np.array([x for r in runs for x in r["latency_ms"]], dtype=np.float64)
    return {"n": int(lat.size), "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
            "mean_ms": float(lat.mean()), "hz": float(1000.0 / lat.mean())}


def summarize(raw: Path) -> dict:
    docs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(raw.glob("*_p[0-9].json"))}
    out: dict = {"variants": {}, "latency": {}}
    for v in ORDER:
        tags = [t for t in docs if t.rsplit("_p", 1)[0] == v]
        if not tags:
            continue
        runs, meta = [], {}
        on_battery = True
        for t in tags:
            d = docs[t]
            samples_p = raw / f"{t}.samples.json"
            samples = json.loads(samples_p.read_text(encoding="utf-8")) if samples_p.is_file() else []
            if isinstance(samples, dict):
                samples = [samples]
            dump_powered = any(s.get("powered") for s in samples)
            for r in d.get("runs", []):
                b0, b1 = r["battery_start"]["plugged"], r["battery_end"]["plugged"]
                ok_batt = b0 == 0 and b1 == 0 and not r["plugged_seen"] and not dump_powered
                on_battery &= ok_batt
                runs.append({**{k: r[k] for k in ("p50_ms", "p95_ms", "mean_ms", "hz", "battery_drop_pct", "max_battery_temp_c",
                                                  "max_thermal_status")},
                             "tag": t, "run": r["run"], "battery_pct": [r["battery_start"]["pct"], r["battery_end"]["pct"]],
                             "plugged_start_end": [b0, b1], "on_battery": ok_batt, "latency_ms": r["latency_ms"]})
            skin = [s["skin"] for s in samples if s.get("skin")]
            meta.setdefault("skin_max_c", []).append(max(skin) if skin else None)
            meta.setdefault("dumpsys_samples", []).append(len(samples))
            for k in ("ep", "htp_strict_ok", "htp_strict_error", "det_backend_used", "file", "model_bytes", "warmup_inferences", "error", "refused"):
                if k in d:
                    meta[k] = d[k]
        if not runs:
            out["variants"][v] = {"ok": False, **meta}
            continue
        st = pooled(runs)
        skins = [s for s in meta.pop("skin_max_c") if s is not None]
        out["variants"][v] = {
            "ok": True, **st, "timed_runs": len(runs), "passes": len(tags),
            "battery_drop_pct_total": int(sum(r["battery_drop_pct"] for r in runs)),
            "max_battery_temp_c": max(r["max_battery_temp_c"] for r in runs), "max_skin_temp_c": max(skins) if skins else None,
            "max_thermal_status": max(r["max_thermal_status"] for r in runs), "on_battery_every_timed_run": on_battery,
            "runs": [{k: x[k] for k in x if k != "latency_ms"} for x in runs], **meta}
        for r in runs:
            out["latency"][f"L3_{r['tag']}_r{r['run']}_lat_{v}"] = {"total_ms": {"p50": r["p50_ms"]}}
    out["on_battery_every_timed_run"] = all(x.get("on_battery_every_timed_run", False) for x in out["variants"].values())
    return out


def main() -> int:
    d = Path(sys.argv[1])
    res = summarize(d / "bench_raw")
    (d / "bench.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{'variant':14s} {'p50':>8s} {'p95':>8s} {'mean':>8s} {'Hz':>7s} {'runs':>4s} {'drop%':>5s} {'maxBatC':>7s} {'maxSkin':>7s}")
    for k, v in res["variants"].items():
        if v["ok"]:
            print(f"{k:14s} {v['p50_ms']:8.2f} {v['p95_ms']:8.2f} {v['mean_ms']:8.2f} {v['hz']:7.1f} {v['timed_runs']:4d} "
                  f"{v['battery_drop_pct_total']:5d} {v['max_battery_temp_c']:7.1f} {v['max_skin_temp_c']}")
        else:
            print(k, "FAILED", v.get("error"), v.get("refused"))
    print("on battery for every timed run:", res["on_battery_every_timed_run"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
