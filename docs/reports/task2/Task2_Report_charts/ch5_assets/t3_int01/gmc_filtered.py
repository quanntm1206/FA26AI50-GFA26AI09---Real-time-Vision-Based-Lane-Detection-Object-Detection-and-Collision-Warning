import json
D = "/mnt/e/FA26AI71_Quan/artifacts/t3_gmc_ablation_20261016"
out = {}
for split, vs in (("dev", ("protocol", "W480", "W320", "W240")), ("heldout", ("protocol", "W240"))):
    for v in vs:
        m = json.load(open(f"{D}/{split}_{v}/tracking_metrics.json", encoding="utf-8"))
        f, o = m["metrics_kitti_filtered"], m["metrics"]
        out[f"{split}_{v}"] = {"filtered": {k: f[k] for k in ("IDF1", "MOTA", "ID_switches")}, "own_unfiltered": {k: o[k] for k in ("IDF1", "MOTA", "ID_switches")}}
        print(split, v, "filtered", {k: round(f[k], 4) if isinstance(f[k], float) else f[k] for k in ("IDF1", "MOTA", "ID_switches")})
p = out["dev_protocol"]["filtered"]
ok = [v for v in ("W240", "W320", "W480") if out[f"dev_{v}"]["filtered"]["IDF1"] >= p["IDF1"] - 0.005 and out[f"dev_{v}"]["filtered"]["ID_switches"] <= 1.10 * p["ID_switches"]]
out["selection_on_filtered_metric"] = ok[0] if ok else "protocol"
json.dump(out, open(f"{D}/gmc_scale_filtered_v1.json", "w"), indent=1)
print("selected on filtered:", out["selection_on_filtered_metric"])
