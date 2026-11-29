"""Diagnostic: how many spawn points pass the route probe per map (same helpers as carla_fa_capture). Writes probe_count_v1.json."""
import json, sys
from pathlib import Path
sys.path.insert(0, r"E:\wt_cursor_safegap\scripts\risk")
import carla_fa_capture as fa  # noqa: E402
import carla  # noqa: E402

proto = json.load(open(r"E:\wt_cursor_safegap\configs\risk\carla_fa_protocol_v1.json", encoding="utf-8"))
client = carla.Client("127.0.0.1", 2000); client.set_timeout(180.0)
out = {}
for m in ("Town04", "Town06"):
    world = client.load_world(m)
    s = world.get_settings(); s.synchronous_mode = True; s.fixed_delta_seconds = 0.05; world.apply_settings(s)
    scored, spawns = fa.select_spawn_points(world, carla, proto, None, None)
    ego_bp = world.get_blueprint_library().filter(proto["ego_blueprint"])[0]
    ok, fr = 0, []
    for road_id, lane_id, s_, sp, wp in scored[:80]:
        ego = world.spawn_actor(ego_bp, sp); sem = fa._attach_semantic(world, carla, ego, proto); world.tick()
        while not sem.queue.empty():
            sem.queue.get_nowait()
        p = fa._probe_spawn(world, carla, ego, sem, world.get_map(), sp, proto["camera"]["mount_xyz_m"])
        ok += p["ok"]; fr.append([round(x["road_fraction"], 3) for x in p["probes"]])
        sem.stop(); sem.destroy(); ego.destroy()
    out[m] = {"spawns": len(spawns), "chain_450m": len(scored), "probed": min(80, len(scored)), "probe_ok": ok, "fractions_first10": fr[:10]}
    s.synchronous_mode = False; world.apply_settings(s)
    print(m, out[m])
json.dump(out, open(r"E:\FA26AI71_Quan\artifacts\t3_ttc_fcw_carla_20261016\probe_count_v1.json", "w"), indent=1)
