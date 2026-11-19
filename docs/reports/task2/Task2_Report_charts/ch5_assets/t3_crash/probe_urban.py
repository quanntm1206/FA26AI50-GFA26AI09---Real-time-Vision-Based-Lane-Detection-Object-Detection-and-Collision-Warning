"""Count spawn points with a junction-free chain >= 150 m and road fraction >= 0.2 at 0/75/150 m (PED family split). Read-only on the sim."""
import json, sys
sys.path.insert(0, r"E:\wt_cursor_safegap\scripts\risk")
import carla_fa_capture as fa  # noqa: E402  (re-exports _attach_semantic, wait_for_frame helpers)
import carla_safe_gap_capture as sg  # noqa: E402
import carla  # noqa: E402

proto = json.load(open(r"E:\wt_cursor_safegap\configs\risk\carla_fa_protocol_v1.json", encoding="utf-8"))
client = carla.Client("127.0.0.1", 2000); client.set_timeout(180.0)
out = {}
for m in ("Town05", "Town10HD"):
    world = client.load_world(m)
    s = world.get_settings(); s.synchronous_mode = True; s.fixed_delta_seconds = 0.05; world.apply_settings(s)
    mp = world.get_map(); cand = []
    for sp in mp.get_spawn_points():
        wp = mp.get_waypoint(sp.location, project_to_road=True); d, cur, ok = 0.0, wp, True
        while d < 150.0:
            nx = cur.next(2.0)
            if not nx:
                ok = False; break
            cur = nx[0]
            if cur.is_junction:
                ok = False; break
            d += 2.0
        if ok:
            cand.append((wp.road_id, wp.lane_id, wp.s, sp))
    cand.sort(key=lambda x: (x[0], x[1], x[2]))
    ego_bp = world.get_blueprint_library().filter(proto["ego_blueprint"])[0]
    ok_n = 0
    for road_id, lane_id, s_, sp in cand[:60]:
        ego = world.spawn_actor(ego_bp, sp); sem = fa._attach_semantic(world, carla, ego, proto); world.tick()
        while not sem.queue.empty():
            sem.queue.get_nowait()
        res = []
        wp0 = mp.get_waypoint(sp.location, project_to_road=True)
        for ahead in (0.0, 75.0, 150.0):
            wp, t = wp0, 0.0
            while t < ahead - 1e-6:
                nx = wp.next(2.0)
                if not nx:
                    break
                wp = nx[0]; t += 2.0
            tf = wp.transform; tf.location.z += 0.5; ego.set_transform(tf); fid = world.tick()
            img = sg.wait_for_frame(sem.queue, fid, timeout_s=10.0)
            res.append(sg.road_fraction(sg._semantic_tags(img)))
        ok_n += all(r >= 0.2 for r in res)
        sem.stop(); sem.destroy(); ego.destroy()
    out[m] = {"spawns": len(mp.get_spawn_points()), "chain_150m": len(cand), "probed": min(60, len(cand)), "probe_ok": ok_n}
    s.synchronous_mode = False; world.apply_settings(s)
    print(m, out[m], flush=True)
json.dump(out, open(r"E:\FA26AI71_Quan\artifacts\crash_eval_20261016\probe_urban_v1.json", "w"), indent=1)
