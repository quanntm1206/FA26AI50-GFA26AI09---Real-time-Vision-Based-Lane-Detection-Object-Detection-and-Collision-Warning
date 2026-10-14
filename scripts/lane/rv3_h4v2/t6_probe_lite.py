"""Lightweight Town06 mesh probe (async ticks, sensors destroyed per station). Research use."""
import json, queue, sys, numpy as np, carla
sys.path.insert(0, "E:/FA26AI71_Quan/lane_worktree/scripts/lane/rv3_h4v2")
import route_probe as rp
from h4v2_lib import ROAD_TAG, ROADLINE_TAG
out = sys.argv[1]; min_yaw = float(sys.argv[2]); cap = int(sys.argv[3])
c = carla.Client("127.0.0.1", 2000); c.set_timeout(120)
w = c.get_world()
s = w.get_settings()
if s.synchronous_mode:
    s.synchronous_mode = False; s.fixed_delta_seconds = None; w.apply_settings(s)
if not w.get_map().name.endswith("Town06"):
    w = c.load_world("Town06")
m = w.get_map()
cands = rp._enumerate_candidates(m, min_yaw_deg=min_yaw)
cands = sorted(cands, key=lambda x: -x["length_m"])[:cap]
bl = w.get_blueprint_library()
def cam(kind):
    b = bl.find(kind); b.set_attribute("image_size_x", "820"); b.set_attribute("image_size_y", "295"); b.set_attribute("fov", "90"); return b
res = []
for cd in cands:
    st = []
    for sm in (5.0, 25.0, 45.0):
        wp = m.get_waypoint_xodr(cd["road_id"], cd["lane_id"], sm)
        if wp is None:
            st.append({"s": sm, "error": "no waypoint"}); continue
        tf = rp._world_camera_transform(carla, wp)
        a = w.spawn_actor(cam("sensor.camera.semantic_segmentation"), tf); q = queue.Queue(); a.listen(q.put)
        for _ in range(8): w.wait_for_tick()
        try:
            img = q.get(timeout=20)
            t = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)[:, :, 2]
            h = t.shape[0]
            st.append({"s": sm, "road_frac_bottom_third": round(float((t[2 * h // 3:] == ROAD_TAG).mean()), 3),
                       "roadline_px_lower_half": int((t[h // 2:] == ROADLINE_TAG).sum())})
        finally:
            a.stop(); a.destroy()
    ok = all(x.get("road_frac_bottom_third", 0) >= 0.9 and x.get("roadline_px_lower_half", 0) >= 500 for x in st)
    res.append(dict(cd, stations=st, pass_mesh=ok)); print(cd["road_id"], cd["lane_id"], round(cd["yaw_change_45m_deg"], 1), ok, flush=True)
json.dump({"map": "Town06", "min_yaw_deg": min_yaw, "cap": cap, "candidates": res}, open(out, "w"), indent=1)
