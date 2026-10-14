import carla, queue, sys, numpy as np
c = carla.Client("127.0.0.1", 2000); c.set_timeout(120)
w = c.get_world()
if not w.get_map().name.endswith("Town06"): w = c.load_world("Town06")
m = w.get_map()
out = sys.argv[1]
for road, lane, s in ((64, -4, 25.0), (10, -4, 25.0)):
    wp = m.get_waypoint_xodr(road, lane, s)
    tf = wp.transform
    loc = tf.transform(carla.Location(x=1.5, z=1.6))
    rot = carla.Rotation(pitch=tf.rotation.pitch - 5, yaw=tf.rotation.yaw)
    bp = w.get_blueprint_library().find("sensor.camera.rgb"); bp.set_attribute("image_size_x", "1280"); bp.set_attribute("image_size_y", "720")
    sb = w.get_blueprint_library().find("sensor.camera.semantic_segmentation"); sb.set_attribute("image_size_x", "1280"); sb.set_attribute("image_size_y", "720")
    q, qs = queue.Queue(), queue.Queue()
    cam = w.spawn_actor(bp, carla.Transform(loc, rot)); sem = w.spawn_actor(sb, carla.Transform(loc, rot))
    cam.listen(q.put); sem.listen(qs.put)
    for _ in range(30): w.wait_for_tick()
    img = q.get(timeout=30); si = qs.get(timeout=30)
    img.save_to_disk(f"{out}/t6_r{road}_l{lane}_rgb.png")
    a = np.frombuffer(si.raw_data, dtype=np.uint8).reshape(720, 1280, 4)[:, :, 2]
    vals, cnt = np.unique(a[480:], return_counts=True)
    print(road, lane, "bottom-third tag histogram:", dict(zip(vals.tolist(), (cnt / cnt.sum()).round(3).tolist())))
    cam.destroy(); sem.destroy()
