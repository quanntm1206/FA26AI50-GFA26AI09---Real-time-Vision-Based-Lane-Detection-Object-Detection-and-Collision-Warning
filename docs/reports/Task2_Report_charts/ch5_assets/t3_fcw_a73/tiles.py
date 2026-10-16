"""Labelling tiles for onsets_fcwa73v2.json: per onset [frame -1 s | onset frame] with the lead box drawn; 4 onsets per tile."""
import glob, json, os
from PIL import Image, ImageDraw
TAG = "fcwa73v2"; FR = "/mnt/e/FA26AI71_Quan/a73_10hz"; A = "/mnt/e/FA26AI71_Quan/artifacts/fcw_a73_fa_20261016"
OUT = f"{A}/tiles_{TAG}"; os.makedirs(OUT, exist_ok=True)
ons = json.load(open(f"{A}/onsets_{TAG}.json"))
runs = {os.path.basename(d).split("_par_")[1].rsplit("_", 1)[0]: d for d in glob.glob(os.path.expanduser(f"~/{TAG}_outputs/*_par_*_{TAG}"))}
items = []
for c in ons["clips"]:
    tf = {}
    for l in open(runs[c["clip"]] + "/runtime/parallel/track_frames.jsonl"):
        r = json.loads(l); tf[r["frame_id"]] = {str(d.get("track_id")): d["bbox_xyxy_px"] for d in r.get("detections", []) if d.get("track_id") is not None}
    for o in c["onsets"]:
        items.append((c["clip"], o, tf))
W, H = 640, 360
def panel(clip, n, tid, tf):
    fid = f"{clip}_{n:06d}"; im = Image.open(f"{FR}/{clip}/{fid}.jpg").convert("RGB")
    sx, sy = W / im.width, H / im.height; im = im.resize((W, H)); dr = ImageDraw.Draw(im)
    b = tf.get(fid, {}).get(tid)
    if b:
        dr.rectangle([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], outline=(255, 0, 0), width=3)
    return im
for t in range(0, len(items), 4):
    tile = Image.new("RGB", (2 * W, 4 * (H + 24)), (255, 255, 255)); dr = ImageDraw.Draw(tile)
    for k, (clip, o, tf) in enumerate(items[t:t + 4]):
        n = int(o["frame_id"].rsplit("_", 1)[1]); y = k * (H + 24)
        dr.text((4, y + 4), f"#{t + k} {o['frame_id']} lead {o['lead_track_id']} ttc {o['ttc_scale_s']:.2f}s dur {o['duration_frames']}  [left: -1 s | right: onset]", fill=(0, 0, 0))
        tile.paste(panel(clip, max(1, n - 10), o["lead_track_id"], tf), (0, y + 24)); tile.paste(panel(clip, n, o["lead_track_id"], tf), (W, y + 24))
    tile.save(f"{OUT}/tile_{t // 4:02d}.jpg", quality=80)
print(len(items), "onsets ->", (len(items) + 3) // 4, "tiles")
