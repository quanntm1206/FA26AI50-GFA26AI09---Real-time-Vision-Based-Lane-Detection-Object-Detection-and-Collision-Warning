"""Class/instance statistics of the BDD100K det pack v2 (train/val) and the RFS train list (before vs after)."""
import json, os, collections, sys
D = os.path.expanduser("~/adas_object_work/datasets/bdd100k_det_yolo")
names = ["pedestrian","rider","car","truck","bus","train","motorcycle","bicycle","traffic light","traffic sign"]
def count(label_dir):
    inst = collections.Counter(); img = collections.Counter(); n = empty = 0; per = {}
    for f in os.listdir(label_dir):
        n += 1; cs = collections.Counter()
        with open(os.path.join(label_dir, f)) as fh:
            for line in fh:
                if line.strip(): cs[int(line.split()[0])] += 1
        if not cs: empty += 1
        inst.update(cs); img.update(set(cs)); per[f[:-4]] = cs
    return n, empty, inst, img, per
out = {"classes": names}
per_train = None
for split in ("train", "val"):
    n, empty, inst, img, per = count(os.path.join(D, "labels", split))
    out[split] = {"images": n, "empty_images": empty, "instances": [inst[i] for i in range(10)], "images_with_class": [img[i] for i in range(10)]}
    if split == "train": per_train = per
rfs = os.path.expanduser("~/adas_object_work/datasets/bdd100k_det_rfs/train_rfs.txt")
inst = collections.Counter(); img = collections.Counter(); n = 0
for line in open(rfs):
    stem = os.path.splitext(os.path.basename(line.strip()))[0]
    if not stem: continue
    n += 1; cs = per_train.get(stem, collections.Counter()); inst.update(cs); img.update(set(cs))
out["train_rfs"] = {"images": n, "instances": [inst[i] for i in range(10)], "images_with_class": [img[i] for i in range(10)]}
out["rfs_info"] = json.load(open(os.path.expanduser("~/adas_object_work/datasets/bdd100k_det_rfs/rfs_info.json")))
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: out[k] for k in ("train", "val", "train_rfs")})[:1500])
