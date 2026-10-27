"""D4-7c jobs (pre-registered 2026-10-27): exactly the D4 mask-on recipe + the 7 collision classes, 2 folds x 3 seeds."""
import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
D4 = PKG / "docker" / "d4-train"
SEVEN = [0, 1, 2, 3, 4, 6, 7]   # pedestrian rider car truck bus motorcycle bicycle (no train / traffic light / sign)


def _load(name):
    return json.loads((D4 / name).read_text(encoding="utf-8"))


def test_d4_7c_jobs_match_d4_maskon_plus_classes():
    old = {j["id"]: j for j in _load("jobs.json")["jobs"]}
    doc = _load("jobs_7c.json")
    jobs = doc["jobs"]
    assert sorted(j["id"] for j in jobs) == sorted(
        f"d4_7c_fold{f}_s{s}_maskon" for f in "AB" for s in (17, 29, 43))
    for job in jobs:
        src = old[job["compare_to"]]
        assert job["compare_to"] == job["id"].replace("d4_7c_", "d4_")
        assert job["fold"] == src["fold"] and job["parent"] == src["parent"] == "d1_rfs"
        assert job["recipe"] == dict(src["recipe"], classes=SEVEN)
        assert job["status"] == "ready"
        assert job["machine"] in doc["machines"]


def test_d4_7c_machine_assignment_and_packs():
    doc = _load("jobs_7c.json")
    where = {j["id"]: j["machine"] for j in doc["jobs"]}
    assert where["d4_7c_foldA_s17_maskon"] == where["d4_7c_foldA_s29_maskon"] == "m1_quan"
    assert where["d4_7c_foldB_s17_maskon"] == where["d4_7c_foldB_s29_maskon"] == "m2_friend"
    assert where["d4_7c_foldA_s43_maskon"] == where["d4_7c_foldB_s43_maskon"] == "m3_laptop"
    packs = {m: v["pack"]["name"] for m, v in doc["machines"].items()}
    assert packs == {"m1_quan": "d4_pack_v1.zip", "m2_friend": "d4_pack_foldB.zip", "m3_laptop": "d4_pack_v1.zip"}
    assert all(len(v["pack"]["sha256"]) == 64 for v in doc["machines"].values())
