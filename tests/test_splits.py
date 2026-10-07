from geodepth.data.splits import day_split, paper_split, paper_split_with_holdout


def _rows():
    rows = []
    for i in range(100):
        rows.append({"sample_id": f"{i:06d}", "calib_key": "721.5377 a", "fx": 721.5377})
    for i in range(100, 130):
        rows.append({"sample_id": f"{i:06d}", "calib_key": "707.0493 b", "fx": 707.0493})
    for i in range(130, 140):
        rows.append({"sample_id": f"{i:06d}", "calib_key": "718.3351 c", "fx": 718.3351})
    return rows


def test_day_split_groups_by_calib_and_is_deterministic():
    a = day_split(_rows(), seed=17, holdout_fraction=0.1)
    b = day_split(_rows(), seed=17, holdout_fraction=0.1)
    assert a == b
    splits = [v[0] for v in a.values()]
    assert splits.count("holdout") == 10 and splits.count("train") == 90
    assert splits.count("val") == 30 and splits.count("test") == 10
    assert a["000120"][1] == "g1_fx707.05"


def test_day_split_no_calib_shared_across_splits():
    rows = _rows()
    sp = day_split(rows)
    by_key = {}
    for r in rows:
        s = sp[r["sample_id"]][0]
        s = "train" if s in ("train", "holdout") else s
        by_key.setdefault(r["calib_key"], set()).add(s)
    assert all(len(v) == 1 for v in by_key.values())


def test_paper_split_unused_and_disjoint():
    m = paper_split({"000001", "000002"}, {"000003"})
    assert m["000001"] == "train" and m["000003"] == "val" and m.get("000009", "unused") == "unused"


def test_paper_split_rejects_overlap():
    import pytest
    with pytest.raises(ValueError):
        paper_split({"000001"}, {"000001"})


def test_paper_holdout_taken_from_train_only():
    train = {f"{i:06d}" for i in range(100)}
    m = paper_split_with_holdout(train, {"000500"}, seed=17, holdout_fraction=0.1)
    assert sum(v == "holdout" for v in m.values()) == 10 and m["000500"] == "val"
