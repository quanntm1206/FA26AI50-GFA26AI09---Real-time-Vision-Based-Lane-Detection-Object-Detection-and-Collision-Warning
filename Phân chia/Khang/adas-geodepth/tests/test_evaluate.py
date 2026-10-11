import numpy as np

from geodepth.depth.base import register
from geodepth.eval.runner import evaluate


@register("const_test")
class _Const:
    def __init__(self, value: float = 10.0):
        self.value = value

    def fit(self, rows):
        pass

    def predict(self, rows):
        z = np.array([np.nan if r.get("skip") else self.value for r in rows])
        return z, np.ones(len(rows))

    def state(self):
        return {}


def _rows():
    return [{"object_id": str(i), "gt_nearest_m": 10.0, "split_day": "val", "broad_class": "car",
             "kitti_class": "Car" if i % 2 else "Van", "eval_vehicle": True, "skip": i == 0} for i in range(20)]


def test_common_set_and_paired():
    res = evaluate(_rows(), [{"method": "const_test", "value": 10.0, "label": "good"},
                             {"method": "const_test", "value": 12.0, "label": "bad"}],
                   split_field="split_day", fit_splits=("train",), eval_split="val",
                   bins=[0, 10, 20, float("inf")], baseline="bad")
    assert res["common_n"] == 19
    assert res["methods"]["good"]["overall"]["abs_rel"] == 0.0
    assert res["paired_vs_baseline"]["good"]["better"] is True


def test_class_filter():
    res = evaluate(_rows(), [{"method": "const_test", "label": "a"}], split_field="split_day", fit_splits=("train",),
                   eval_split="val", bins=[0, float("inf")], baseline="a", class_filter=["Car"])
    assert res["n_eval_rows"] == 10 and set(res["methods"]["a"]["by_class"]) == {"Car"}
