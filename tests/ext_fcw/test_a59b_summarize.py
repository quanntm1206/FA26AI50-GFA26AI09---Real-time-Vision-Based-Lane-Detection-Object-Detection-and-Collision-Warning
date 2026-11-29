import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ext_fcw import a59b_summarize as s  # noqa: E402

LAB = pd.DataFrame([
    {"onset_id": "A_1000", "segment": "A", "t_s": 1.0, "label": "invalid", "threat_developed": "n"},
    {"onset_id": "A_5000", "segment": "A", "t_s": 5.0, "label": "valid", "threat_developed": "y"},
    {"onset_id": "A_9000", "segment": "A", "t_s": 9.0, "label": "valid", "threat_developed": "n"},
    {"onset_id": "B_2000", "segment": "B", "t_s": 2.0, "label": "unsure", "threat_developed": "n"},
])


def test_match_window_is_inclusive_and_same_segment():
    on = pd.DataFrame([{"segment": "A", "t_s": 1.9}, {"segment": "A", "t_s": 5.0}, {"segment": "A", "t_s": 7.0}, {"segment": "B", "t_s": 1.0},
                       {"segment": "A", "t_s": 9.0}, {"segment": "C", "t_s": 1.0}])
    m = s.match(on, LAB)
    assert list(m.label_onset_id.fillna("-")) == ["A_1000", "A_5000", "-", "B_2000", "A_9000", "-"]       # 0.9 s matches, 2 s from 5.0 does not, B 1.0 s
    c = s.counts(m)
    assert c == {"onsets": 6, "matched": 4, "matched_invalid": 1, "matched_valid": 2, "matched_valid_threat": 1,
                 "matched_valid_no_threat": 1, "matched_unsure": 1, "unlabelled": 2}


def test_nearest_label_wins():
    lab = pd.DataFrame([{"onset_id": "x1", "segment": "A", "t_s": 1.0, "label": "invalid", "threat_developed": "n"},
                        {"onset_id": "x2", "segment": "A", "t_s": 1.8, "label": "valid", "threat_developed": "y"}])
    m = s.match(pd.DataFrame([{"segment": "A", "t_s": 1.6}]), lab)
    assert m.label_onset_id[0] == "x2"


def test_unlabelled_clusters_merge_systems_within_1s():
    cl = s.merge_unlabelled([("flowpilot", "A", 10.0), ("open_adas", "A", 10.8), ("flowpilot", "A", 12.0), ("flowpilot", "B", 10.5)])
    assert [(c["segment"], c["t_s"], sorted(c["systems"])) for c in cl] == [("A", 10.0, ["flowpilot", "open_adas"]), ("A", 12.0, ["flowpilot"]), ("B", 10.5, ["flowpilot"])]


def test_empty_onsets_give_zero_counts():
    m = s.match(pd.DataFrame(columns=["segment", "t_s"]), LAB)
    assert s.counts(m)["onsets"] == 0 and s.counts(m)["unlabelled"] == 0
