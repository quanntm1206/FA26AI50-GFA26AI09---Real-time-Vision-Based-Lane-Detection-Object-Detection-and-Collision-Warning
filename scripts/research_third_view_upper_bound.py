"""Exploratory CARLA oracle-label upper bound for temporary third-view calibration.

This does NOT use human/visual third-view labels. It asks whether even perfect
CARLA labels could fit a frozen in-car ONNX feature model on the same routes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def vector(row: dict) -> list[float]:
    values = [1.0 if row["side"] == "left" else -1.0]
    for slot in ("0", "1", "2", "3"):
        point = row["slots"][slot]
        values.extend([float(point["x_norm"]) if point else np.nan,
                       float(point["y_px"]) / 590.0 if point else np.nan,
                       float(point["visible_rows"]) / 18.0 if point else np.nan,
                       0.0 if point else 1.0])
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.features.read_text(encoding="utf-8").splitlines()]
    selected = {row["sample_id"] for row in json.loads(args.selected.read_text(encoding="utf-8"))["rows"]
                if row["seed"] == 201}
    evaluation = [row for row in rows if row["seed"] == 211 and row["gt_m"] is not None]
    results = {}
    for name, training in (
        ("sparse_24", [row for row in rows if row["sample_id"] in selected and row["gt_m"] is not None]),
        ("full_oracle_seed201", [row for row in rows if row["seed"] == 201 and row["gt_m"] is not None]),
    ):
        x_train = np.array([vector(row) for row in training])
        y_train = np.array([row["gt_m"] >= 0.05 for row in training], dtype=int)
        x_eval = np.array([vector(row) for row in evaluation])
        y_eval = np.array([row["gt_m"] >= 0.05 for row in evaluation], dtype=int)
        model = make_pipeline(SimpleImputer(strategy="constant", fill_value=0.5),
                              StandardScaler(),
                              LogisticRegression(C=1.0, class_weight="balanced", random_state=17,
                                                 max_iter=1000))
        model.fit(x_train, y_train)
        has_lane = np.array([any(row["slots"][slot] for slot in ("0", "1", "2", "3"))
                             for row in evaluation])
        pred = (model.predict_proba(x_eval)[:, 1] >= 0.5) & has_lane
        tp = int(np.sum(pred & (y_eval == 1)))
        fp = int(np.sum(pred & (y_eval == 0)))
        fn = int(np.sum(~pred & (y_eval == 1)))
        p, r, f1, _ = precision_recall_fscore_support(y_eval, pred.astype(int), average="binary",
                                                       zero_division=0)
        results[name] = {"training_count": len(training), "positive_training": int(y_train.sum()),
                         "evaluation_count": len(evaluation), "positive_evaluation": int(y_eval.sum()),
                         "any_lane_coverage": float(has_lane.mean()), "tp": tp, "fp": fp, "fn": fn,
                         "precision": float(p), "recall": float(r), "f1": float(f1),
                         "feature_source": "frozen onboard UFLD-R18 ONNX slots only",
                         "label_source": "CARLA geometry oracle, NOT third-view human labels"}
        stay_indices = [i for i, row in enumerate(evaluation) if row["maneuver"] == "stay"]
        results[name]["stay_false_positives"] = int(pred[stay_indices].sum())
        results[name]["stay_frames"] = len(stay_indices)
        strata = {}
        for scenario in ("straight", "curve", "slope"):
            for side in ("left", "right"):
                idx = [i for i, row in enumerate(evaluation)
                       if row["scenario"] == scenario and row["side"] == side]
                yt = y_eval[idx]
                yp = pred[idx].astype(int)
                _, _, sf1, _ = precision_recall_fscore_support(
                    yt, yp, average="binary", zero_division=0)
                strata[f"{scenario}_{side}"] = {"samples": len(idx), "positive": int(yt.sum()),
                                                 "f1": float(sf1), "coverage_any_lane": float(has_lane[idx].mean())}
        results[name]["by_scenario_side"] = strata
    report = {"schema": "carla-third-view-oracle-upper-bound-v1", "status": "exploratory_posthoc",
              "claim_scope": "same scripted routes, seed split only; optimistic; no release claim",
              "features_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
              "selected_sha256": hashlib.sha256(args.selected.read_bytes()).hexdigest(),
              "model": "SimpleImputer + StandardScaler + LogisticRegression(C=1,class_weight=balanced), threshold=0.5",
              "results": results}
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
