from pathlib import Path
import sys

import numpy as np
import pytest

from scripts.run_ufldv2_predictions import (
    decode_ufldv2_prediction,
    install_ufldv2_common_compatibility,
    model_spec,
    normalize_checkpoint_state,
)


def _empty_prediction(*, lanes: int = 4, rows: int = 3, cols: int = 4) -> dict[str, np.ndarray]:
    return {
        "loc_row": np.zeros((5, rows, lanes), dtype=np.float32),
        "loc_col": np.zeros((6, cols, lanes), dtype=np.float32),
        "exist_row": np.zeros((2, rows, lanes), dtype=np.float32),
        "exist_col": np.zeros((2, cols, lanes), dtype=np.float32),
    }


def test_public_ufldv2_specs_are_explicit() -> None:
    assert model_spec("ufldv2-r34-culane")["config"] == "configs/culane_res34.py"
    assert model_spec("ufldv2-r34-curvelanes")["dataset"] == "CurveLanes"
    with pytest.raises(ValueError, match="unsupported model"):
        model_spec("ufldv2-unknown")


def test_decode_culane_uses_row_and_column_lane_heads() -> None:
    pred = _empty_prediction()
    pred["exist_row"][1, :, 1] = 10
    pred["loc_row"][2, :, 1] = 10
    pred["exist_col"][1, :, 0] = 10
    pred["loc_col"][3, :, 0] = 10

    lanes = decode_ufldv2_prediction(
        pred,
        row_anchor=np.array([0.5, 0.75, 1.0]),
        col_anchor=np.array([0.0, 0.33, 0.66, 1.0]),
        width=1000,
        height=500,
        dataset="CULane",
    )

    assert len(lanes) == 2
    assert {lane["source_head"] for lane in lanes} == {"row", "col"}
    assert all(len(lane["points_px"]) >= 3 for lane in lanes)
    assert all(0 <= x < 1000 and 0 <= y < 500 for lane in lanes for x, y in lane["points_px"])


def test_decode_curvelanes_merges_row_and_column_points_by_lane_index() -> None:
    pred = _empty_prediction(lanes=2)
    pred["exist_row"][1, :, 0] = 10
    pred["loc_row"][2, :, 0] = 10
    pred["exist_col"][1, :, 0] = 10
    pred["loc_col"][3, :, 0] = 10

    lanes = decode_ufldv2_prediction(
        pred,
        row_anchor=np.array([0.5, 0.75, 1.0]),
        col_anchor=np.array([0.0, 0.33, 0.66, 1.0]),
        width=1000,
        height=500,
        dataset="CurveLanes",
    )

    assert len(lanes) == 1
    assert lanes[0]["source_head"] == "row+col"
    assert lanes[0]["lane_index"] == 0


def test_checkpoint_state_strips_module_prefix() -> None:
    state = normalize_checkpoint_state({"model": {"module.layer": 1, "plain": 2}})

    assert state == {"layer": 1, "plain": 2}
    with pytest.raises(ValueError, match="model state"):
        normalize_checkpoint_state({"unexpected": {}})


def test_ufldv2_compatibility_avoids_optional_dali_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "utils.common", raising=False)

    install_ufldv2_common_compatibility()

    assert callable(sys.modules["utils.common"].initialize_weights)
