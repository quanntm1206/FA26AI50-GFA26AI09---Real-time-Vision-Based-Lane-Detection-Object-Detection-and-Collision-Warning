"""AC RGB-only model and visible-support decoder smoke tests."""

import numpy as np
import torch

from scripts.quan_ac_instance_model import SmallUNetSide
from scripts.score_quan_ac_validation import _row_trace


def test_model_has_three_logits_at_native_training_size():
    model = SmallUNetSide().eval()
    with torch.no_grad():
        logits = model(torch.zeros((1, 3, 288, 800)))
    assert logits.shape == (1, 3, 288, 800)


def test_row_trace_abstains_without_visible_support():
    assert _row_trace(np.zeros((288, 800), dtype=np.float32), 0.5) is None


def test_row_trace_keeps_original_image_coordinates():
    probability = np.zeros((288, 800), dtype=np.float32)
    probability[150:170, 300:304] = 1
    candidate = _row_trace(probability, 0.5)
    assert candidate is not None
    assert candidate["visible_support_rows"] >= 8
    assert all(0 <= x < 1640 and 0 <= y < 590
               for x, y in candidate["pixel_points"])
