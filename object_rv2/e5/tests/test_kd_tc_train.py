"""CPU tests for kd_tc_train: pure helpers, TC term and the serialization of TCDetectionModel. No GPU, no real weights, no real frames.

  python -m pytest -q object_rv2/e5/tests/test_kd_tc_train.py        (WSL venv with Ultralytics 8.4.171; skipped without Ultralytics)
"""
import copy
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ultralytics")
cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402

import kd_tc_train as C  # noqa: E402

NC = 10


# ---------------------------------------------------------------- letterbox / sampler
def test_letterbox_shape_padding_range_and_channel_order():
    img = np.zeros((540, 960, 3), np.uint8)
    img[..., 0] = 255                                  # pure blue in BGR
    out = C.letterbox_544(img)
    assert out.shape == (3, 544, 960) and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.allclose(out[:, :2], 114 / 255) and np.allclose(out[:, -2:], 114 / 255)
    assert np.allclose(out[2, 2:-2], 1.0) and np.allclose(out[0, 2:-2], 0.0)       # RGB: blue is channel 2


@pytest.mark.parametrize("shape", [(540, 959, 3), (544, 960, 3), (540, 960), (960, 540, 3)])
def test_letterbox_rejects_wrong_size(shape):
    with pytest.raises(ValueError):
        C.letterbox_544(np.zeros(shape, np.uint8))


def _frames(tmp_path: Path, n: int) -> Path:
    for i in range(1, n + 1):
        cv2.imwrite(str(tmp_path / f"f_{i:05d}.jpg"), np.full((540, 960, 3), i * 40, np.uint8))
    return tmp_path


def test_triplet_sampler_shape_consecutive_and_deterministic(tmp_path):
    d = _frames(tmp_path, 5)
    a = C.TripletSampler(d, 2, seed=3).sample()
    b = C.TripletSampler(d, 2, seed=3).sample()
    assert a.shape == (6, 3, 544, 960) and a.dtype == torch.float32
    assert torch.equal(a, b)
    level = a[:, :, 100, 100].mean(-1) * 255 / 40          # frame number of every image (flat colour, jpeg tolerance)
    for j in range(2):
        p, m, n = (level[3 * j + i].item() for i in range(3))
        assert round(m) - round(p) == 1 and round(n) - round(m) == 1
        assert 2 <= round(m) <= 4                          # centre in [1, n-2] -> frame 2..4


def test_triplet_sampler_needs_three_frames(tmp_path):
    with pytest.raises(ValueError):
        C.TripletSampler(_frames(tmp_path, 2), 1, seed=0)


# ---------------------------------------------------------------- tc_term
def test_tc_term_zero_for_linear_motion():
    x = torch.tensor([[10.0, 20.0, 50.0, 80.0], [0.0, 5.0, 9.0, 30.0]])
    d = torch.tensor([[3.0, -2.0, 4.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    assert C.tc_term(x, x + d, x + 2 * d).item() == 0.0


def test_tc_term_known_value_for_a_bump():
    z = torch.zeros(1, 4)
    bump = torch.tensor([[2.0, 0.0, 0.0, 0.0]])
    # smooth_l1(2, beta 1) = 1.5 on one of the 4 sides -> mean 1.5 / 4
    assert C.tc_term(z, bump, z).item() == pytest.approx(1.5 / 4)
    assert C.tc_term(z, torch.full((1, 4), 2.0), z).item() == pytest.approx(1.5)


def test_tc_term_zero_keeps_the_graph_for_no_chain():
    mid = torch.zeros(0, 4, requires_grad=True)
    out = C.tc_term(torch.zeros(0, 4), mid, torch.zeros(0, 4))
    assert out.item() == 0.0 and out.grad_fn is not None
    out.backward()


# ---------------------------------------------------------------- teacher_dets / chain_triplet
def _dets(boxes, scores, idx):
    return torch.tensor(boxes, dtype=torch.float32).view(-1, 4), torch.tensor(scores), torch.tensor(idx, dtype=torch.long)


def _box(x, y=0.0, w=100.0, h=100.0):
    return [x, y, x + w, y + h]


def test_chain_moving_object_gives_one_chain_with_anchor_indices():
    ch = C.chain_triplet(_dets([_box(0)], [0.9], [11]), _dets([_box(5)], [0.9], [22]), _dets([_box(10)], [0.9], [33]), 0.5, 32)
    assert ch.dtype == torch.long and ch.tolist() == [[11, 22, 33]]


def test_chain_object_missing_in_next_gives_no_chain():
    ch = C.chain_triplet(_dets([_box(0)], [0.9], [1]), _dets([_box(5)], [0.9], [2]), _dets([_box(500)], [0.9], [3]), 0.5, 32)
    assert ch.shape == (0, 3)
    empty = _dets([], [], [])
    assert C.chain_triplet(empty, empty, empty, 0.5, 32).shape == (0, 3)


def test_chain_is_one_to_one():
    prev = _dets([_box(0)], [0.9], [1])                                   # a single prev box, two mids overlap it
    mid = _dets([_box(2), _box(10)], [0.8, 0.9], [20, 21])
    nxt = _dets([_box(0), _box(12)], [0.9, 0.9], [31, 32])
    ch = C.chain_triplet(prev, mid, nxt, 0.5, 32)
    assert ch.shape == (1, 3) and ch[0, 0].item() == 1 and ch[0, 1].item() == 20       # mid 20 has the higher IoU with prev


def test_chain_sorted_by_mid_score_and_capped():
    boxes = [_box(0, 300 * i) for i in range(3)]
    prev, nxt = _dets(boxes, [0.6, 0.6, 0.6], [1, 2, 3]), _dets(boxes, [0.6, 0.6, 0.6], [7, 8, 9])
    mid = _dets(boxes, [0.6, 0.9, 0.7], [4, 5, 6])
    assert C.chain_triplet(prev, mid, nxt, 0.5, 32)[:, 1].tolist() == [5, 6, 4]
    assert C.chain_triplet(prev, mid, nxt, 0.5, 2)[:, 1].tolist() == [5, 6]


def test_teacher_dets_conf_class_subset_nms_and_anchor_indices():
    boxes = torch.tensor([[_box(0), _box(2), _box(300), _box(600), _box(900)]], dtype=torch.float32)       # (1, 5, 4)
    p = torch.full((1, 5, 3), 0.01)
    p[0, 0, 0], p[0, 1, 0] = 0.90, 0.80               # overlapping, same class: NMS keeps anchor 0
    p[0, 2, 1] = 0.70                                 # class 1
    p[0, 3, 2] = 0.95                                 # class 2: outside the subset
    p[0, 4, 0] = 0.30                                 # below conf
    logits = torch.logit(p)
    (b, s, idx), = C.teacher_dets(boxes, logits, [0, 1], conf=0.5, iou=0.5)
    assert idx.tolist() == [0, 2] and torch.allclose(s, torch.tensor([0.9, 0.7]), atol=1e-5)
    assert torch.equal(b, boxes[0, [0, 2]])
    (_, _, idx_all), = C.teacher_dets(boxes, logits, [0, 1, 2], conf=0.5, iou=0.5)
    assert sorted(idx_all.tolist()) == [0, 2, 3]
    (_, _, idx_none), = C.teacher_dets(boxes, logits, [0, 1], conf=0.99, iou=0.5)
    assert idx_none.numel() == 0


# ---------------------------------------------------------------- model
class _Sampler:
    """Stands in for TripletSampler: random 64x64 images, 2 triplets."""

    def __init__(self):
        self.g = torch.Generator().manual_seed(5)

    def sample(self):
        return torch.rand(6, 3, 64, 64, generator=self.g)


def _batch() -> dict:
    g = torch.Generator().manual_seed(0)
    return {"img": torch.rand(2, 3, 64, 64, generator=g), "batch_idx": torch.tensor([0.0, 1.0]), "cls": torch.tensor([[1.0], [3.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.4, 0.6, 0.4, 0.4]])}


def _model() -> C.TCDetectionModel:
    torch.manual_seed(0)
    m = C.TCDetectionModel("yolo11n.yaml", nc=NC, verbose=False)
    m.args = copy.copy(DEFAULT_CFG)
    teacher = DetectionModel("yolo11n.yaml", nc=NC, verbose=False)
    teacher.load_state_dict(m.state_dict())
    m.set_teacher(teacher, 10.0, 0.25)
    m.set_tc(_Sampler(), 1.0)
    return m


def test_loss_adds_tc_to_the_box_component_and_keeps_batchnorm_stats(monkeypatch):
    monkeypatch.setattr(C, "TC_CONF", 0.0)
    monkeypatch.setattr(C, "TC_CHAIN_IOU", 0.0)
    m = _model().train()
    m.criterion = m.init_criterion()
    m.criterion.tc_classes = list(range(NC))
    bn = next(x for x in m.modules() if isinstance(x, torch.nn.BatchNorm2d))
    before = bn.running_mean.clone()
    m.criterion.tc_loss(m)                                                # TC forward alone must not touch the statistics
    assert torch.equal(bn.running_mean, before) and bn.training           # stats frozen, flag restored
    total, items = m.loss(_batch())
    assert total.shape == (3,) and len(items) == 3 and torch.isfinite(total).all()
    assert m.criterion.chains_last > 0 and m.criterion.tc_last > 0
    total.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_tc_grad_reaches_the_student_and_not_the_teacher(monkeypatch):
    monkeypatch.setattr(C, "TC_CONF", 0.0)
    monkeypatch.setattr(C, "TC_CHAIN_IOU", 0.0)
    m = _model().train()
    crit = m.init_criterion()
    crit.tc_classes = list(range(NC))
    tc = crit.tc_loss(m)
    tc.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    assert all(p.grad is None for p in crit.teacher.parameters())


def test_reduce_gives_a_plain_detection_model():
    m = _model().train()
    m.loss(_batch())
    n = sum(p.numel() for p in m.parameters())
    for clone in (copy.deepcopy(m), pickle.loads(pickle.dumps(m))):
        assert type(clone) is DetectionModel
        assert sum(p.numel() for p in clone.parameters()) == n
        assert not any(hasattr(clone, a) for a in ("_tc_sampler", "_tc_lam", "_teacher_ref", "criterion", "_ld_T", "_ld_lam"))
    blob = pickle.dumps(m)
    assert all(x not in blob for x in (b"TCDetection", b"LDDetection", b"_tc_sampler", b"_teacher_ref", b"kd_tc_train", b"kd_train"))
