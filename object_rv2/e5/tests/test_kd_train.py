"""CPU tests for kd_train.LDDetectionLoss / LDDetectionModel: a tiny yolo11n (nc 10), a synthetic batch, no dataset, no weight files.

  python -m pytest -q object_rv2/e5/tests/test_kd_train.py        (WSL venv with Ultralytics 8.4.171; skipped without Ultralytics)
"""
import copy
import pickle
import sys
from pathlib import Path

import pytest

pytest.importorskip("ultralytics")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch import nn  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402

import kd_train as K  # noqa: E402

NC = 10


def _batch() -> dict:
    g = torch.Generator().manual_seed(0)
    return {"img": torch.rand(2, 3, 64, 64, generator=g),
            "batch_idx": torch.tensor([0.0, 1.0]),
            "cls": torch.tensor([[1.0], [3.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.4, 0.6, 0.4, 0.4]])}   # normalized xywh, one box per image


def _student() -> K.LDDetectionModel:
    torch.manual_seed(0)
    m = K.LDDetectionModel("yolo11n.yaml", nc=NC, verbose=False)
    m.args = copy.copy(DEFAULT_CFG)
    return m


def _teacher_like(student: nn.Module) -> DetectionModel:
    t = DetectionModel("yolo11n.yaml", nc=NC, verbose=False)
    t.load_state_dict(student.state_dict())
    return t


def _ld(student: K.LDDetectionModel, teacher: DetectionModel) -> tuple[float, torch.Tensor, dict]:
    """Student and teacher in eval mode (same BatchNorm statistics), so only the weights can make them differ."""
    student.eval()
    crit = K.LDDetectionLoss(student, teacher, T=10.0, lam=0.25)
    batch = _batch()
    loss, items = crit(student(batch["img"]), batch)
    return crit.ld_last, loss, items


def test_identical_teacher_gives_zero_ld():
    s = _student()
    ld, _, _ = _ld(s, _teacher_like(s))
    assert abs(ld) < 1e-6


def test_perturbed_teacher_dfl_gives_positive_ld():
    s = _student()
    t = _teacher_like(s)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for seq in t.model[-1].cv2:                       # box (DFL) branch of every level
            seq[-1].bias.add_(3.0 * torch.randn(seq[-1].bias.shape, generator=g))
    ld, _, _ = _ld(s, t)
    assert ld > 0


def test_forward_backward_three_components():
    s = _student().train()
    t = _teacher_like(s)
    crit = K.LDDetectionLoss(s, t)
    batch = _batch()
    preds = s(batch["img"])
    assert crit.get_assigned_targets_and_loss(preds, batch)[0][0].any(), "no foreground anchor in the synthetic batch"
    loss, items = crit(preds, batch)
    assert loss.shape == (3,) and len(items) == 3 and list(items) == ["box_loss", "cls_loss", "dfl_loss"]
    assert torch.isfinite(loss).all() and crit.ld_last >= 0
    assert not any(p.requires_grad for p in t.parameters())
    loss.sum().backward()
    grads = [p.grad for p in s.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert all(p.grad is None for p in t.parameters())


def test_ld_is_added_to_the_box_component_only():
    s = _student()
    t = _teacher_like(s)
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for seq in t.model[-1].cv2:                       # a constant shift would not change a softmax: use noise
            seq[-1].bias.add_(3.0 * torch.randn(seq[-1].bias.shape, generator=g))
    s.eval()
    batch = _batch()
    preds = s(batch["img"])
    kd = K.LDDetectionLoss(s, t, lam=0.25)
    base = K.LDDetectionLoss(s, t, lam=0.0)
    (a, _), (b, _) = kd(preds, batch), base(preds, batch)
    assert kd.ld_last > 0
    assert torch.allclose(a[1:], b[1:])
    assert torch.allclose(a[0] - b[0], torch.tensor(0.25 * kd.ld_last * 2, dtype=a.dtype), rtol=1e-4, atol=1e-6)   # x batch size 2


def test_model_loss_builds_the_ld_criterion_lazily():
    s = _student().train()
    s.set_teacher(_teacher_like(s), 10.0, 0.25)
    assert s.criterion is None
    loss, items = s.loss(_batch())
    assert isinstance(s.criterion, K.LDDetectionLoss) and loss.shape == (3,) and len(items) == 3
    s.criterion = None
    s.loss(_batch())
    assert isinstance(s.criterion, K.LDDetectionLoss)


def test_teacher_stays_out_of_the_module_tree_and_the_serialized_model():
    s = _student().train()
    s.set_teacher(_teacher_like(s), 10.0, 0.25)
    s.loss(_batch())                                              # criterion (holds the teacher) now exists
    n = sum(p.numel() for p in s.parameters())
    assert not any("teacher" in k for k in s.state_dict()) and not any("teacher" in k for k, _ in s.named_modules())
    for clone in (copy.deepcopy(s), pickle.loads(pickle.dumps(s))):   # ModelEMA / torch.save paths
        assert type(clone) is DetectionModel
        assert sum(p.numel() for p in clone.parameters()) == n
        assert not any(hasattr(clone, a) for a in ("_teacher_ref", "criterion", "_ld_T", "_ld_lam"))
    blob = pickle.dumps(s)
    assert all(x not in blob for x in (b"LDDetection", b"_teacher_ref", b"kd_train"))


def test_anchor_count_mismatch_raises_value_error():
    class Fake(nn.Module):
        def forward(self, img):
            return {"boxes": torch.zeros(img.shape[0], 4 * 16, 1)}   # 1 anchor instead of 8x8 + 4x4 + 2x2

    s = _student().eval()
    crit = K.LDDetectionLoss(s, Fake())
    batch = _batch()
    with pytest.raises(ValueError, match="anchor counts differ"):
        crit(s(batch["img"]), batch)


def test_ld_term_is_zero_without_foreground_but_keeps_the_graph():
    s = torch.randn(2, 5, 4, 16, requires_grad=True)
    ld = K.LDDetectionLoss.ld_term(s, torch.randn(2, 5, 4, 16), torch.zeros(2, 5, dtype=torch.bool), 10.0)
    assert ld.item() == 0.0 and ld.requires_grad
