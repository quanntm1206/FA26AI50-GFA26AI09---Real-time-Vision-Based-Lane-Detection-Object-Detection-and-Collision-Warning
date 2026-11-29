"""Distillation phase 2 (amendment 32c): LD fine-tune of the phase-1 student plus a temporal-consistency (TC) term on unlabeled frames.

The start point is the phase-1 student (D-d_kd best.pt). The loss is the phase-1 loss (v8 loss + Localization Distillation from the frozen
D1 teacher, `kd_train.LDDetectionLoss`) plus TC on K_TRIPLETS triplets of consecutive unlabeled frames (TC_FRAMES, 10 Hz) per training step:

    loss_box += LAM_T * TC
    TC = mean over chains and the 4 xyxy sides of SmoothL1(beta=1.0)( b_t - (b_{t-1} + b_{t+1}) / 2 , 0 )

b_* are the STUDENT's decoded boxes (xyxy, pixels of the 544x960 input) at fixed anchor indices. A chain is one object seen by the teacher
(score >= TC_CONF, NMS TC_NMS_IOU) in 3 consecutive frames and matched one-to-one by IoU >= TC_CHAIN_IOU. The anchor index of the teacher
detection is used in the student, so the term smooths the student's own prediction at the place where the teacher sees the object.
During the TC forward every BatchNorm of the student is in eval mode (running statistics are not updated by unlabeled frames).

  python kd_tc_train.py smoke|train|val        (WSL venv /home/admin_mugen/adas_exp/.venv, Ultralytics 8.4.171)

Ultralytics 8.4.171 API used (site-packages/ultralytics): nn/tasks.py BaseModel.loss (l.420: builds `self.criterion` lazily, returns
`self.criterion(preds, batch)`), utils/loss.py v8DetectionLoss.parse_output (l.478), bbox_decode (l.403, input (b, anchors, 4 * reg_max)),
utils/tal.py make_anchors (l.428, returns anchor points in grid units and the stride tensor (N, 1)).
Checkpoints stay a plain `DetectionModel`: `TCDetectionModel.__reduce_ex__` drops the LD and TC attributes (see kd_train).
"""
from __future__ import annotations

import copyreg
import gc
import json
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402  (same folder; import-safe, no side effects)
import kd_train  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
from torchvision.ops import batched_nms, box_iou  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils import LOGGER, RANK  # noqa: E402
from ultralytics.utils.tal import make_anchors  # noqa: E402
from ultralytics.utils.torch_utils import unwrap_model  # noqa: E402

TEACHER = kd_train.TEACHER
T, LAM = kd_train.T, kd_train.LAM            # 10.0, 0.25
LAM_T = 1.0
K_TRIPLETS = 2                                # triplets per training step
TC_CONF = 0.5
TC_NMS_IOU = 0.5
TC_CHAIN_IOU = 0.5
TC_MAX_CHAINS = 32                            # per triplet, highest teacher score first
TC_FRAMES = "/mnt/e/week_runs/tc_094055"      # f_00001.jpg ... f_01600.jpg, 960x540, 10 Hz
TC_HW = (544, 960)
EPOCHS = 10
STUDENT_PARAMS = kd_train.STUDENT_PARAMS
OUT = Path("/mnt/e/week_runs/D-d_kdtc")
_TRAIN_ONLY_TC = kd_train._TRAIN_ONLY + ("_tc_sampler", "_tc_lam")
SEED = 17


def student_path() -> str:
    return str(e5.out_root() / "D-d_kd/train/weights/best.pt")


# ---------------------------------------------------------------- pure helpers
def letterbox_544(img_bgr_960x540: np.ndarray) -> np.ndarray:
    """(540, 960, 3) uint8 BGR -> (3, 544, 960) float32 RGB in [0, 1], 2 px of value 114 on top and bottom."""
    if img_bgr_960x540.shape != (540, 960, 3):
        raise ValueError(f"expected a (540, 960, 3) image, got {img_bgr_960x540.shape}")
    padded = np.full((544, 960, 3), 114, dtype=img_bgr_960x540.dtype)
    padded[2:542] = img_bgr_960x540
    rgb = np.ascontiguousarray(padded[..., ::-1])
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)).astype(np.float32) / 255.0


class TripletSampler:
    """Random triplets (prev, mid, next) of consecutive frames of `frames_dir` (f_*.jpg, sorted)."""

    def __init__(self, frames_dir: str | Path, k: int, seed: int) -> None:
        self.files = sorted(Path(frames_dir).glob("f_*.jpg"))
        if len(self.files) < 3:
            raise ValueError(f"{frames_dir}: need at least 3 frames f_*.jpg, found {len(self.files)}")
        self.k, self.rng = int(k), random.Random(seed)

    def _read(self, p: Path) -> np.ndarray:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"cannot read {p}")
        return letterbox_544(img)

    def sample(self) -> torch.Tensor:
        """(3k, 3, 544, 960), ordered [prev0, mid0, next0, prev1, mid1, next1, ...]."""
        imgs = []
        for _ in range(self.k):
            i = self.rng.randint(1, len(self.files) - 2)
            imgs += [self._read(self.files[j]) for j in (i - 1, i, i + 1)]
        return torch.from_numpy(np.stack(imgs))


Dets = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def teacher_dets(boxes_px: torch.Tensor, scores_logits: torch.Tensor, classes: Sequence[int], conf: float, iou: float) -> list[Dets]:
    """boxes_px (b, anchors, 4) xyxy, scores_logits (b, anchors, nc) -> per image (boxes (n, 4), score (n,), anchor index (n,)).

    score = max over `classes` of sigmoid(logit); anchors with score >= conf go through class-wise NMS (IoU `iou`).
    """
    cls_idx = torch.as_tensor(list(classes), dtype=torch.long, device=scores_logits.device)
    out: list[Dets] = []
    for b, s in zip(boxes_px, scores_logits):
        score, arg = s.sigmoid()[:, cls_idx].max(-1)
        idx = (score >= conf).nonzero(as_tuple=True)[0]
        keep = batched_nms(b[idx].float(), score[idx].float(), arg[idx], iou)
        idx = idx[keep]
        out.append((b[idx], score[idx], idx))
    return out


def _greedy_match(iou: torch.Tensor, thr: float) -> list[int]:
    """iou (n_mid, n_other) -> for every mid the matched column or -1; one-to-one, highest IoU first, IoU >= thr."""
    match = [-1] * iou.shape[0]
    if iou.numel() == 0:
        return match
    vals, flat = iou.flatten().sort(descending=True)
    used_r, used_c = set(), set()
    for v, f in zip(vals.tolist(), flat.tolist()):
        if v < thr:
            break
        r, c = divmod(f, iou.shape[1])
        if r in used_r or c in used_c:
            continue
        match[r] = c
        used_r.add(r)
        used_c.add(c)
    return match


def chain_triplet(dets_prev: Dets, dets_mid: Dets, dets_next: Dets, iou_thr: float, max_chains: int) -> torch.Tensor:
    """(m, 3) long anchor indices (prev, mid, next) of the objects of the mid frame matched on both sides, best teacher score first."""
    empty = torch.zeros((0, 3), dtype=torch.long)
    if len(dets_mid[0]) == 0 or len(dets_prev[0]) == 0 or len(dets_next[0]) == 0:
        return empty.to(dets_mid[2].device)
    mp = _greedy_match(box_iou(dets_mid[0].float(), dets_prev[0].float()), iou_thr)
    mn = _greedy_match(box_iou(dets_mid[0].float(), dets_next[0].float()), iou_thr)
    rows = [i for i in range(len(mp)) if mp[i] >= 0 and mn[i] >= 0]
    rows.sort(key=lambda i: -float(dets_mid[1][i]))
    rows = rows[:max_chains]
    if not rows:
        return empty.to(dets_mid[2].device)
    return torch.stack([torch.stack([dets_prev[2][mp[i]], dets_mid[2][i], dets_next[2][mn[i]]]) for i in rows]).long()


def tc_term(b_prev: torch.Tensor, b_mid: torch.Tensor, b_next: torch.Tensor) -> torch.Tensor:
    """Mean SmoothL1(beta 1) of b_mid - (b_prev + b_next) / 2 over chains and the 4 sides; zero (graph-attached) for 0 chains."""
    if b_mid.shape[0] == 0:
        return b_mid.sum() * 0.0
    d = b_mid - 0.5 * (b_prev + b_next)
    return F.smooth_l1_loss(d, torch.zeros_like(d), beta=1.0)


# ---------------------------------------------------------------- loss
class TCDetectionLoss(kd_train.LDDetectionLoss):
    """LD loss + temporal-consistency term computed by `tc_loss` on unlabeled triplets."""

    def __init__(self, model: nn.Module, teacher: DetectionModel, T: float = T, lam: float = LAM,
                 sampler: Any = None, lam_t: float = LAM_T) -> None:
        super().__init__(model, teacher, T, lam)
        self.sampler, self.lam_t = sampler, float(lam_t)
        self.tc_last, self.chains_last = 0.0, 0
        self.tc_classes: list[int] | None = None      # None: e5.classes() at the first call

    def _decode(self, out: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw head output dict -> (boxes xyxy in input pixels (b, anchors, 4), score logits (b, anchors, nc))."""
        out = out.get("one2many", out)
        anchor_points, stride_tensor = make_anchors(out["feats"], self.stride, 0.5)
        boxes = self.bbox_decode(anchor_points, out["boxes"].permute(0, 2, 1).contiguous()) * stride_tensor
        return boxes, out["scores"].permute(0, 2, 1)

    def tc_loss(self, model: nn.Module) -> torch.Tensor:
        if self.sampler is None:
            raise RuntimeError("no TripletSampler attached: call set_tc() first")
        classes = self.tc_classes if self.tc_classes is not None else e5.classes()
        p = next(model.parameters())
        imgs = self.sampler.sample().to(p.device, p.dtype)
        k = imgs.shape[0] // 3

        with torch.no_grad():
            if self.teacher.training:
                self.teacher.eval()
            tp = next(self.teacher.parameters())
            t_out = self.parse_output(self.teacher(imgs.to(tp.dtype)))
            t_boxes, t_scores = self._decode(t_out)
            dets = teacher_dets(t_boxes, t_scores, classes, TC_CONF, TC_NMS_IOU)
            chains = [chain_triplet(*dets[3 * j:3 * j + 3], TC_CHAIN_IOU, TC_MAX_CHAINS) for j in range(k)]

        bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        flags = [m.training for m in bns]
        for m in bns:
            m.eval()
        try:
            s_out = self.parse_output(model(imgs))
        finally:
            for m, f in zip(bns, flags):
                m.train(f)
        s_boxes, _ = self._decode(s_out)
        if s_boxes.shape[1] != t_boxes.shape[1]:
            raise ValueError(f"teacher and student anchor counts differ: {t_boxes.shape[1]} vs {s_boxes.shape[1]}")

        bp, bm, bn = [], [], []
        for j, c in enumerate(chains):
            c = c.to(s_boxes.device)
            bp.append(s_boxes[3 * j][c[:, 0]])
            bm.append(s_boxes[3 * j + 1][c[:, 1]])
            bn.append(s_boxes[3 * j + 2][c[:, 2]])
        tc = tc_term(*(torch.cat(x).float() for x in (bp, bm, bn)))      # k >= 1, so the lists are never empty
        self.tc_last, self.chains_last = float(tc.detach()), int(sum(len(c) for c in chains))
        return tc


# ---------------------------------------------------------------- model
class TCDetectionModel(kd_train.LDDetectionModel):
    """LDDetectionModel whose loss adds LAM_T * TC (the criterion computes TC, the sampler is attached with `set_tc`)."""

    _tc_lam = LAM_T

    def set_tc(self, sampler: Any, lam_t: float = LAM_T) -> None:
        object.__setattr__(self, "_tc_sampler", sampler)      # outside the module tree, like _teacher_ref
        object.__setattr__(self, "_tc_lam", float(lam_t))
        self.criterion = None

    def init_criterion(self) -> TCDetectionLoss:
        return TCDetectionLoss(self, self._teacher, self._ld_T, self._ld_lam, self.__dict__.get("_tc_sampler"), self._tc_lam)

    def loss(self, batch: dict, preds: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        total, items = super().loss(batch, preds)             # LD loss x batch size: (box, cls, dfl)
        tc = self.criterion.tc_loss(self)
        add = self._tc_lam * tc * batch["img"].shape[0]
        return torch.cat([(total[0] + add).view(1), total[1:]]), items

    def __reduce_ex__(self, protocol: int):
        rv = DetectionModel.__reduce_ex__(self, protocol)
        state = rv[2] if isinstance(rv, tuple) and len(rv) > 2 else None
        if protocol < 2 or not isinstance(state, dict):
            raise RuntimeError("unexpected __reduce_ex__ layout: refusing to serialize, the teacher could leak into a checkpoint")
        clean = {k: v for k, v in state.items() if k not in _TRAIN_ONLY_TC}
        return copyreg._reconstructor, (DetectionModel, object, None), clean


# ---------------------------------------------------------------- trainer
class TCTrainer(kd_train.LDTrainer):
    def get_model(self, cfg: Any = None, weights: Any = None, verbose: bool = True) -> TCDetectionModel:
        model = self.set_model_names_for_load(
            TCDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1))
        if weights:
            model.load(weights)
        teacher = kd_train.load_teacher(self.teacher_path)
        head = teacher.model[-1]
        if head.nc != self.data["nc"] or head.reg_max != model.model[-1].reg_max:
            raise ValueError(f"teacher head (nc {head.nc}, reg_max {head.reg_max}) does not match the student "
                             f"(nc {self.data['nc']}, reg_max {model.model[-1].reg_max})")
        model.set_teacher(teacher, self.T, self.lam)
        model.set_tc(TripletSampler(TC_FRAMES, K_TRIPLETS, SEED), LAM_T)
        LOGGER.info(f"Localization Distillation + TC: teacher {self.teacher_path}, T {self.T}, lam {self.lam}, lam_t {LAM_T}, "
                    f"{K_TRIPLETS} triplets from {TC_FRAMES}")
        return model


class TCLogger(kd_train.LDLogger):
    """LD of the last batch plus TC / chain count; per-epoch means go to tc_epochs.json (appended across resumes)."""

    def __init__(self, path: Path | None = None) -> None:
        super().__init__(path)
        self.tc_last, self.chains_last, self._tc_sum, self._ch_sum = 0.0, 0, 0.0, 0

    def on_batch(self, trainer: Any) -> None:
        super().on_batch(trainer)
        crit = getattr(unwrap_model(trainer.model), "criterion", None)
        if isinstance(crit, TCDetectionLoss):
            self.tc_last, self.chains_last = crit.tc_last, crit.chains_last
            self._tc_sum += self.tc_last
            self._ch_sum += self.chains_last

    def on_epoch(self, trainer: Any) -> None:
        n = max(self._n, 1)
        self.epochs.append({"epoch": int(trainer.epoch) + 1, "ld_mean": self._sum / n, "tc_mean": self._tc_sum / n,
                            "chains_mean": self._ch_sum / n, "batches": self._n})
        self._sum, self._n, self._tc_sum, self._ch_sum = 0.0, 0, 0.0, 0
        if self.path is not None:
            e5.jdump(self.path, self.epochs)


def check_plain_checkpoint_tc(path: Path) -> int:
    """kd_train's check plus: no TC class / sampler reference in the pickles. Returns the plain-YOLO parameter count."""
    with zipfile.ZipFile(path) as z:
        blob = b"".join(z.read(n) for n in z.namelist() if n.endswith(".pkl"))
    bad = [s.decode() for s in (b"TCDetectionModel", b"TCDetectionLoss", b"_tc_sampler", b"_tc_lam") if s in blob]
    if bad:
        raise RuntimeError(f"{path} references {bad}")
    return kd_train.check_plain_checkpoint(path)


def _fit(weights: str, logger: TCLogger, **kw: Any) -> None:
    from ultralytics import YOLO
    m = YOLO(weights)
    m.add_callback("on_train_batch_end", logger.on_batch)
    m.add_callback("on_train_epoch_end", logger.on_epoch)
    m.train(trainer=TCTrainer, **kw)


def _deviation(rd: Path, kind: str, reason: str, **extra: Any) -> None:
    from datetime import datetime, timezone
    p = rd / "deviation.json"
    devs = json.loads(p.read_text()) if p.exists() else []
    devs.append({"utc": datetime.now(timezone.utc).isoformat(), "step": "D-d_kdtc", "kind": kind, "reason": reason, **extra})
    e5.jdump(p, devs)
    print("DEVIATION", kind, reason)


# ---------------------------------------------------------------- commands
def smoke() -> None:
    rd = OUT / "smoke"
    rd.mkdir(parents=True, exist_ok=True)
    args = dict(e5.RECIPE, epochs=1, fraction=0.01, val=False, workers=e5.workers(), classes=e5.classes(),
                data=str(e5.data_yaml("D-d")), seed=SEED, project=str(rd), name="train", exist_ok=True)
    lg = TCLogger()
    _fit(student_path(), lg, **args)
    params = check_plain_checkpoint_tc(rd / "train/weights/last.pt")
    print(f"SMOKE LD last batch: {lg.last:.6f}")
    print(f"SMOKE TC last batch: {lg.tc_last:.6f}")
    print(f"SMOKE chains last batch: {lg.chains_last}")
    print(f"SMOKE last.pt params with plain YOLO(): {params} (expected {STUDENT_PARAMS})")
    if params != STUDENT_PARAMS:
        raise SystemExit(f"parameter count {params} != {STUDENT_PARAMS}: the checkpoint is not the plain D-d student")
    print("SMOKE OK")


def train() -> None:
    rd = OUT
    if (rd / "train.done").exists():
        print("done already", (rd / "train.done").read_text()); return
    rd.mkdir(parents=True, exist_ok=True)
    args = kd_train._train_args(rd)
    student = student_path()
    t0 = time.time()
    name = "train"
    last, last8 = rd / "train/weights/last.pt", rd / "train_b8/weights/last.pt"

    def run_b8() -> str:
        gc.collect()
        torch.cuda.empty_cache()
        _fit(student, TCLogger(rd / "train_b8/tc_epochs.json"), **{**args, "batch": 8, "name": "train_b8"})
        return "train_b8"

    try:
        if last8.exists():
            name = "train_b8"
            if not kd_train._finished(last8):
                _fit(str(last8), TCLogger(rd / "train_b8/tc_epochs.json"), resume=True)
        elif last.exists():
            if not kd_train._finished(last):
                _fit(str(last), TCLogger(rd / "train/tc_epochs.json"), resume=True)
        else:
            _fit(student, TCLogger(rd / "train/tc_epochs.json"), **args)
    except Exception as e:  # noqa: BLE001
        if not e5.is_cuda_oom(e) or name == "train_b8":
            raise
        _deviation(rd, "batch", "CUDA OOM at batch 16 -> batch 8 into train_b8 (nbs 64 kept, lr unchanged); train/ left as is")
        name = run_b8()

    best = rd / name / "weights/best.pt"
    assert best.exists(), best
    params = check_plain_checkpoint_tc(best)
    if params != STUDENT_PARAMS:
        raise SystemExit(f"{best}: {params} parameters, expected {STUDENT_PARAMS}")
    batch_final = int(torch.load(best, map_location="cpu", weights_only=False)["train_args"]["batch"])
    if batch_final != e5.RECIPE["batch"] and name == "train":
        _deviation(rd, "batch", f"Ultralytics reduced the batch to {batch_final} after a CUDA OOM in the first epoch (built-in retry)")
    e5.jdump(rd / "train_meta.json", {
        "method": "Localization Distillation + temporal consistency, amendment 32c", "T": T, "LAM": LAM, "LAM_T": LAM_T,
        "K_TRIPLETS": K_TRIPLETS, "TC_FRAMES": TC_FRAMES, "tc_frames_count": len(list(Path(TC_FRAMES).glob("f_*.jpg"))),
        "epochs": EPOCHS, "teacher": TEACHER, "teacher_sha256": e5.sha256(Path(TEACHER)), "student": student,
        "student_sha256": e5.sha256(Path(student)), "run_dir": name, "batch_final": batch_final, "params": params,
        "seed": SEED, "train_wall_s_this_session": round(time.time() - t0, 1)})
    (rd / "train.done").write_text(name)
    print("TRAIN DONE", best)


def val() -> None:
    rd = OUT
    p = rd / "result.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    if "pt" in res:
        print("D-d_kdtc pt", res["pt"]["mAP50"]); return
    name = (rd / "train.done").read_text().strip() if (rd / "train.done").exists() else "train"
    best = rd / name / "weights/best.pt"
    meta_p = rd / "train_meta.json"
    res.update({"run": "D-d_kdtc", **(json.loads(meta_p.read_text()) if meta_p.exists() else {}),
                "best_pt_sha256": e5.sha256(best), "pt": e5.val_pt(best, e5.classes())})
    base = e5.out_root() / "D-d_kd/result.json"
    if base.exists():
        res["baseline_D-d_kd_pt_mAP50"] = json.loads(base.read_text())["pt"]["mAP50"]
    e5.jdump(p, res)
    print("D-d_kdtc pt mAP50 %.4f" % res["pt"]["mAP50"])


if __name__ == "__main__":
    cmds = {"smoke": smoke, "train": train, "val": val}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        raise SystemExit("usage: python kd_tc_train.py smoke|train|val")
    cmds[sys.argv[1]]()
