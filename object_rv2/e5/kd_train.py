"""Localization Distillation (LD) fine-tune of the phone detector D-d. Amendment 32b, phase 1.

The D-d student (yolo11n, nc 10, 2,591,790 parameters) is fine-tuned for EPOCHS epochs with the D-d recipe (e5.RECIPE) on the D-d data
list (BDD RFS + A73 fold A x10). The frozen teacher is the D1 detector (YOLOv8s ft960, `TEACHER`). On top of the normal v8 loss, the
box-regression distribution of every foreground anchor of the student is pulled toward the teacher's:

    LD = T^2 * mean_{fg anchors, 4 sides} KL( softmax(t / T) || softmax(s / T) ),   loss_box += LAM * LD

where s / t are the (reg_max = 16)-bin DFL logits of the student / teacher and the foreground anchors come from the student's own
task-aligned assignment (TAL). Reference: Zheng et al., "Localization Distillation for Dense Object Detection", CVPR 2022,
arXiv 2102.12252.

  python kd_train.py smoke|train|val        (run in the WSL venv /home/admin_mugen/adas_exp/.venv, Ultralytics 8.4.171)

  smoke  1 epoch, fraction 0.01, val=False, project <out_root>/D-d_kd_smoke; prints the LD of the last batch and the parameter
         count of the saved last.pt loaded with plain `YOLO()` (must be 2,591,790).
  train  10 epochs into <out_root>/D-d_kd/train (resumes from last.pt, CUDA OOM -> batch 8 into train_b8 + deviation.json);
         writes train_meta.json and ld_epochs.json.
  val    BDD val 7-class mAP50 of the trained best.pt (e5.val_pt, the same call as e5.val); writes D-d_kd/result.json.

Implementation notes (Ultralytics 8.4.171 API, which differs from older releases):
  * The model output is a dict {"boxes", "scores", "feats"} (a tuple (y, dict) in eval mode); v8DetectionLoss returns
    (loss_vec * batch_size, {"box_loss", "cls_loss", "dfl_loss"}) and the trainer takes loss.sum(). LDDetectionLoss keeps that
    contract: the returned vector still has 3 components (box, cls, dfl) and LAM * LD is added to the box component.
  * The parent exposes the TAL assignment through get_assigned_targets_and_loss(), so the parent body is run exactly once.
  * The teacher lives outside the module tree (`_teacher_ref`, a one-element list). ModelEMA (deepcopy) and save_model (torch.save)
    serialize the model through __reduce_ex__; LDDetectionModel overrides it so that both produce a plain `DetectionModel` without the
    teacher, the criterion or the LD settings. Hence best.pt / last.pt hold no teacher and no reference to this module, and load
    with a plain `YOLO()` in any environment. The EMA copy is therefore a plain model, so validation uses the standard v8 loss.
  * The LD term is computed with log_target=True (KL = sum p_t (log p_t - log p_s), p_t = exp(log_softmax(t / T))). This is the same
    quantity as F.kl_div(log_softmax(s / T), softmax(t / T)), but identical logits give exactly 0 instead of ~1e-7 x T^2 of rounding.
"""
from __future__ import annotations

import copyreg
import gc
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402  (same folder; import-safe, no side effects)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
from ultralytics.models.yolo.detect import DetectionTrainer  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils import LOGGER, RANK  # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss  # noqa: E402
from ultralytics.utils.torch_utils import unwrap_model  # noqa: E402

TEACHER = "/mnt/d/FA26AI71_d4/d1_rfs_best.pt"
T = 10.0
LAM = 0.25
EPOCHS = 10
STUDENT_PARAMS = 2591790          # D-d (yolo11n, nc 10)
_TRAIN_ONLY = ("criterion", "_teacher_ref", "_ld_T", "_ld_lam")   # never serialized / deep-copied with the model


def student_path() -> str:
    """D-d best.pt of the current E5 output dir (needs the E5_CURRENT pointer, so it is resolved lazily)."""
    return str(e5.out_root() / "D-d/train/weights/best.pt")


def __getattr__(name: str) -> str:   # PEP 562: `kd_train.STUDENT` without touching e5.out_root() at import time
    if name == "STUDENT":
        return student_path()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------- loss
class LDDetectionLoss(v8DetectionLoss):
    """v8 detection loss + Localization Distillation of the DFL distributions from a frozen teacher."""

    def __init__(self, model: nn.Module, teacher: DetectionModel, T: float = 10.0, lam: float = 0.25) -> None:
        super().__init__(model)
        if not self.use_dfl:
            raise ValueError("Localization Distillation needs a DFL head (reg_max > 1)")
        if T <= 0 or lam < 0:
            raise ValueError(f"need T > 0 and lam >= 0, got T={T}, lam={lam}")
        self.T, self.lam = float(T), float(lam)
        self.teacher = teacher.to(self.device).eval().requires_grad_(False)
        self.ld_last = 0.0

    def _dist(self, boxes: torch.Tensor) -> torch.Tensor:
        """(b, 4 * reg_max, anchors) raw head output -> (b, anchors, 4, reg_max); same layout as bbox_decode."""
        b, _, a = boxes.shape
        return boxes.permute(0, 2, 1).reshape(b, a, 4, self.reg_max)

    @torch.no_grad()
    def _teacher_boxes(self, img: torch.Tensor) -> torch.Tensor:
        """Raw teacher DFL logits for the batch, taken from the same dict the student loss reads (autocast is inherited)."""
        if self.teacher.training:
            self.teacher.eval()
        out = self.parse_output(self.teacher(img))
        if not isinstance(out, dict):
            raise TypeError(f"teacher returned {type(out).__name__}, expected the raw prediction dict")
        return out.get("one2many", out)["boxes"]

    @staticmethod
    def ld_term(s: torch.Tensor, t: torch.Tensor, fg_mask: torch.Tensor, T: float) -> torch.Tensor:
        """T^2 * KL(softmax(t / T) || softmax(s / T)) summed over the bins, averaged over the 4 sides and the fg anchors.

        s, t: (b, anchors, 4, reg_max); fg_mask: (b, anchors) bool. Zero (still attached to the graph) when no anchor is foreground.
        """
        s_fg, t_fg = s[fg_mask].float(), t[fg_mask].float()      # (n, 4, reg_max)
        if s_fg.shape[0] == 0:
            return s.sum() * 0.0
        kl = F.kl_div(F.log_softmax(s_fg / T, -1), F.log_softmax(t_fg / T, -1), reduction="none", log_target=True).sum(-1)
        return kl.mean() * (T * T)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        preds = self.parse_output(preds)
        (fg_mask, *_), loss, _ = self.get_assigned_targets_and_loss(preds, batch)   # parent body, run once; loss: (box, cls, dfl)
        batch_size = preds["boxes"].shape[0]

        s = self._dist(preds["boxes"])
        t = self._dist(self._teacher_boxes(batch["img"]))
        if s.shape[1] != t.shape[1]:
            raise ValueError(f"teacher and student anchor counts differ: {t.shape[1]} vs {s.shape[1]}")
        if s.shape != t.shape:
            raise ValueError(f"teacher and student DFL shapes differ: {tuple(t.shape)} vs {tuple(s.shape)}")

        ld = self.ld_term(s, t, fg_mask.bool(), self.T)
        self.ld_last = float(ld.detach())
        loss = torch.cat([(loss[0] + self.lam * ld).view(1), loss[1:]])   # LD joins the box component
        return loss * batch_size, dict(zip(self.loss_names, loss.detach()))


# ---------------------------------------------------------------- model
class LDDetectionModel(DetectionModel):
    """DetectionModel whose criterion is LDDetectionLoss. Attach the teacher with `set_teacher` after construction."""

    _ld_T = T
    _ld_lam = LAM

    @property
    def _teacher(self) -> DetectionModel:
        ref = self.__dict__.get("_teacher_ref")
        if not ref:
            raise RuntimeError("no teacher attached: call set_teacher() first")
        return ref[0]

    def set_teacher(self, teacher: DetectionModel, T: float = T, lam: float = LAM) -> None:
        """Keep the frozen teacher outside the module tree (not in state_dict, not moved by .train(), not in the optimizer)."""
        teacher.eval().requires_grad_(False)
        object.__setattr__(self, "_teacher_ref", [teacher])
        self._ld_T, self._ld_lam = float(T), float(lam)
        self.criterion = None            # rebuilt by loss() on the next call (BaseModel.loss behaviour)

    def init_criterion(self) -> LDDetectionLoss:
        return LDDetectionLoss(self, self._teacher, self._ld_T, self._ld_lam)

    def __reduce_ex__(self, protocol: int):
        """deepcopy (ModelEMA) and pickle (checkpoints) yield a plain DetectionModel without teacher / criterion / LD settings."""
        rv = super().__reduce_ex__(protocol)
        state = rv[2] if isinstance(rv, tuple) and len(rv) > 2 else None
        if protocol < 2 or not isinstance(state, dict):
            raise RuntimeError("unexpected __reduce_ex__ layout: refusing to serialize, the teacher could leak into a checkpoint")
        clean = {k: v for k, v in state.items() if k not in _TRAIN_ONLY}
        return copyreg._reconstructor, (DetectionModel, object, None), clean


def load_teacher(path: str) -> DetectionModel:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck.get("model") or ck.get("ema")
    if m is None:
        raise ValueError(f"{path}: no 'model' / 'ema' entry")
    return m.float().eval().requires_grad_(False)


# ---------------------------------------------------------------- trainer
class LDTrainer(DetectionTrainer):
    """DetectionTrainer that builds an LDDetectionModel and attaches the frozen teacher."""

    teacher_path: str = TEACHER
    T: float = T
    lam: float = LAM

    def get_model(self, cfg: Any = None, weights: Any = None, verbose: bool = True) -> LDDetectionModel:
        model = self.set_model_names_for_load(
            LDDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        )
        if weights:
            model.load(weights)                                   # student weights (D-d best.pt)
        teacher = load_teacher(self.teacher_path)
        head = teacher.model[-1]
        if head.nc != self.data["nc"] or head.reg_max != model.model[-1].reg_max:
            raise ValueError(f"teacher head (nc {head.nc}, reg_max {head.reg_max}) does not match the student "
                             f"(nc {self.data['nc']}, reg_max {model.model[-1].reg_max})")
        model.set_teacher(teacher, self.T, self.lam)
        LOGGER.info(f"Localization Distillation: teacher {self.teacher_path}, T {self.T}, lam {self.lam}")
        return model

    def set_model_attributes(self) -> None:
        """Called by _setup_train right after the student is moved to the device: move the teacher with it."""
        super().set_model_attributes()
        model = unwrap_model(self.model)
        if isinstance(model, LDDetectionModel):
            model._teacher.to(self.device)


# ---------------------------------------------------------------- helpers
class LDLogger:
    """Trainer callbacks: LD of the last batch and the per-epoch mean (ld_epochs.json, appended across resumes)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path, self.last, self._sum, self._n = path, 0.0, 0.0, 0
        self.epochs: list[dict] = json.loads(path.read_text()) if path is not None and path.exists() else []

    def on_batch(self, trainer: Any) -> None:
        crit = getattr(unwrap_model(trainer.model), "criterion", None)
        if isinstance(crit, LDDetectionLoss):
            self.last = crit.ld_last
            self._sum, self._n = self._sum + self.last, self._n + 1

    def on_epoch(self, trainer: Any) -> None:
        self.epochs.append({"epoch": int(trainer.epoch) + 1, "ld_mean": self._sum / max(self._n, 1), "batches": self._n})
        self._sum, self._n = 0.0, 0
        if self.path is not None:
            e5.jdump(self.path, self.epochs)


def check_plain_checkpoint(path: Path) -> int:
    """The checkpoint must not reference this module or hold a teacher; returns the parameter count seen by a plain YOLO()."""
    from ultralytics import YOLO
    with zipfile.ZipFile(path) as z:
        blob = b"".join(z.read(n) for n in z.namelist() if n.endswith(".pkl"))
    bad = [s.decode() for s in (b"LDDetectionModel", b"LDDetectionLoss", b"_teacher_ref", b"_ld_lam") if s in blob]
    if bad:
        raise RuntimeError(f"{path} references {bad}")
    return sum(p.numel() for p in YOLO(str(path)).model.parameters())


def _fit(weights: str, logger: LDLogger, **kw: Any) -> None:
    from ultralytics import YOLO
    m = YOLO(weights)
    m.add_callback("on_train_batch_end", logger.on_batch)
    m.add_callback("on_train_epoch_end", logger.on_epoch)
    m.train(trainer=LDTrainer, **kw)


def _finished(last: Path) -> bool:
    """last.pt of a completed run has its optimizer stripped (epoch -1) or the final epoch saved."""
    ck = torch.load(last, map_location="cpu", weights_only=False)
    return ck.get("optimizer") is None or int(ck.get("epoch", -1)) + 1 >= EPOCHS


def _train_args(rd: Path, **extra: Any) -> dict:
    return dict(e5.RECIPE, epochs=EPOCHS, workers=e5.workers(), classes=e5.classes(), data=str(e5.data_yaml("D-d")), seed=17,
                project=str(rd), name="train", exist_ok=True, **extra)


def _deviation(rd: Path, kind: str, reason: str, **extra: Any) -> None:
    p = rd / "deviation.json"
    devs = json.loads(p.read_text()) if p.exists() else []
    devs.append({"utc": datetime.now(timezone.utc).isoformat(), "step": "D-d_kd", "kind": kind, "reason": reason, **extra})
    e5.jdump(p, devs)
    print("DEVIATION", kind, reason)


# ---------------------------------------------------------------- commands
def smoke() -> None:
    out = e5.out_root()
    rd = out / "D-d_kd_smoke"
    args = dict(e5.RECIPE, epochs=1, fraction=0.01, val=False, workers=e5.workers(), classes=e5.classes(),
                data=str(e5.data_yaml("D-d")), seed=17, project=str(rd), name="train", exist_ok=True)
    lg = LDLogger()
    _fit(student_path(), lg, **args)
    last = rd / "train/weights/last.pt"
    params = check_plain_checkpoint(last)
    print(f"SMOKE LD last batch: {lg.last:.6f}")
    print(f"SMOKE last.pt params with plain YOLO(): {params} (expected {STUDENT_PARAMS})")
    if params != STUDENT_PARAMS:
        raise SystemExit(f"parameter count {params} != {STUDENT_PARAMS}: the checkpoint is not the plain D-d student")
    print("SMOKE OK")


def train() -> None:
    out = e5.out_root()
    rd = out / "D-d_kd"
    if (rd / "train.done").exists():
        print("done already", (rd / "train.done").read_text()); return
    rd.mkdir(parents=True, exist_ok=True)
    args = _train_args(rd)
    student = student_path()
    t0 = time.time()
    name = "train"
    last, last8 = rd / "train/weights/last.pt", rd / "train_b8/weights/last.pt"

    def run_b8() -> str:
        gc.collect()
        torch.cuda.empty_cache()
        _fit(student, LDLogger(rd / "train_b8/ld_epochs.json"), **{**args, "batch": 8, "name": "train_b8"})
        return "train_b8"

    try:
        if last8.exists():
            name = "train_b8"
            if not _finished(last8):
                _fit(str(last8), LDLogger(rd / "train_b8/ld_epochs.json"), resume=True)
        elif last.exists():
            if not _finished(last):
                _fit(str(last), LDLogger(rd / "train/ld_epochs.json"), resume=True)
        else:
            _fit(student, LDLogger(rd / "train/ld_epochs.json"), **args)
    except Exception as e:  # noqa: BLE001
        if not e5.is_cuda_oom(e) or name == "train_b8":
            raise
        _deviation(rd, "batch", "CUDA OOM at batch 16 -> batch 8 into train_b8 (nbs 64 kept, lr unchanged); train/ left as is")
        name = run_b8()

    best = rd / name / "weights/best.pt"
    assert best.exists(), best
    params = check_plain_checkpoint(best)
    if params != STUDENT_PARAMS:
        raise SystemExit(f"{best}: {params} parameters, expected {STUDENT_PARAMS}")
    batch_final = int(torch.load(best, map_location="cpu", weights_only=False)["train_args"]["batch"])
    if batch_final != e5.RECIPE["batch"] and name == "train":
        _deviation(rd, "batch", f"Ultralytics reduced the batch to {batch_final} after a CUDA OOM in the first epoch (built-in retry)")
    e5.jdump(rd / "train_meta.json", {
        "method": "Localization Distillation (arXiv 2102.12252), amendment 32b phase 1", "T": T, "LAM": LAM, "epochs": EPOCHS,
        "teacher": TEACHER, "teacher_sha256": e5.sha256(Path(TEACHER)), "student": student,
        "student_sha256": e5.sha256(Path(student)), "run_dir": name, "batch_final": batch_final, "params": params,
        "seed": 17, "train_wall_s_this_session": round(time.time() - t0, 1)})
    (rd / "train.done").write_text(name)
    print("TRAIN DONE", best)


def val() -> None:
    out = e5.out_root()
    rd = out / "D-d_kd"
    p = rd / "result.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    if "pt" in res:
        print("D-d_kd pt", res["pt"]["mAP50"]); return
    name = (rd / "train.done").read_text().strip() if (rd / "train.done").exists() else "train"
    best = rd / name / "weights/best.pt"
    meta_p = rd / "train_meta.json"
    res.update({"run": "D-d_kd", **(json.loads(meta_p.read_text()) if meta_p.exists() else {}),
                "best_pt_sha256": e5.sha256(best), "pt": e5.val_pt(best, e5.classes())})
    base = out / "D-d/result.json"
    if base.exists():
        res["baseline_D-d_pt_mAP50"] = json.loads(base.read_text())["pt"]["mAP50"]
    e5.jdump(p, res)
    print("D-d_kd pt mAP50 %.4f" % res["pt"]["mAP50"])


if __name__ == "__main__":
    cmds = {"smoke": smoke, "train": train, "val": val}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        raise SystemExit("usage: python kd_train.py smoke|train|val")
    cmds[sys.argv[1]]()
