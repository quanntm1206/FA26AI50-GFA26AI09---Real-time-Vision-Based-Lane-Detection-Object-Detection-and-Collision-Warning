"""Fine-tune the lane student on A73 CLRNet pseudo-labels + a CULane train subset (app_fps_protocol_v1 amendment_12 D1).

Registered recipe: init = the deployed student recovered from the fp32 ONNX (student_onnx_to_torch.py, parity <= 1e-3); per epoch every A73
training frame (a73_pseudo_labels.py labels.jsonl, val == false) + an equal-size random subset of CULane list/train_gt.txt with GT labels
and the stage-2 teacher distill 0.25 (A73 frames: no distill term, the pseudo-label is the CLRNet output); seed 17, AdamW lr 1e-4 cosine to
0, weight decay 1e-4, batch 32, 8 epochs, BatchNorm statistics frozen (eval mode, affine parameters train); stage-2 augmentation (flip with
slot reversal, x-shift +-40 CULane px, brightness / contrast). The final epoch is the candidate. The held-out A73 session (val == true) is
only reported (loss + exist / loc agreement with the pseudo-label).

Run in WSL (torch cu128):
  python scripts/lane/finetune_student_a73.py --a73 /mnt/d/FA26AI71_lane_student/a73_pseudo_v1 --culane "/mnt/e/Đồ án/data/canonical/CULane" \
      --teacher-dir /mnt/d/FA26AI71_lane_student/teacher_train/predictions --init /mnt/d/FA26AI71_lane_student/a12_init_seed43ep20.pth \
      --out /mnt/d/FA26AI71_lane_student/a12_d1_seed17

amendment_13 D2: labels.jsonl rows of a73_pseudo_labels.py v2 carry "ignore" / "ignore_below_y"; those cells get loc code -2 and the
loss (masked_loss) skips them (exist CE and loc CE only on loc != -2); --culane-ratio 2 = twice as many CULane GT frames as A73 frames
per epoch. v1 labels (no ignore fields) and --culane-ratio 1 reproduce D1.

amendment_56a: --owner DIR (owner_lane_labels.py output, same labels.jsonl row format) + --owner-repeat N: the owner train rows (val == false)
are added N times per epoch on top of the A73 + CULane mix (the CULane subset stays --culane-ratio x the A73 pseudo-label rows); owner val rows
are never trained; A73 pseudo-label rows of the same session within OWNER_DUP_MS of an owner frame (train or val) are dropped (the owner row
wins). Without --owner-repeat nothing changes.

amendment_57: --extra PATH:RATIO (repeatable). PATH = a labels.jsonl (v2 rows, "ignore" honoured, images relative to its folder); rows with
val == true or split == "heldout" are never trained; per epoch round(RATIO * len(A73 pseudo-label train rows)) rows are drawn from it (with
replacement when the source is smaller, seeded) and added on top of the A73 + owner + CULane mix. Without --extra nothing changes (args.json
included).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch.nn.functional as F  # noqa: E402

from train_ufldv2_student import ORI_W, ROWS, CULaneRows, lane_to_rows, loss_fn  # noqa: E402
from ufldv2_student import IMG_H, IMG_W, N_LANES, N_ROWS, UfldV2Student  # noqa: E402


OWNER_DUP_MS = 33   # one video frame at 30 fps: a pseudo-label row this close to an owner frame is the same frame


def drop_owner_duplicates(items: list, owner_rows: list, tol_ms: int = OWNER_DUP_MS) -> tuple[list, int]:
    """(items without the rows within tol_ms of an owner row of the same session, number dropped)."""
    by: dict = {}
    for r in owner_rows:
        by.setdefault(r["session"], []).append(int(r["video_ms"]))
    keep = [r for r in items if not any(abs(int(r["video_ms"]) - t) <= tol_ms for t in by.get(r["session"], ()))]
    return keep, len(items) - len(keep)


def parse_extra(spec: str) -> tuple[Path, float]:
    """'PATH:RATIO' -> (PATH, RATIO); the ratio follows the last colon (Windows drive letters stay in PATH)."""
    path, sep, ratio = spec.rpartition(":")
    if not sep or not path:
        raise ValueError(f"--extra needs PATH:RATIO, got {spec!r}")
    r = float(ratio)
    if r <= 0:
        raise ValueError(f"--extra ratio must be > 0, got {spec!r}")
    return Path(path), r


def draw_indices(size: int, n: int) -> list[int]:
    """n indices of range(size) from the global (seeded) RNG: without replacement when n <= size, else with replacement."""
    return random.sample(range(size), n) if n <= size else random.choices(range(size), k=n)


class A73Rows(Dataset):
    """A73 lane inputs (800x320 BGR JPEG = the app input) with CLRNet slot lanes in CULane 1640x590 coordinates."""

    def __init__(self, root: Path, grid: int, train: bool, val: bool, labels: Path | None = None, exclude_heldout: bool = False):
        self.root, self.grid, self.train = root, grid, train
        rows = [json.loads(l) for l in (labels or root / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.items = [r for r in rows if bool(r["val"]) == val and not (exclude_heldout and r.get("split") == "heldout")]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        img = cv2.imread(str(self.root / r["img"]))  # 320x800 BGR
        lanes = [None if s is None else np.asarray(s, dtype=np.float32) for s in r["slots"]]
        ign = list(r.get("ignore") or [False] * N_LANES)
        below = list(r.get("ignore_below_y") or [None] * N_LANES)
        if self.train:
            if random.random() < 0.5:
                img = img[:, ::-1]
                lanes = [None if l is None else np.c_[ORI_W - 1 - l[:, 0], l[:, 1]] for l in lanes[::-1]]
                ign, below = ign[::-1], below[::-1]
            dx = random.randint(-40, 40)  # CULane px; the input is 800 / 1640 of that
            m = np.float32([[1, 0, dx * IMG_W / ORI_W], [0, 1, 0]])
            img = cv2.warpAffine(np.ascontiguousarray(img), m, (IMG_W, IMG_H), borderMode=cv2.BORDER_CONSTANT)
            lanes = [None if l is None else np.c_[l[:, 0] + dx, l[:, 1]] for l in lanes]
            a, b = random.uniform(0.8, 1.2), random.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        loc = np.stack([lane_to_rows(l, self.grid) if l is not None and len(l) >= 2 else np.full(N_ROWS, -1) for l in lanes])
        apply_ignore(loc, ign, below)
        x = np.ascontiguousarray(img).astype(np.float32).transpose(2, 0, 1) / 255.0
        tx = np.full((N_LANES, N_ROWS), -1.0, dtype=np.float32)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(loc), torch.from_numpy(tx)


def apply_ignore(loc: np.ndarray, ign, below) -> np.ndarray:
    """In place: slot ignored -> every row -2; ignore_below_y -> absent rows below that y (y larger = nearer) -2."""
    for s in range(loc.shape[0]):
        if ign[s]:
            loc[s, :] = -2
        elif below[s] is not None:
            loc[s, (ROWS > float(below[s])) & (loc[s] < 0)] = -2
    return loc


def masked_loss(out, loc, tx, model, distill: float):
    """loss_fn of train_ufldv2_student with cells loc == -2 left out of the exist and loc terms (amendment_13 D2)."""
    valid = loc != -2
    if bool(valid.all()):
        return loss_fn(out, loc, tx, model, distill)
    lg, ex = model.split(out)
    present = loc >= 0
    l_ex = F.cross_entropy(ex[valid].reshape(-1, 2), present[valid].long()) if valid.any() else ex.sum() * 0
    l_loc = F.cross_entropy(lg[present], loc[present]) if present.any() else lg.sum() * 0
    l_kd = lg.sum() * 0
    if distill > 0 and (tx >= 0).any():
        m = tx >= 0
        g = torch.arange(lg.shape[-1], device=lg.device, dtype=torch.float32)
        target = torch.softmax(-0.5 * (g[None] - tx[m][:, None]) ** 2, dim=-1)
        l_kd = F.kl_div(torch.log_softmax(lg[m], -1), target, reduction="batchmean")
    return l_loc + l_ex + distill * l_kd, (l_loc.item(), l_ex.item(), float(l_kd))


def freeze_bn(model: torch.nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


@torch.no_grad()
def evaluate(model, dl) -> dict:
    model.eval()
    n = 0
    tot = ex_ok = ex_n = loc_ok = loc_n = far_pred = far_ref = 0.0
    for x, loc, tx in dl:
        out = model(x.cuda())
        loss, _ = masked_loss(out, loc.cuda(), tx.cuda(), model, 0.0)
        tot += loss.item() * len(x)
        n += len(x)
        lg, ex = model.split(out)
        pres = (ex[..., 1] > ex[..., 0]).cpu()
        ref = loc >= 0
        valid = loc != -2
        ex_ok += float((pres == ref)[valid].sum()); ex_n += float(valid.sum())
        am = lg.argmax(-1).cpu()
        both = pres & ref
        loc_ok += float(((am - loc).abs() <= 2)[both].sum()); loc_n += float(both.sum())
        far_pred += float(pres[..., 36:].sum()); far_ref += float(ref[..., 36:].sum())
    return {"loss": tot / max(n, 1), "exist_acc": ex_ok / max(ex_n, 1), "loc_within2": loc_ok / max(loc_n, 1),
            "far_rows_pred_over_ref": far_pred / max(far_ref, 1), "frames": n}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a73", type=Path, required=True)
    ap.add_argument("--culane", type=Path, required=True)
    ap.add_argument("--teacher-dir", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--distill", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-iters", type=int, default=0)
    ap.add_argument("--owner", type=Path, default=None, help="amendment_56a: owner_lane_labels.py output dir (labels.jsonl + img)")
    ap.add_argument("--owner-repeat", type=int, default=0, help="owner train rows repeated N times per epoch (0 = off)")
    ap.add_argument("--extra", action="append", default=None, metavar="PATH:RATIO",
                    help="amendment_57: extra labels.jsonl (images relative to its folder) drawn RATIO x A73 train rows per epoch; repeatable")
    ap.add_argument("--culane-ratio", type=int, default=1, help="CULane GT frames per A73 frame each epoch (amendment_13 D2: 2)")
    a = ap.parse_args(argv)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.init, map_location="cpu", weights_only=True)
    model = UfldV2Student(grid=ck["grid"], hidden=ck["hidden"]).cuda()
    model.load_state_dict(ck["model"])
    a73 = A73Rows(a.a73, ck["grid"], train=True, val=False)
    a73_val = A73Rows(a.a73, ck["grid"], train=False, val=True)
    cul = CULaneRows(a.culane, "list/train_gt.txt", ck["grid"], train=True, teacher_dir=a.teacher_dir)
    vdl = DataLoader(a73_val, batch_size=32, num_workers=a.workers)
    owner_tr, n_dup = None, 0
    if a.owner_repeat > 0:
        if a.owner is None:
            ap.error("--owner-repeat needs --owner")
        owner_tr = A73Rows(a.owner, ck["grid"], train=True, val=False)
        owner_all = [json.loads(l) for l in (a.owner / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        a73.items, n_dup = drop_owner_duplicates(a73.items, owner_all)
        a73_val.items, _ = drop_owner_duplicates(a73_val.items, owner_all)
    extras = []
    for spec in a.extra or []:
        path, ratio = parse_extra(spec)
        ds_x = A73Rows(path.parent, ck["grid"], train=True, val=False, labels=path, exclude_heldout=True)
        if len(ds_x) == 0:
            ap.error(f"--extra {spec}: no trainable rows")
        extras.append((ds_x, ratio, round(ratio * len(a73))))
    n_cul = a.culane_ratio * len(a73)
    n_own = a.owner_repeat * len(owner_tr) if owner_tr is not None else 0
    n_extra = sum(n for _, _, n in extras)
    steps_per_epoch = (len(a73) + n_own + n_cul + n_extra) // a.batch
    total = a.max_iters or a.epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    (a.out / "args.json").write_text(json.dumps({**{k: str(v) for k, v in vars(a).items() if k != "extra" or v}, "a73_train": len(a73), "a73_val": len(a73_val),
                                                 "culane_per_epoch": n_cul, "steps": total,
                                                 **({"owner_train": len(owner_tr), "owner_per_epoch": n_own, "pseudo_rows_dropped_as_owner": n_dup}
                                                    if owner_tr is not None else {}),
                                                 **({"extra_rows": [len(d) for d, _, _ in extras], "extra_per_epoch": [n for _, _, n in extras]}
                                                    if extras else {})}, indent=1))
    log = {"before": evaluate(model, vdl), "epochs": []}
    print("A73-val before", log["before"], flush=True)
    it, t0 = 0, time.time()
    for ep in range(a.epochs):
        idx = random.sample(range(len(cul)), n_cul)
        parts_ds = [a73, *([owner_tr] * a.owner_repeat if owner_tr is not None else []), Subset(cul, idx)]
        for ds_x, _, n in extras:
            parts_ds.append(Subset(ds_x, draw_indices(len(ds_x), n)))
        ds = ConcatDataset(parts_ds)
        dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                        worker_init_fn=lambda w, e=ep: (random.seed(a.seed * 1000 + e * 10 + w), np.random.seed(a.seed * 1000 + e * 10 + w)))
        model.train(); freeze_bn(model)
        for x, loc, tx in dl:
            out = model(x.cuda(non_blocking=True))
            loss, parts = masked_loss(out, loc.cuda(), tx.cuda(), model, a.distill)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            it += 1
            if it % 50 == 0 or it == 1:
                print(f"ep {ep} it {it}/{total} loss {loss.item():.4f} loc {parts[0]:.3f} ex {parts[1]:.3f} kd {parts[2]:.3f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / it:.3f}s/it", flush=True)
            if a.max_iters and it >= a.max_iters:
                break
        ev = evaluate(model, vdl)
        log["epochs"].append({"epoch": ep + 1, **ev})
        print(f"A73-val ep{ep + 1}", ev, flush=True)
        (a.out / "log.json").write_text(json.dumps(log, indent=1))
        if a.max_iters and it >= a.max_iters:
            torch.save({"model": model.state_dict(), "grid": ck["grid"], "hidden": ck["hidden"], "epoch": ep}, a.out / "smoke.pth")
            return 0
    torch.save({"model": model.state_dict(), "grid": ck["grid"], "hidden": ck["hidden"], "epoch": a.epochs}, a.out / f"ep{a.epochs:02d}.pth")
    (a.out / "DONE").write_text("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
