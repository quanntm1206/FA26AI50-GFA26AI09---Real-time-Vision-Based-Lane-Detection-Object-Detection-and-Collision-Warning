"""Train the row-anchor lane student (scripts/lane/ufldv2_student.py) on CULane train_gt (task brief stage B, B1/B2).

Labels: per lane slot (CULane train_gt existence flags, 4 slots left -> right) and per row anchor (72 CLRNet prior rows),
x is linearly interpolated from the GT points; cell = round(x * (grid-1) / 1639) when 0 <= x < 1640 and the row lies
inside the lane's y-range, else the row is absent. Input = CLRNet crop (rows >= 270) resized to 800x320, BGR / 255.
Loss = CE(loc, present rows) + CE(exist) [+ distill KL to a Gaussian (sigma 1 cell) around teacher x, weight --distill].
Augment: horizontal flip with slot order reversed, brightness/contrast jitter, small x-shift. Checkpoint chosen on VAL
(official evaluator, eval_subset.py) by the caller; this script saves every --save-every epochs.

  python scripts/lane/train_ufldv2_student.py --culane /mnt/e/Đồ\\ án/data/canonical/CULane --out /mnt/d/FA26AI71_lane_student/run_s17 \
      --seed 17 --epochs 30 [--teacher-dir <dir of teacher .lines.txt>] [--distill 0.5] [--max-iters 20]
  python scripts/lane/train_ufldv2_student.py --predict <ckpt> --culane ... --list list/val.txt --pred-out <dir>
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ufldv2_student import IMG_H, IMG_W, N_LANES, N_ROWS, UfldV2Student, row_anchor_y  # noqa: E402

ORI_W, ORI_H, CUT = 1640, 590, 270
ROWS = np.array(row_anchor_y(), dtype=np.float32)  # CULane y, i=0 bottom


def read_lines(p: Path) -> list[np.ndarray]:
    if not p.exists():
        return []
    out = []
    for row in p.read_text().splitlines():
        v = [float(t) for t in row.split()]
        if len(v) >= 4:
            out.append(np.array(v, dtype=np.float32).reshape(-1, 2))
    return out


def lane_to_rows(pts: np.ndarray, grid: int) -> np.ndarray:
    """[N_ROWS] cell index, -1 = absent."""
    pts = pts[np.argsort(pts[:, 1])]
    ys, xs = pts[:, 1], pts[:, 0]
    out = np.full(N_ROWS, -1, dtype=np.int64)
    inside = (ROWS >= ys.min()) & (ROWS <= ys.max())
    x = np.interp(ROWS, ys, xs)
    ok = inside & (x >= 0) & (x < ORI_W)
    out[ok] = np.clip(np.round(x[ok] * (grid - 1) / (ORI_W - 1)), 0, grid - 1).astype(np.int64)
    return out


def slot_lanes(lanes: list[np.ndarray], exist: list[int]) -> list[np.ndarray | None]:
    """CULane lists the existing lanes in slot order; map them back to the 4 slots."""
    slots: list[np.ndarray | None] = [None] * N_LANES
    it = iter(lanes)
    for k, e in enumerate(exist[:N_LANES]):
        if e:
            slots[k] = next(it, None)
    return slots


def preprocess(img: np.ndarray) -> np.ndarray:
    crop = img[CUT:, :, :]
    x = cv2.resize(crop, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0  # BGR
    return np.ascontiguousarray(x.transpose(2, 0, 1))


class CULaneRows(Dataset):
    def __init__(self, root: Path, list_file: str, grid: int, train: bool, teacher_dir: Path | None = None):
        self.root, self.grid, self.train, self.teacher_dir = root, grid, train, teacher_dir
        self.items = []
        for line in (root / list_file).read_text().splitlines():
            t = line.split()
            if not t:
                continue
            exist = [int(v) for v in t[2:6]] if len(t) >= 6 else [1, 1, 1, 1]
            self.items.append((t[0].lstrip("/"), exist))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        name, exist = self.items[i]
        img = cv2.imread(str(self.root / name))
        lanes = slot_lanes(read_lines(self.root / (name[:-4] + ".lines.txt")), exist)
        teach = None
        if self.teacher_dir is not None:
            tl = read_lines(self.teacher_dir / (name[:-4] + ".lines.txt"))
            # teacher lanes have no slot: order by x at the image bottom, left -> right
            teach = sorted(tl, key=lambda a: np.interp(ORI_H, np.sort(a[:, 1]), a[np.argsort(a[:, 1]), 0]))[:N_LANES]
        if self.train:
            if random.random() < 0.5:
                img = img[:, ::-1]
                lanes = [None if l is None else np.c_[ORI_W - 1 - l[:, 0], l[:, 1]] for l in lanes[::-1]]
                if teach is not None:
                    teach = [np.c_[ORI_W - 1 - l[:, 0], l[:, 1]] for l in teach[::-1]]
            dx = random.randint(-40, 40)
            m = np.float32([[1, 0, dx], [0, 1, 0]])
            img = cv2.warpAffine(np.ascontiguousarray(img), m, (ORI_W, ORI_H), borderMode=cv2.BORDER_CONSTANT)
            lanes = [None if l is None else np.c_[l[:, 0] + dx, l[:, 1]] for l in lanes]
            if teach is not None:
                teach = [np.c_[l[:, 0] + dx, l[:, 1]] for l in teach]
            a, b = random.uniform(0.8, 1.2), random.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        loc = np.stack([lane_to_rows(l, self.grid) if l is not None else np.full(N_ROWS, -1) for l in lanes])
        tx = np.full((N_LANES, N_ROWS), -1.0, dtype=np.float32)
        if teach is not None:
            for k, l in enumerate(teach[:N_LANES]):
                c = lane_to_rows(l, 10 * self.grid)  # fine x, divide back to a fractional cell
                ok = c >= 0
                tx[k, ok] = c[ok] / 10.0
        return torch.from_numpy(preprocess(np.ascontiguousarray(img))), torch.from_numpy(loc), torch.from_numpy(tx)


def loss_fn(out, loc, tx, model, distill: float):
    lg, ex = model.split(out)  # [B,L,R,G], [B,L,R,2]
    present = loc >= 0
    l_ex = F.cross_entropy(ex.reshape(-1, 2), present.reshape(-1).long())
    l_loc = F.cross_entropy(lg[present], loc[present]) if present.any() else lg.sum() * 0
    l_kd = lg.sum() * 0
    if distill > 0 and (tx >= 0).any():
        m = tx >= 0
        g = torch.arange(lg.shape[-1], device=lg.device, dtype=torch.float32)
        target = torch.softmax(-0.5 * (g[None] - tx[m][:, None]) ** 2, dim=-1)  # Gaussian, sigma = 1 cell
        l_kd = F.kl_div(torch.log_softmax(lg[m], -1), target, reduction="batchmean")
    return l_loc + l_ex + distill * l_kd, (l_loc.item(), l_ex.item(), float(l_kd))


def decode_lanes(out: torch.Tensor, model, grid: int) -> list[list[tuple[float, float]]]:
    """Same rule as UfldV2Decoder.kt (argmax + softmax mean over +-1, exist logit, >= 2 points), CULane pixels."""
    lg, ex = model.split(out[None])
    lg, ex = lg[0], ex[0]
    lanes = []
    for l in range(N_LANES):
        pts = []
        for i in range(N_ROWS):
            if ex[l, i, 1] <= ex[l, i, 0]:
                continue
            b = int(lg[l, i].argmax())
            lo, hi = max(0, b - 1), min(grid - 1, b + 1)
            w = torch.softmax(lg[l, i, lo:hi + 1], 0)
            k = float((w * torch.arange(lo, hi + 1, device=w.device, dtype=torch.float32)).sum())
            pts.append((k * (ORI_W - 1) / (grid - 1), float(ROWS[i])))
        if len(pts) >= 2:
            lanes.append(pts)
    return lanes


def predict(a) -> None:
    ck = torch.load(a.predict, map_location="cpu", weights_only=True)
    assert tuple(ck.get("input_wh", (800, 320))) == (IMG_W, IMG_H), ("set UFLD_INPUT_WH to the checkpoint size", ck.get("input_wh"))
    model = UfldV2Student(grid=ck["grid"], hidden=ck["hidden"]).cuda().eval()
    model.load_state_dict(ck["model"])
    ds = CULaneRows(a.culane, a.list, ck["grid"], train=False)
    dl = DataLoader(ds, batch_size=16, num_workers=a.workers)
    k = 0
    with torch.no_grad():
        for x, _, _ in dl:
            outs = model(x.cuda())
            for o in outs:
                name = ds.items[k][0]
                k += 1
                p = a.pred_out / (name[:-4] + ".lines.txt")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("".join(" ".join(f"{u:.2f} {v:.0f}" for u, v in ln) + "\n" for ln in decode_lanes(o, model, ck["grid"])))
    print(f"wrote {k} predictions to {a.pred_out}")


def train(a) -> None:
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    model = UfldV2Student(grid=a.grid, hidden=a.hidden, pretrained=True).cuda()
    ds = CULaneRows(a.culane, "list/train_gt.txt", a.grid, train=True, teacher_dir=a.teacher_dir)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    worker_init_fn=lambda w: (random.seed(a.seed * 100 + w), np.random.seed(a.seed * 100 + w)))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * len(dl) if not a.max_iters else a.max_iters
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.03)
    (a.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    it, t0 = 0, time.time()
    for ep in range(a.epochs):
        model.train()
        for x, loc, tx in dl:
            out = model(x.cuda(non_blocking=True))
            loss, parts = loss_fn(out, loc.cuda(), tx.cuda(), model, a.distill)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            it += 1
            if it % 100 == 0 or it == 1:
                print(f"ep {ep} it {it}/{total} loss {loss.item():.4f} loc {parts[0]:.3f} ex {parts[1]:.3f} kd {parts[2]:.3f} "
                      f"{(time.time() - t0) / it:.3f}s/it", flush=True)
            if a.max_iters and it >= a.max_iters:
                torch.save({"model": model.state_dict(), "grid": a.grid, "hidden": a.hidden, "epoch": ep, "input_wh": [IMG_W, IMG_H]}, a.out / "smoke.pth")
                return
        if (ep + 1) % a.save_every == 0 or ep + 1 == a.epochs:
            torch.save({"model": model.state_dict(), "grid": a.grid, "hidden": a.hidden, "epoch": ep, "input_wh": [IMG_W, IMG_H]}, a.out / f"ep{ep + 1:02d}.pth")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--culane", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--grid", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--teacher-dir", type=Path)
    ap.add_argument("--distill", type=float, default=0.0)
    ap.add_argument("--max-iters", type=int, default=0)
    ap.add_argument("--predict", type=Path)
    ap.add_argument("--list", default="list/val.txt")
    ap.add_argument("--pred-out", type=Path)
    a = ap.parse_args()
    predict(a) if a.predict else train(a)


if __name__ == "__main__":
    main()
