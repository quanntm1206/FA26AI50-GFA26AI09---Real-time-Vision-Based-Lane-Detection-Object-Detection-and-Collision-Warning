"""v8 step 4: train the VTID2 body-type classifier (protocols/protocol_v8_vtype.json).

  /d/adas_work/.venv/Scripts/python.exe scripts/71_train_vtype.py [--backbone NAME] [--seed S] [--epochs E] [--smoke]

Default: every backbone x seed of config v8. Per run: outputs/<utc>_vtype_<backbone>_s<seed>/{best.pt, run.json}.
Then a summary picks the backbone (mean val macro-F1 over seeds) and the deployed seed, and writes vtype_summary.json.
Checkpoint selection uses val macro-F1 only; test is scored once per run with the selected checkpoint."""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, root, write_json
from dtt.vtype.data import VTID2, load_split
from dtt.vtype.model import build, confusion, ece, fit_temperature, macro_f1, softmax


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    lg, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            lg.append(model(x.to(dev, non_blocking=True)).float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(lg), np.concatenate(ys)


def train_one(cfg, name, seed, epochs, smoke):
    v8 = cfg["v8"]
    classes = v8["classes"]
    base = root() / v8["vtid2_dir"]
    sp = PROJECT_DIR / "protocols" / "vtid2_split.json"
    items = {s: load_split(sp, s) for s in ("train", "val", "test")}
    if smoke:
        items = {s: v[::20] for s, v in items.items()}
    seed_all(seed)
    ds = {
        s: VTID2(base, items[s], classes, v8["img_size"], train=(s == "train"))
        for s in items
    }
    y_tr = ds["train"].labels()
    w = 1.0 / np.bincount(y_tr, minlength=len(classes))[y_tr]  # class-balanced sampling
    g = torch.Generator().manual_seed(seed)
    tr = DataLoader(
        ds["train"],
        batch_size=v8["batch"],
        sampler=WeightedRandomSampler(w, len(w), generator=g),
        num_workers=v8["workers"],
        persistent_workers=True,
        pin_memory=True,
    )
    ev = {
        s: DataLoader(
            ds[s], batch_size=128, num_workers=v8["workers"], persistent_workers=True
        )
        for s in ("val", "test")
    }
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(name, len(classes)).to(dev)
    opt = torch.optim.AdamW(
        model.parameters(), lr=v8["lr"], weight_decay=v8["weight_decay"]
    )
    steps = epochs * len(tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=v8["lr"], total_steps=steps, pct_start=0.05, anneal_strategy="cos"
    )
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=v8["label_smoothing"])
    run = out_dir(
        cfg, f"vtype_{name.split('.')[0]}_s{seed}" + ("_smoke" if smoke else "")
    )
    hist, best = [], (-1.0, -1)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss) * len(y)
        lg, yv = predict(model, ev["val"], dev)
        f1, _ = macro_f1(yv, lg.argmax(1), len(classes))
        hist.append(
            dict(
                epoch=ep,
                train_loss=tot / len(ds["train"]),
                val_macro_f1=f1,
                val_acc=float((lg.argmax(1) == yv).mean()),
            )
        )
        if f1 > best[0]:
            best = (f1, ep)
            torch.save(model.state_dict(), run / "best.pt")
        print(
            f"{name} s{seed} ep{ep} loss {hist[-1]['train_loss']:.3f} val F1 {f1:.4f}",
            flush=True,
        )
    model.load_state_dict(torch.load(run / "best.pt", map_location=dev))
    lv, yv = predict(model, ev["val"], dev)
    lt, yt = predict(model, ev["test"], dev)
    temp = fit_temperature(lv, yv)
    res = dict(
        backbone=name,
        seed=seed,
        epochs=epochs,
        best_epoch=best[1],
        n=dict((s, len(items[s])) for s in items),
        n_params=int(sum(p.numel() for p in model.parameters())),
        minutes=(time.time() - t0) / 60,
        history=hist,
        temperature=temp,
        classes=classes,
    )
    for s, (lg, y) in (("val", (lv, yv)), ("test", (lt, yt))):
        p = lg.argmax(1)
        f1, per = macro_f1(y, p, len(classes))
        res[s] = dict(
            acc=float((p == y).mean()),
            macro_f1=f1,
            f1_per_class=dict(zip(classes, per)),
            confusion=confusion(y, p, len(classes)),
            ece_raw=ece(softmax(lg), y),
            ece_temp=ece(softmax(lg / temp), y),
        )
    write_json(run / "run.json", res, cfg, n_samples=len(items["train"]), seed=seed)
    print(
        f"done {run.name}: val F1 {res['val']['macro_f1']:.4f} test F1 {res['test']['macro_f1']:.4f} acc {res['test']['acc']:.4f}",
        flush=True,
    )
    return run, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    os.environ.setdefault("HF_HOME", cfg["v6"]["hf_home"])
    v8 = cfg["v8"]
    backbones = [args.backbone] if args.backbone else v8["backbones"]
    seeds = [args.seed] if args.seed is not None else v8["seeds"]
    epochs = args.epochs or (1 if args.smoke else v8["epochs"])
    runs = {}
    for b in backbones:
        for s in seeds:
            run, res = train_one(cfg, b, s, epochs, args.smoke)
            runs.setdefault(b, []).append(
                dict(
                    run=run.name,
                    seed=s,
                    val_macro_f1=res["val"]["macro_f1"],
                    test_macro_f1=res["test"]["macro_f1"],
                    test_acc=res["test"]["acc"],
                )
            )
    if args.smoke or len(seeds) < 2:
        return
    mean = {
        b: float(np.mean([r["val_macro_f1"] for r in rs])) for b, rs in runs.items()
    }
    order = sorted(mean, key=lambda b: -mean[b])
    chosen = order[0]
    if (
        len(order) > 1
        and mean[order[0]] - mean[order[1]] <= 0.01
        and "mobilenetv4" in order[1]
    ):
        chosen = order[1]  # protocol: within 0.01 the faster MobileNetV4 wins
    deploy = max(runs[chosen], key=lambda r: r["val_macro_f1"])
    summ = out_dir(cfg, "vtype_summary")
    write_json(
        summ / "vtype_summary.json",
        dict(
            runs=runs,
            mean_val_macro_f1=mean,
            chosen_backbone=chosen,
            deployed_run=deploy["run"],
            mean_test={
                b: dict(
                    macro_f1=float(np.mean([r["test_macro_f1"] for r in rs])),
                    sd=float(np.std([r["test_macro_f1"] for r in rs])),
                    acc=float(np.mean([r["test_acc"] for r in rs])),
                )
                for b, rs in runs.items()
            },
        ),
        cfg,
    )
    print(json.dumps(dict(mean_val=mean, chosen=chosen, deploy=deploy), indent=1))


if __name__ == "__main__":
    main()
