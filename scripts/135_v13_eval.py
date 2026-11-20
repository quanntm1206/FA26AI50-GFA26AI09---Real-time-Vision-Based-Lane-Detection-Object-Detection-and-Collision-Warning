"""v13 evaluation: TTC ladder T0..T4 + T-M (EKF-h + OX-S cue) + OX-M, depth D0..L2-int8 (+ D5 on tracks), reusing the v12 locked
evaluation code (scripts/120: Nusc loader, nusc_depth, nusc_ttc, scoring) on a nuScenes-format dataset.

  --mode dev     nuScenes VAL (opened once in v12 -> dev set now): OX-S cue for every seed run x every (sigma_scale, sigma_floor) of
                 the grid; writes outputs/<utc>_v13_dev/{results.json, selection.json} (seed + cue parameters with the lowest primary MiD).
  --mode locked  Argoverse 2 val logs (protocols/protocol_v13.json, committed BEFORE; TEST_OPENED_v13_av2.json written by this run's
                 preflight). Run ONCE. writes outputs/<utc>_v13_locked/{results.json, results.md, *_rows.csv.gz}.

  /d/adas_work/.venv/Scripts/python.exe scripts/135_v13_eval.py --mode dev --oxs-runs outputs/<a> outputs/<b> outputs/<c>
  /d/adas_work/.venv/Scripts/python.exe scripts/135_v13_eval.py --mode locked
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir  # noqa: E402
from dtt.v12 import evalkit as EK  # noqa: E402
from dtt.v13 import oxs as OX  # noqa: E402

PROTO_V12 = PROJECT_DIR / "protocols" / "protocol_v12.json"
PROTO_V13 = PROJECT_DIR / "protocols" / "protocol_v13.json"
OPENED = PROJECT_DIR / "TEST_OPENED_v13_av2.json"


def _load(name, rel):
    sp = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parent / rel
    )
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


M120 = _load("m120", "120_v12_locked_eval.py")


def git(*a):
    return subprocess.run(
        ["git", *a], cwd=PROJECT_DIR, capture_output=True, text=True, check=True
    ).stdout.strip()


# ------------------------------------------------------------------ OX-S cue on the tracks
def load_oxs(run_dir, dev):
    import torch

    ck = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    m = OX.OXS(ck["backbone"], ck["p"], pretrained=False)
    m.load_state_dict(ck["state"], strict=False)
    return m.to(dev).eval(), ck


def oxs_cue(root, trk, model, ck, dev, gaps=(1,), batch=256, workers=6):
    """{(tid, fidx, k): (logtau, sd_net)} for pairs (t-k, t) of every track (same pairing as the v12 OX-M cue)."""
    import torch
    from torch.utils.data import DataLoader

    from dtt.v13.pairs import RealPairsS

    n = ck["net"]
    box = {(r.tid, r.fidx): r for r in trk.itertuples()}
    rows = []
    for r in trk.itertuples():
        for k in gaps:
            e = box.get((r.tid, r.fidx - k))
            if e is None or (r.y2 - r.y1) < n["min_box_px"]:
                continue
            rows.append(
                dict(
                    tid=r.tid,
                    fidx=int(r.fidx),
                    k=k,
                    img_e=str(root / e.file),
                    img_l=str(root / r.file),
                    ex1=e.x1,
                    ey1=e.y1,
                    ex2=e.x2,
                    ey2=e.y2,
                    lx1=r.x1,
                    ly1=r.y1,
                    lx2=r.x2,
                    ly2=r.y2,
                    logtau=np.nan,
                )
            )
    df = pd.DataFrame(rows)
    ld = DataLoader(
        RealPairsS(df, n, p=ck["p"]),
        batch_size=batch,
        shuffle=False,
        num_workers=workers,
    )
    outs = []
    with torch.no_grad():
        for a, b, _ in ld:
            outs.append(model(a.to(dev), b.to(dev)).float().cpu().numpy())
    o = np.concatenate(outs)
    nb = ck["p"]["n_bins"]
    mu, sd = o[:, nb], np.exp(o[:, nb + 1]) * ck["sigma_scale"]
    return {
        (t, f, k): (float(m_), float(s_))
        for t, f, k, m_, s_ in zip(df.tid, df.fidx, df.k, mu, sd)
    }


def run_extra(ND, trk, specs, cues, cfg):
    """Run extra filter specs (MultiCueEKF with named cues) on every track; returns {name: r array aligned with trk}."""
    ekf_p = M120.S95.ekf_params(cfg)
    prio = json.loads((PROJECT_DIR / "protocols" / "priors_near_v2m.json").read_text())[
        "priors"
    ]
    fps = float(1.0 / ND.img.groupby("scene").t.diff().dropna().median())
    gate = cfg["v10"]["cue"]["gate_nis"]
    out = {m: np.full(len(trk), np.nan) for m in specs}
    for tid, idx in trk.groupby("tid").indices.items():
        g = trk.iloc[idx]
        fy = ND.cam_of[g.scene.iloc[0]]["fy"]
        cu = {
            name: {
                (int(f), k): c[(tid, int(f), k)]
                for f in g.fidx
                for k in (1, 2, 3)
                if (tid, int(f), k) in c
            }
            for name, c in cues.items()
        }
        res = EK.run_track_methods(
            g, specs, ekf_p, fy, prio, cu, cfg["v8"]["kf"]["min_age"], fps, gate
        )
        for m in specs:
            out[m][idx] = res[m]
    return out


def attach(tab, trk, extra):
    """Add r_<name> columns of the extra methods to the GT-matched table (rows keyed by tid, fidx)."""
    k = trk[["tid", "fidx"]].copy()
    for m, v in extra.items():
        k[f"r_{m}"] = v
    return tab.merge(k, on=["tid", "fidx"], how="left")


def tm_spec(sigma_scale, sigma_floor, gaps=(1,)):
    return dict(
        kind="multi",
        cue="oxs",
        sigma_scale=float(sigma_scale),
        sigma_floor=float(sigma_floor),
        gaps=list(gaps),
    )


# ------------------------------------------------------------------ common setup (same models / ctx as the v12 locked run)
def setup_ctx(proto12, cfg, dev):
    P = json.loads((PROJECT_DIR / proto12["ladder_params"]["path"]).read_text())
    S = M120.T93.setup(need_fit=False)
    fuc_fit = M120.S95.load_fuc_fit(S)
    _, models_l1 = M120.S95.load_heads(dev)
    ctx = dict(
        cfg=cfg,
        dev=dev,
        S=S,
        fuc_fit=fuc_fit,
        models_l1=models_l1,
        models_l2=M120.load_l2(proto12, dev),
        onnx_l2=M120.T93.ort_session(proto12["models"]["l2"]["onnx"]["int8"]),
        oxm_cue=M120.oxm_cue,
    )

    def fitd_nusc(ND, dd):
        offs, prov = M120.S95.tracking_offsets(
            fuc_fit, dd.assign(img_h=ND.cam["img_h"]), cfg
        )
        ctx["l1_offsets_provenance"] = prov
        return dict(
            near=dict(H=fuc_fit["H"], offsets=offs, cue_params=fuc_fit["cue_params"])
        )

    ctx["fitd_nusc"] = fitd_nusc
    return P, ctx


def ttc_eval(ND, tab, specs_all, comps, cfg):
    nt = {}
    for cname, sub in (("primary", tab.primary.to_numpy()), ("all", None)):
        nt[cname] = M120.ttc_report(
            M120.ttc_table(tab, specs_all, sub),
            comps,
            cfg["ttc"]["max_ttc_s"],
            ["tid", "fidx"],
        )
    return nt


def mode_dev(a, cfg):
    import torch

    proto12 = json.loads(PROTO_V12.read_text(encoding="utf-8"))
    dev = "cuda"
    ND = M120.Nusc(proto12, "val")
    M120.tick(f"nuScenes val (dev): {len(ND.scenes)} scenes, {len(ND.img)} images")
    P = json.loads((PROJECT_DIR / proto12["ladder_params"]["path"]).read_text())
    hz_dd = ND.with_cam(ND.det.copy())
    hz_dd["horizon_row"] = np.nan
    Pn = M120.LD.self_calibrate(P, hz_dd)
    ox_ck = torch.load(
        PROJECT_DIR / proto12["rungs"]["OXM"]["weights"],
        map_location="cpu",
        weights_only=False,
    )
    trk, tab, specs, tmeta = M120.nusc_ttc(
        ND, Pn, proto12, dict(cfg=cfg, dev=dev, oxm_cue=M120.oxm_cue), ox_ck
    )
    grid_s, grid_f = (
        cfg["v10"]["cue"]["sigma_scale_grid"],
        cfg["v10"]["cue"]["sigma_floor_grid"],
    )
    extra_specs, cues = {}, {}
    for run in a.oxs_runs:
        model, ck = load_oxs(PROJECT_DIR / run, dev)
        tag = Path(run).name
        c = oxs_cue(ND.root, trk, model, ck, dev)
        M120.tick(f"OX-S cue {tag}: {len(c)} pairs")
        cues[f"oxs::{tag}"] = c
        for s_ in grid_s:
            for f_ in grid_f:
                extra_specs[f"TM|{tag}|s{s_}|f{f_}"] = dict(
                    tm_spec(s_, f_), cue=f"oxs::{tag}"
                )
    extra = run_extra(ND, trk, extra_specs, cues, cfg)
    tab2 = attach(tab, trk, extra)
    allspecs = {**specs, **extra_specs}
    rep = ttc_eval(ND, tab2, allspecs, [], cfg)
    mid = {m: rep["primary"]["methods"][m]["mid"]["est"] for m in allspecs}
    best = min(extra_specs, key=lambda m: mid[m])
    _, tag, s_, f_ = best.split("|")
    sel = dict(
        oxs_run=next(r for r in a.oxs_runs if Path(r).name == tag),
        sigma_scale=float(s_[1:]),
        sigma_floor=float(f_[1:]),
        gaps=[1],
        dev_mid_primary=mid[best],
        dev_reference={m: mid[m] for m in specs},
        rule="lowest primary MiD on nuScenes val (dev) over seeds x sigma grid",
        per_seed_best={
            Path(r).name: min(
                (v, k) for k, v in mid.items() if k.startswith(f"TM|{Path(r).name}|")
            )
            for r in a.oxs_runs
        },
    )
    run = out_dir(cfg, "v13_dev")
    M120.dump(run / "results.json", dict(ttc=rep, meta=tmeta, mid_primary=mid))
    (run / "selection.json").write_text(json.dumps(sel, indent=1, default=str))
    print(json.dumps(sel, indent=1, default=str))
    print("written", run)


# ------------------------------------------------------------------ locked (Argoverse 2)
def preflight(proto):
    assert PROTO_V13.exists(), "protocol_v13.json missing"
    assert not OPENED.exists(), (
        f"{OPENED.name} exists: the AV2 test set was already opened"
    )
    assert git("status", "--porcelain", "--", "protocols/protocol_v13.json") == "", (
        "protocol_v13.json not committed"
    )
    head = git("rev-parse", "HEAD")
    for k, v in proto["files_sha256"].items():
        assert M120.M91.sha256(PROJECT_DIR / k if not os.path.isabs(k) else k) == v, (
            f"sha256 mismatch {k}"
        )
    OPENED.write_text(
        json.dumps(
            dict(
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                head=head,
                protocol="protocols/protocol_v13.json",
                note="Argoverse 2 val logs of protocols/v13_av2_logs.json opened for the v13 locked evaluation (once)",
            ),
            indent=1,
        )
    )
    git("add", OPENED.name)
    git(
        "commit",
        "-q",
        "-m",
        "v13: TEST_OPENED_v13_av2.json (Argoverse 2 external test opened, locked protocol)",
    )
    return head


def mode_locked(a, cfg):
    proto = json.loads(PROTO_V13.read_text(encoding="utf-8"))
    proto12 = json.loads(PROTO_V12.read_text(encoding="utf-8"))
    debug = a.mode == "debug"
    head = git("rev-parse", "HEAD") + "-DEBUG" if debug else preflight(proto)
    t0 = time.time()
    dev = "cuda"
    if not debug:
        os.environ["NUSC_ROOT"] = proto["data"]["root"]
    p12 = proto12 if debug else dict(
        proto12,
        data=dict(
            proto12["data"],
            nuscenes=dict(
                gt_run=proto["data"]["gt_run"], cache_run=proto["data"]["cache_run"]
            ),
        ),
        comparisons=proto["comparisons"],
    )
    P, ctx = setup_ctx(proto12, cfg, dev)
    p12 = dict(p12, comparisons=proto["comparisons"])
    # debug: same code path on 6 nuScenes TRAIN scenes (never AV2, never nuScenes val)
    ND = M120.Nusc(p12, "train", 6) if debug else M120.Nusc(p12, "val")
    M120.tick(
        f"AV2: {len(ND.scenes)} logs, {len(ND.img)} images, {len(ND.obj)} objects"
    )
    Pn, selfcal, pop_info, nd, keep = M120.nusc_depth(ND, P, p12, ctx)
    import torch

    ox_ck = torch.load(
        PROJECT_DIR / proto12["rungs"]["OXM"]["weights"],
        map_location="cpu",
        weights_only=False,
    )
    trk, tab, specs, tmeta = M120.nusc_ttc(ND, Pn, p12, ctx, ox_ck)
    tm = proto["rungs"]["T-M"]
    model, ck = load_oxs(PROJECT_DIR / tm["oxs_run"], dev)
    c = oxs_cue(ND.root, trk, model, ck, dev)
    extra = run_extra(
        ND,
        trk,
        {"T-M": tm_spec(tm["sigma_scale"], tm["sigma_floor"], tm["gaps"])},
        {"oxs": c},
        cfg,
    )
    tab2 = attach(tab, trk, extra)
    allspecs = {**specs, "T-M": None}
    comps = [(x["new"], x["base"]) for x in proto["comparisons"] if x["kind"] == "ttc"]
    nt = ttc_eval(ND, tab2, allspecs, comps, cfg)
    nt["meta"] = dict(tmeta, oxs_pairs=len(c))
    res = dict(
        meta=dict(
            mode="locked",
            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            head=head,
            n_boot=M120.N_BOOT,
            seed=M120.SEED,
            wall_s=round(time.time() - t0, 1),
        ),
        av2_depth=dict(
            population=pop_info,
            selfcal=selfcal,
            conditions={k: v for k, v in nd.items() if "|df_exact|" not in k},
        ),
        av2_ttc=nt,
        av2_d5=M120.nusc_d5(tab2, p12),
    )
    res["decisions"] = decide(proto, res)
    run = out_dir(cfg, "v13_locked_DEBUG" if debug else "v13_locked")
    M120.dump(run / "results.json", res)
    trk.to_csv(run / "av2_tracks.csv.gz", index=False)
    tab2.to_csv(run / "av2_ttc_rows.csv.gz", index=False)
    print("written", run)
    for d in res["decisions"]:
        print(d)


def decide(proto, res):
    out = []
    for c in proto["comparisons"]:
        name = f"{c['new']}-{c['base']}"
        if c["kind"] == "ttc":
            d = res["av2_ttc"]["primary"]["paired"].get(name)
        else:
            d = (
                res["av2_depth"]["conditions"]["yolo|z_near|primary"]["paired"]
                .get(name, {})
                .get("abs_rel")
            )
        lab = None
        if d is not None and c.get("rule"):
            lab = (
                "accuracy"
                if d["hi"] < 0
                else ("non-inferior" if d["hi"] < c["margin"] else "worse / not shown")
            )
        out.append(
            dict(name=name, kind=c["kind"], av2=d, label=lab, rule=c.get("rule"))
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "locked", "debug"], required=True)
    ap.add_argument("--oxs-runs", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config()
    (mode_dev if a.mode == "dev" else mode_locked)(a, cfg)


if __name__ == "__main__":
    main()
