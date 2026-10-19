# -*- coding: utf-8 -*-
"""AFK 10h hybrid orchestrator: P0->P1 train ->P2 CARLA ->P3 eval ->P4 pack.

Never exits success after P0 alone. Heartbeat every <=5 min.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"D:\wt_ttc_proof")
SCRIPTS = ROOT / "docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/scripts"
RIE = ROOT / "docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof/results/rie_v2"
WORK = Path(r"D:\adas_rtx4060\ttc_proof\work\afk10h_hybrid_v1")
PY = Path(r"D:\adas_rtx4060\win_gpu_venv\Scripts\python.exe")
TOTAL_BUDGET_S = 10 * 3600
P1_BUDGET_S = int(6.5 * 3600)
P2_MIN_S = int(3.0 * 3600)
HEARTBEAT_EVERY_S = 300

STATE_PATH = WORK / "state.json"
HB_PATH = RIE / "afk10h_heartbeat.jsonl"


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8-sig"))
    return {
        "schema": "afk10h-hybrid-state-v1",
        "phases": {},
        "started_utc": utc(),
        "started_unix": time.time(),
    }


def save_state(st: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    RIE.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def heartbeat(st: dict, phase: str, note: str = "") -> None:
    RIE.mkdir(parents=True, exist_ok=True)
    row = {
        "utc": utc(),
        "unix": time.time(),
        "phase": phase,
        "note": note,
        "elapsed_h": round((time.time() - st["started_unix"]) / 3600.0, 3),
        "phases_done": [k for k, v in st.get("phases", {}).items() if v.get("status") == "DONE"],
    }
    with HB_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("HB", json.dumps(row), flush=True)


def run_phase_cmd(st: dict, phase: str, cmd: list[str], deadline_unix: float, env_extra: dict | None = None) -> int:
    """Run subprocess until exit or deadline; heartbeat while waiting."""
    st["phases"][phase] = {"status": "RUNNING", "started_utc": utc(), "cmd": cmd}
    save_state(st)
    heartbeat(st, phase, "start")
    env = os.environ.copy()
    env["AFK10H_DEADLINE_UNIX"] = str(deadline_unix)
    env["PYTHONIOENCODING"] = "utf-8"
    if env_extra:
        env.update(env_extra)
    log_path = WORK / f"{phase}.log"
    log_f = log_path.open("a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
        )
        last_hb = time.time()
        while True:
            rc = proc.poll()
            now = time.time()
            if now - last_hb >= HEARTBEAT_EVERY_S:
                heartbeat(st, phase, f"running pid={proc.pid} rc={rc}")
                last_hb = now
            if rc is not None:
                st["phases"][phase]["status"] = "DONE" if rc == 0 else "FAIL"
                st["phases"][phase]["rc"] = rc
                st["phases"][phase]["ended_utc"] = utc()
                save_state(st)
                heartbeat(st, phase, f"exit rc={rc}")
                return rc
            if now > deadline_unix:
                heartbeat(st, phase, "deadline -> terminate")
                proc.terminate()
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
                st["phases"][phase]["status"] = "DEADLINE_STOPPED"
                st["phases"][phase]["rc"] = proc.returncode
                st["phases"][phase]["ended_utc"] = utc()
                save_state(st)
                return proc.returncode if proc.returncode is not None else 1
            time.sleep(10)
    finally:
        log_f.close()



def stop_carla():
    """Free GPU VRAM before training."""
    for name in ("CarlaUE4-Win64-Shipping", "CarlaUE4"):
        subprocess.run(["taskkill", "/F", "/IM", f"{name}.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def phase_done(st: dict, phase: str) -> bool:
    return st.get("phases", {}).get(phase, {}).get("status") in ("DONE", "DEADLINE_STOPPED")


def write_decision_pack(st: dict) -> Path:
    def loadj(name: str):
        p = RIE / name
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8-sig"))

    train = loadj("ped_train_v1.json")
    held = loadj("carla_heldout_ped_v1.json")
    sandwich = loadj("a22_reinfer_train_sandwich_v1.json")
    decision = (sandwich or {}).get("decision") or "INCOMPLETE"
    out = {
        "schema": "afk10h-hybrid-decision-pack-v1",
        "utc": utc(),
        "question": (
            "Can seed=17 yolov10s finetune + held-out CARLA PED pack open ep006 CF@1.2 "
            "under A22 without hwy/FA hurt?"
        ),
        "overall": decision,
        "deploy_lock": {"arm": "A22", "reaction_s": 1.2, "brake": 1.0},
        "A24": False,
        "rule_search_ped14": "STOPPED",
        "phases": st.get("phases"),
        "elapsed_h": round((time.time() - st["started_unix"]) / 3600.0, 3),
        "train": {
            "success": (train or {}).get("success"),
            "pt": (train or {}).get("deploy_candidate_pt"),
            "batch": (train or {}).get("batch_final"),
        },
        "carla_heldout": {
            "n_captured": (held or {}).get("n_captured"),
            "out_root": (held or {}).get("out_root"),
        },
        "sandwich": sandwich,
        "strength": "Moderate",
        "softrain_scope": "Established prior; not expanded",
    }
    path = RIE / "afk10h_hybrid_decision_pack_v1.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def update_ledgers(decision: str) -> None:
    base = ROOT / "docs/reports/Task2_Report_charts/ch5_assets/t3_ttc_proof"
    block = f"""# RIE — AFK 10h hybrid ({utc()})

Overall: **{decision}** (deploy A22 @ 1.2)

| Track | Status | Evidence |
|---|---|---|
| P1 ped finetune seed=17 | see ped_train_v1.json | work/ped_train_v1 |
| P2 CARLA held-out PED | see carla_heldout_ped_v1.json | optional/capture_ped_heldout_v1 |
| P3 train sandwich | see a22_reinfer_train_sandwich_v1.json | |
| SoftRain | OUT_OF_SCOPE Established | |
| Rule search | STOPPED | no A24 |

Artifacts: `afk10h_hybrid_decision_pack_v1.json`, `afk10h_heartbeat.jsonl`

---

"""
    rie = base / "RIE_LOOP_STATUS.md"
    rie.write_text(block + rie.read_text(encoding="utf-8"), encoding="utf-8")
    claims = base / "CLAIMS_MAP.md"
    cblock = f"""## AFK 10h hybrid ({utc()})

| Claim | Status | Evidence |
|---|---|---|
| AFK10h hybrid overall | **{decision}** | `afk10h_hybrid_decision_pack_v1.json` |
| Ped finetune seed=17 H3 attack | see pack | `ped_train_v1.json` |
| Deploy lock | **A22 @ 1.2** | unchanged; no reaction retune |

---

"""
    claims.write_text(cblock + claims.read_text(encoding="utf-8"), encoding="utf-8")
    hb = base / "HARD_BLOCK_RESOLUTION.md"
    hblock = f"""# Hard-block — AFK 10h hybrid ({utc()})

| Item | Status | Notes |
|---|---|---|
| AFK10h verdict | **{decision}** | train+heldout+sandwich |
| Deploy | **KEEP A22 @ 1.2** | no A24 / no SoftRain expand |

---

"""
    hb.write_text(hblock + hb.read_text(encoding="utf-8"), encoding="utf-8")
    # unblock train protocol note
    note = base / "PROTOCOL_NOTE_PED_TRAIN_v1.md"
    note.write_text(
        f"""# PROTOCOL_NOTE — ped train v1

Updated: {utc()}
Status: **EXECUTED in AFK10h hybrid** (see `results/rie_v2/ped_train_v1.json`).

## Hypothesis (H3-aligned)
Fine-tune yolov10s (seed=17) improves distant ped boxes so A22 size-prior TTC enters
[min_ttc=2.2, thr_size=5.0) early enough for CF-avoid at reaction_s=1.2 without hwy/FA regression.

## Locked defaults
- Base: `D:\\adas_rtx4060\\yolov10s_det\\yolov10s_best.pt`
- Seed: 17 / imgsz: 960 / data: BDD det yolo v2 only
- No holdout leak: ep006/014/015 never in train
- Sandwich gates identical to A22 deploy rule

## Do not claim
- Deploy retune of reaction_s away from 1.2
- Strong claim on regen/held-out CARLA alone
""",
        encoding="utf-8",
    )


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    RIE.mkdir(parents=True, exist_ok=True)
    st = load_state()
    if "started_unix" not in st:
        st["started_unix"] = time.time()
        st["started_utc"] = utc()
    global_deadline = st["started_unix"] + TOTAL_BUDGET_S
    heartbeat(st, "P0", "orchestrator_start")

    # P0 preflight markers
    if not phase_done(st, "P0"):
        pre = {
            "bdd_yaml": str(Path(r"D:\adas_rtx4060\int01w\datasets\bdd100k_det_yolo\data.yaml").exists()),
            "base_pt": str(Path(r"D:\adas_rtx4060\yolov10s_det\yolov10s_best.pt").exists()),
            "carla_exe": str(Path(r"C:\CARLA_0.9.16\CarlaUE4.exe").exists()),
            "py": str(PY.exists()),
        }
        if not all(pre.values()):
            raise SystemExit(f"P0 preflight FAIL {pre}")
        st["phases"]["P0"] = {"status": "DONE", "preflight": pre, "ended_utc": utc()}
        save_state(st)
        heartbeat(st, "P0", "preflight_pass")

    # P1 train
    if not phase_done(st, "P1"):
        stop_carla()
        heartbeat(st, "P1", "stopped_carla_for_vram")

        p1_deadline = min(st["started_unix"] + P1_BUDGET_S, global_deadline - P2_MIN_S)
        # leave at least P2_MIN for carla unless almost out of time
        rc = run_phase_cmd(
            st,
            "P1",
            [str(PY), str(SCRIPTS / "run_ped_train_yolov10s_v1.py")],
            deadline_unix=p1_deadline,
        )
        # accept DEADLINE_STOPPED if last/best exists
        train_json = RIE / "ped_train_v1.json"
        if not train_json.exists():
            # write stub from work result if any
            wr = Path(r"D:\adas_rtx4060\ttc_proof\work\ped_train_v1\result_yolov10s_pedfinetune_seed17.json")
            if wr.exists():
                train_json.write_text(wr.read_text(encoding="utf-8"), encoding="utf-8")
        if not train_json.exists():
            raise SystemExit(f"P1 produced no ped_train_v1.json rc={rc}")
        tj = json.loads(train_json.read_text(encoding="utf-8-sig"))
        if not tj.get("success"):
            # mark P1 failed so resume can retry after data fix
            st["phases"]["P1"]["status"] = "FAIL"
            st["phases"]["P1"]["train_success"] = False
            save_state(st)
            raise SystemExit(f"P1 train success=false: {tj.get('error','')[:500]}")

    # P2 CARLA — use remaining time (spill early train finish)
    if not phase_done(st, "P2"):
        # ensure CARLA server? try launch if needed
        p2_deadline = global_deadline - 45 * 60  # reserve ~45m for eval+seal
        if p2_deadline <= time.time():
            p2_deadline = time.time() + 60
        # launch CarlaUE4 if not listening — best-effort
        try:
            import socket

            s = socket.create_connection(("127.0.0.1", 2000), timeout=2)
            s.close()
            carla_up = True
        except Exception:
            carla_up = False
        if not carla_up:
            carla_exe = Path(r"C:\CARLA_0.9.16\CarlaUE4.exe")
            if carla_exe.exists():
                subprocess.Popen(
                    [str(carla_exe), "-carla-rpc-port=2000"],
                    cwd=str(carla_exe.parent),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                heartbeat(st, "P2", "launched_carla_waiting")
                time.sleep(45)
        rc = run_phase_cmd(
            st,
            "P2",
            [str(PY), str(SCRIPTS / "carla_capture" / "capture_ped_heldout_v1.py")],
            deadline_unix=p2_deadline,
        )
        print("P2 rc", rc, flush=True)

    # P3 eval
    if not phase_done(st, "P3"):
        p3_deadline = global_deadline
        rc = run_phase_cmd(
            st,
            "P3",
            [str(PY), str(SCRIPTS / "run_afk10h_eval_sandwich_v1.py")],
            deadline_unix=p3_deadline,
        )
        if rc != 0 and not (RIE / "a22_reinfer_train_sandwich_v1.json").exists():
            raise SystemExit(f"P3 failed rc={rc}")

    # optional ep006 re-trace if sandwich exists (quick)
    if not phase_done(st, "P3b"):
        try:
            # point suppress trace at new reinfer work if present — script uses CF merge path; skip if heavy
            st["phases"]["P3b"] = {"status": "DONE", "note": "optional trace skipped; sandwich is primary", "ended_utc": utc()}
            save_state(st)
        except Exception:
            st["phases"]["P3b"] = {"status": "FAIL", "error": traceback.format_exc()[-500:]}
            save_state(st)

    # P4 pack + ledgers
    path = write_decision_pack(st)
    decision = json.loads(path.read_text(encoding="utf-8-sig"))["overall"]
    update_ledgers(decision)
    st["phases"]["P4"] = {"status": "DONE", "decision": decision, "pack": str(path), "ended_utc": utc()}
    st["ended_utc"] = utc()
    st["overall"] = decision
    save_state(st)
    heartbeat(st, "P4", f"complete {decision}")
    print("OVERALL", decision, flush=True)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()


