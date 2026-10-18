# Branch README — `exp/ttc-proof`

One-liner: **Matched-FA FCW rule ablation (A0–A5) proving scale-TTC (E4 / A4) on real crash_v2**, RTX 4060 laptop.

## Read order (≤5 min)
1. This file (purpose + status)
2. [`CLAIMS_MAP.md`](CLAIMS_MAP.md) — what is Established vs Deferred
3. [`ARTIFACT_INDEX.md`](ARTIFACT_INDEX.md) — which JSON backs each number
4. [`HOW_TO_RUN.md`](HOW_TO_RUN.md) — copy-paste commands
5. [`AFK_SUMMARY_4060.md`](AFK_SUMMARY_4060.md) — narrative snapshot

## Status snapshot (do not retune)
- **C3** A4>A0: PASS · **C4** A4≥A1,A2: PASS
- A4 avoid 0.70 (n=50); FA ≈ 2.05 / 10 min
- Highway A4 0.735 vs Ped A4=A0 0.625
- Ped pack n=16 vs protocol 14 — disclose only
- E3 AbsRel not reportable; E4 OK
- Latency: **FINAL** (p50=10.93 ms, clocks locked; `results/rie_v2/latency_status_FINAL_v1.json`)

## Low disk

Nếu máy **không giữ nổi mọi dataset cùng lúc**, dùng tải/xóa theo stage: [DISK_STAGED_WORKFLOW.md](DISK_STAGED_WORKFLOW.md) (A=TTC crash_v2 -> xóa → B=KITTI P2 -> ...). Giữ `results/` trong git; chỉ xóa raw data.

## Data
- Drive / upload pack: `crash_v2_20261016`
- Local: `D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016`
- Verify: `python machine/exp/ttc_proof/scripts/verify_crash_pack.py --root <pack> --out .../crash_pack_verify.json`

## Do / Don’t
- **Do** re-run repro-gate / verify / pytest after code edits
- **Don’t** retune thresholds after seeing test; don’t edit locked `protocol/*.json` / contracts; don’t push unless human asks
- **Don’t** mix P2 tracker or Lily work into this branch (cross-link only)

## Code
- Package: `Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/`
- Package README: [`../../../../../Phân chia/Integration_Triet_Khang/machine/exp/ttc_proof/README.md`](../../../../../Phân%20chia/Integration_Triet_Khang/machine/exp/ttc_proof/README.md)

Generated: 2026-10-18T08:00:52.238517+00:00

