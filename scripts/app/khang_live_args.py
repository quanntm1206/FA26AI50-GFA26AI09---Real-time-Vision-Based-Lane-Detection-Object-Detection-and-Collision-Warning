"""Build parallel_perception argv for live KhangBackend (profile v22_pkg10)."""
from __future__ import annotations

import os
import re
from pathlib import Path


def _parse_profile(yaml_text: str, profile: str) -> dict:
    """Minimal YAML extract for profiles.<name> block (no PyYAML dependency)."""
    # find "  name:" under profiles:
    m = re.search(rf"(?m)^  {re.escape(profile)}:\s*(#.*)?$", yaml_text)
    if not m:
        raise KeyError(f"profile {profile!r} not found")
    start = m.end()
    # next top-level profile or end
    m2 = re.search(r"(?m)^  [A-Za-z0-9_]+:\s*(#.*)?$", yaml_text[start:])
    block = yaml_text[start: start + m2.start()] if m2 else yaml_text[start:]
    out: dict = {}
    for line in block.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.split("#", 1)[0].strip()
        if val in ("null", "~", ""):
            out[key] = None
        elif val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            if not inner:
                out[key] = []
            else:
                # split respecting simple quoted tokens
                parts = re.findall(r'"[^"]*"|\'[^\']*\'|[^,\s]+', inner)
                out[key] = [p.strip().strip("\"'") for p in parts]
        else:
            out[key] = val.strip().strip("\"'")
    # runtime.every / source_fps from runtime section
    rm = re.search(r"(?ms)^runtime:\n((?:  .*\n)+)", yaml_text)
    runtime = {}
    if rm:
        for line in rm.group(1).splitlines():
            line = line.strip()
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            runtime[k.strip()] = v.split("#", 1)[0].strip().strip("\"'")
    out["_runtime"] = runtime
    return out


def geodepth_yaml(handoff_root: Path) -> Path:
    candidates = [
        handoff_root / "Phân chia" / "Khang" / "adas-geodepth" / "configs" / "data" / "kitti_tracking.yaml",
        handoff_root / "adas-geodepth" / "configs" / "data" / "kitti_tracking.yaml",
        Path(os.environ.get("GEODEPTH_ROOT", "")) / "configs" / "data" / "kitti_tracking.yaml",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("configs/data/kitti_tracking.yaml not found under HANDOFF_ROOT/GEODEPTH_ROOT")


def build_khang_live_argv(
    *,
    session: str = "live",
    out_dir: str | Path,
    camera: str | Path | None = None,
    profile: str = "v22_pkg10",
    handoff_root: str | Path | None = None,
    handoff_models: str | Path | None = None,
) -> list[str]:
    root = Path(handoff_root or os.environ["HANDOFF_ROOT"])
    models = Path(handoff_models or os.environ["HANDOFF_MODELS"])
    pkg = root / "Phân chia" / "Integration_Triet_Khang"
    yaml_path = geodepth_yaml(root)
    prof = _parse_profile(yaml_text=yaml_path.read_text(encoding="utf-8"), profile=profile)
    runtime = prof.get("_runtime") or {}
    argv = [
        "--video",
        f"live_{session}",
        "--out-dir",
        str(out_dir),
        "--det-result",
        str(models / prof["det_result"]),
        "--vt-car-result",
        str(models / prof["vt_car_result"]),
        "--vt-truck-result",
        str(models / prof["vt_truck_result"]),
    ]
    if prof.get("mask_result"):
        argv += ["--mask-result", str(models / prof["mask_result"])]
    argv += [
        "--lane-roles",
        str(pkg / "quan_provides" / "lane_roles.json"),
        "--onnx-dir",
        str(models / "lane_onnx"),
    ]
    if camera is not None:
        argv += ["--camera", str(camera)]
    every = runtime.get("every")
    if every:
        argv += ["--every", every]
    argv += ["--source-fps", "0", "--max-inflight", "2"]
    argv += ["--fusion-hook", "khang.fusion_hook:hook"]
    flags = prof.get("runtime_flags") or []
    if isinstance(flags, list):
        argv += [str(x) for x in flags]
    return argv


def main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", default="live")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--camera", default=None)
    ap.add_argument("--profile", default="v22_pkg10")
    args = ap.parse_args()
    argv = build_khang_live_argv(
        session=args.session,
        out_dir=args.out_dir,
        camera=args.camera,
        profile=args.profile,
    )
    print(json.dumps(argv, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
