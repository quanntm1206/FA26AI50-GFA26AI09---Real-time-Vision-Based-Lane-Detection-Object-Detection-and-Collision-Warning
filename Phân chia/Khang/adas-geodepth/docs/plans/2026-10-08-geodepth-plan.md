# GeoDepth Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Module ước lượng khoảng cách xe bằng tam giác đồng dạng + prior chiều cao theo loại xe (classifier thật), chứng minh tốt hơn baseline về AbsRel trên KITTI, ráp với Object + Lane của handoff, xuất video 3 module và bài nộp role `khang`.

**Architecture:** Project `adas-geodepth` (package `geodepth`) chứa toàn bộ data/method/eval/viz, config-driven (YAML + env var). Mọi thứ dựng trên một **bảng object** JSONL (mỗi dòng = 1 vật KITTI + GT + split + xác suất loại xe); mỗi method là 1 class đăng ký trong registry, evaluator chung chấm mọi method trên cùng hàng. Tích hợp handoff qua adapter mỏng `khang/fusion_hook.py` gọi `geodepth.integration.handoff_hook`.

**Tech Stack:** Python 3.11 (venv của handoff, `D:\adas_work\.venv`), numpy, pandas, pyyaml, opencv-python, torch 2.11 cu128, ultralytics 8.4.171, transformers (DAv2), pytest; CARLA 0.9.16 trong venv Python 3.12 riêng.

**Spec:** `docs/specs/2026-10-08-geodepth-design.md`

## Global Constraints

- Metric chính: **AbsRel**; luôn báo kèm MAE, RMSE, δ1 (<1.25), coverage; bin `[0,10,20,30,50,inf)` m.
- "Tốt hơn" = CI95 paired bootstrap (10,000 lần, seed 17) của ΔAbsRel (ours − baseline tốt nhất) nằm hẳn < 0, trên **test split ngày**, common set.
- Split ngày: nhóm theo chuỗi calib (P0..Tr_imu_to_velo); nhóm lớn nhất = g0 → train (10 % ngẫu nhiên seed 17 = holdout); g1 = val; còn lại = test. Test mở **một lần** (file marker `outputs/TEST_OPENED.json`, write-once).
- Subset chấm xe: KITTI class ∈ {Car, Van, Truck}, truncated ≤ 0.3, occluded ≤ 2.
- GT = `gt_nearest_m`: khoảng cách dọc tới góc gần nhất của đáy box 3D (port `kitti_nearest_footprint`).
- Classifier: `min_box_height_px = 48`; car head classes `[low, minibus_van, pickup, tall]`; truck head `[articulated_truck, pickup, single_unit_truck, work_van]`; runtime output map: `articulated_truck`,`single_unit_truck` → `heavy_truck`.
- Seeds train: 17, 29, 43 (báo mean ± std).
- Stale cue: 300 ms. Không tune gì trên tập CARLA.
- Không sửa file đóng băng handoff: `contracts/*`, `protocol/*.json`, `quan_provides/*`, `src/adas_baselines/contracts*.py`, `pipeline.py`, `runtime/lane_runtime.py`, weights/ONNX.
- Không hardcode path: mọi path qua env var `KITTI_OBJECT_ROOT`, `KITTI_TRACKING_ROOT`, `HANDOFF_ROOT`, `HANDOFF_MODELS`, `CARLA_ROOT`, `GEODEPTH_OUTPUTS`; venv + outputs trên ổ D (ổ C còn 12 GB).
- Không commit dataset, `*.pt`, `*.onnx`, `outputs/`, `.venv`. Không ghi đè run cũ (run dir có timestamp, tồn tại → lỗi).
- Mọi số trong report phải trỏ tới file JSON trong `outputs/` (path + sha256).

## Review Focus

1. **Box nhỏ / bị cắt mép ảnh** (h < 48 px, truncated) → classifier không chạy; phải fallback prior theo class, không crash, không trả Z vô lý (test trong Task 5).
2. **Xác suất loại xe trống/NaN hoặc head không khớp class** (Van qua car head, Truck qua truck head, Pedestrian không head) → dùng prior class; test trong Task 5.
3. **Depth map khác độ phân giải ảnh + depth cũ > 300 ms** trong hook → scale box, bỏ cue stale với reason code; test trong Task 11.
4. **Track mất rồi xuất hiện lại / timestamp không tăng** → reset filter, không ném lỗi `timestamp_ns must be strictly increasing`; test trong Task 11.
5. **Rò rỉ split** (cùng ngày/calib ở train và test; paper split trùng ảnh) → test assert trong Task 3.

---

## File Structure

```
adas-geodepth/
  pyproject.toml · README.md · .gitignore · .env.example
  configs/
    paths.yaml                  # env-var driven roots
    data/kitti_object.yaml      # subset, bins, class map, split params
    data/kitti_tracking.yaml    # P-ttc sequences
    data/carla.yaml             # capture params
    method/*.yaml               # g1_class_prior, a_type_prior, b_residual, c_fusion, disnet, dav2
    eval/p_day.yaml · eval/p_paper.yaml
    video/kitti_demo.yaml
  src/geodepth/
    __init__.py
    config.py                   # load_yaml(path) with ${ENV:-default}
    io.py                       # read/write jsonl, new_run_dir, sha256
    data/kitti_object.py        # calib, labels, nearest_footprint, build_object_table
    data/splits.py              # day_split, paper_split
    data/kitti_tracking.py      # tracking labels, frames
    perception/vehicle_type.py  # VehicleTypeClassifier (ultralytics cls), HEADS
    depth/base.py               # DistanceMethod protocol + registry
    depth/size_prior.py         # PriorTable, fit_priors, ClassSizePrior (G1), TypeAwareSizePrior (A)
    depth/disnet.py             # DisNet baseline
    depth/residual.py           # ResidualCorrector (B)
    depth/dense.py              # DAv2 median-in-box baseline (reads cached depth)
    depth/fusion.py             # FusedRange (C)
    eval/metrics.py             # distance_metrics, binned_metrics
    eval/bootstrap.py           # paired_bootstrap
    eval/report_tables.py       # markdown tables
    integration/handoff_hook.py # FusionEngine + hook()
    viz/overlay.py · viz/render_video.py
  scripts/
    prepare_kitti.py · classify_crops.py · cache_dense_depth.py · fit_priors.py
    train.py · evaluate.py · evaluate_ttc.py · build_size_prior_json.py
    build_submission.py · make_video.py · carla/capture_distance_gt.py · carla/eval_carla.py
  tests/  (1 file per module)
  reports/geodepth_report.md · reports/figures/ · reports/tables/
handoff repo (07_KHANG_PIPELINE_HANDOFF/repo/Phân chia/Integration_Triet_Khang/):
  khang/__init__.py · khang/fusion_hook.py · khang/tests/test_fusion_hook.py
```

Shell conventions in this plan (Git Bash on Windows):
```bash
export PY=/d/adas_work/.venv/Scripts/python.exe
export GD=/d/FPTUNIVERSITY/Do_an/adas-geodepth
export HANDOFF_ROOT=/d/FPTUNIVERSITY/Do_an/07_KHANG_PIPELINE_HANDOFF/repo
export HANDOFF_MODELS=/d/FPTUNIVERSITY/Do_an/07_KHANG_PIPELINE_HANDOFF/models
export KITTI_OBJECT_ROOT=/d/FPTUNIVERSITY/Do_an/03_KHANG_DEPTH_TTC/canonical/KITTI/Object
export KITTI_TRACKING_ROOT=/d/FPTUNIVERSITY/Do_an/00_SHARED_INTEGRATION/canonical/KITTI/Tracking
export CARLA_ROOT=/d
export GEODEPTH_OUTPUTS=$GD/outputs
export PKG="$HANDOFF_ROOT/Phân chia/Integration_Triet_Khang"
```

---

### Task 0: Môi trường + kiểm khởi động handoff

**Files:** none created in repo (venv ở `D:\adas_work`).

**Interfaces:** Produces: `$PY` có torch cu128, ultralytics, onnxruntime-gpu, `import adas_baselines` OK.

- [ ] **Step 1: Setup venv theo handoff (Python 3.11, ổ D)**

PowerShell:
```powershell
& "D:\FPTUNIVERSITY\Do_an\07_KHANG_PIPELINE_HANDOFF\repo\Phân chia\Integration_Triet_Khang\machine\run_machine.ps1" -SetupOnly -Author Khang -WorkDir D:\adas_work
```
Expected: dòng `ENV PASS` rồi `SETUP DONE`. Nếu `ENV FAIL` → dừng, báo user kèm file `gate_env_*.json`.

- [ ] **Step 2: Cài adas_baselines editable**

```bash
$PY -m pip install -e "$HANDOFF_ROOT" --no-deps
$PY -c "import adas_baselines.depth.geometric as g; print(g.fuse_range_cues.__name__)"
```
Expected: `fuse_range_cues`

- [ ] **Step 3: Kiểm khởi động (AGENTS.md §1)**

```bash
cd "$PKG" && $PY -m pytest -q -p no:cacheprovider gates/tests
cd "$PKG/runtime" && $PY parallel_perception.py --images "$KITTI_TRACKING_ROOT/training/image_02/0000" --out-dir /d/adas_work/runs/startup_par0 \
  --det-result "$HANDOFF_MODELS/result_yolov10s_seed17.json" --vt-car-result "$HANDOFF_MODELS/result_yolo11s-cls-car_seed17.json" \
  --vt-truck-result "$HANDOFF_MODELS/result_yolo11s-cls-truck_seed17.json" --lane-roles "$PKG/quan_provides/lane_roles.json" \
  --onnx-dir "$HANDOFF_MODELS/lane_onnx" --camera /d/FPTUNIVERSITY/Do_an/07_KHANG_PIPELINE_HANDOFF/camera_profiles/kitti_tracking/0000.json \
  --every depth=3 --source-fps 0 --fusion-hook example_fusion_hook:hook
grep -o '"provider": "[A-Za-z]*"' /d/adas_work/runs/startup_par0/run_manifest.json | sort | uniq -c
```
Expected: pytest all pass (skip scipy OK); 154 frame; provider `CUDAExecutionProvider`. Đối chiếu số dòng `track_frames.jsonl` với `07_KHANG_PIPELINE_HANDOFF/samples/kitti_0000/offline/track_frames.jsonl` (154). Ghi output vào `reports/logs/startup_check.txt`.

---

### Task 1: Scaffold project + config loader

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `README.md`, `configs/paths.yaml`, `src/geodepth/__init__.py`, `src/geodepth/config.py`, `src/geodepth/io.py`
- Test: `tests/test_config.py`, `tests/test_io.py`

**Interfaces:**
- Produces: `geodepth.config.load_yaml(path: str | Path) -> dict` (thay `${VAR}` / `${VAR:-default}` bằng env; thiếu biến không default → `KeyError` nêu tên biến); `geodepth.config.paths() -> dict[str, Path]` (đọc `configs/paths.yaml`); `geodepth.io.read_jsonl(path) -> list[dict]`, `write_jsonl(path, rows) -> None`, `new_run_dir(root: Path, name: str) -> Path` (tạo `root/<UTC yyyymmddTHHMMSSZ>_<name>`, tồn tại → `FileExistsError`), `sha256_file(path) -> str`, `write_json(path, obj, *, overwrite=False)`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_config.py
import pytest
from geodepth.config import load_yaml

def test_env_substitution(tmp_path, monkeypatch):
    monkeypatch.setenv("GD_TEST_ROOT", "/data/x")
    p = tmp_path / "c.yaml"
    p.write_text("root: ${GD_TEST_ROOT}\nother: ${GD_MISSING:-fallback}\nn: 3\n", encoding="utf-8")
    cfg = load_yaml(p)
    assert cfg == {"root": "/data/x", "other": "fallback", "n": 3}

def test_missing_env_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("GD_NOPE", raising=False)
    p = tmp_path / "c.yaml"
    p.write_text("root: ${GD_NOPE}\n", encoding="utf-8")
    with pytest.raises(KeyError, match="GD_NOPE"):
        load_yaml(p)
```
```python
# tests/test_io.py
import pytest
from geodepth.io import new_run_dir, read_jsonl, write_jsonl, write_json

def test_jsonl_roundtrip(tmp_path):
    rows = [{"a": 1}, {"b": [1.5, None]}]
    write_jsonl(tmp_path / "x.jsonl", rows)
    assert read_jsonl(tmp_path / "x.jsonl") == rows

def test_run_dir_write_once(tmp_path):
    d = new_run_dir(tmp_path, "exp")
    assert d.is_dir() and d.name.endswith("_exp")
    write_json(d / "m.json", {"x": 1})
    with pytest.raises(FileExistsError):
        write_json(d / "m.json", {"x": 2})
```

- [ ] **Step 2: Run, verify fail**

Run: `cd $GD && $PY -m pytest tests/test_config.py tests/test_io.py -q`
Expected: FAIL `ModuleNotFoundError: geodepth`

- [ ] **Step 3: Implement**

```toml
# pyproject.toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "geodepth"
version = "0.1.0"
description = "Monocular vehicle distance: similar-triangle geometry + vehicle-type priors"
requires-python = ">=3.11"
dependencies = []  # runtime deps come from the handoff venv (requirements-integration.txt); do not pin twice

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-p no:cacheprovider"

[tool.ruff]
line-length = 120
```
```gitignore
# .gitignore
outputs/
*.pt
*.onnx
*.npy
*.mp4
.venv/
__pycache__/
*.egg-info/
configs/local*.yaml
```
```bash
# .env.example  — copy values into your shell profile; paths differ per machine
KITTI_OBJECT_ROOT=<...>/KITTI/Object
KITTI_TRACKING_ROOT=<...>/KITTI/Tracking
HANDOFF_ROOT=<...>/07_KHANG_PIPELINE_HANDOFF/repo
HANDOFF_MODELS=<...>/07_KHANG_PIPELINE_HANDOFF/models
CARLA_ROOT=<folder containing CarlaUE4.exe>
GEODEPTH_OUTPUTS=<...>/adas-geodepth/outputs
```
```yaml
# configs/paths.yaml
kitti_object: ${KITTI_OBJECT_ROOT}
kitti_tracking: ${KITTI_TRACKING_ROOT}
handoff_root: ${HANDOFF_ROOT}
handoff_models: ${HANDOFF_MODELS}
carla_root: ${CARLA_ROOT:-}
outputs: ${GEODEPTH_OUTPUTS:-outputs}
```
```python
# src/geodepth/__init__.py
"""GeoDepth: monocular vehicle distance from similar triangles + vehicle-type priors."""
__version__ = "0.1.0"
```
```python
# src/geodepth/config.py
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        def sub(m: re.Match) -> str:
            name, default = m.group(1), m.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise KeyError(f"environment variable {name} is not set")
        return _ENV.sub(sub, value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_yaml(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return _expand(yaml.safe_load(fh) or {})


def paths() -> dict[str, Path]:
    cfg = load_yaml(PROJECT_ROOT / "configs" / "paths.yaml")
    return {k: (Path(v) if v else None) for k, v in cfg.items()}
```
```python
# src/geodepth/io.py
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str | Path, obj: Any, *, overwrite: bool = False) -> None:
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def new_run_dir(root: str | Path, name: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(root) / f"{stamp}_{name}"
    run.mkdir(parents=True, exist_ok=False)
    return run


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
```
README.md: mục đích, cài đặt (Task 0 + `pip install -e .`), env vars, lệnh pipeline chính (điền dần ở mỗi task).

- [ ] **Step 4: Install + pass**

```bash
cd $GD && $PY -m pip install -e . --no-deps && $PY -m pytest tests/test_config.py tests/test_io.py -q
```
Expected: `4 passed`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: project scaffold, config loader, io helpers"`

---

### Task 2: KITTI Object loader + GT nearest footprint + bảng object

**Files:**
- Create: `src/geodepth/data/__init__.py`, `src/geodepth/data/kitti_object.py`, `configs/data/kitti_object.yaml`, `scripts/prepare_kitti.py`
- Test: `tests/test_kitti_object.py`

**Interfaces:**
- Produces: `read_calib(path) -> KittiCalib` (`fx, fy, cx, cy: float`, `P2: np.ndarray (3,4)`, `key: str` = toàn bộ giá trị các dòng calib nối bằng `|`); `read_labels(path) -> list[dict]` (keys `kitti_class, truncated, occluded, alpha, bbox_xyxy, hwl, xyz, ry`); `nearest_footprint(xyz, hwl, ry) -> tuple[float, float]`; `build_object_table(root: Path, cfg: dict) -> list[dict]` — 1 dòng/vật với keys: `object_id` (`"<sid>_<idx>"`), `sample_id`, `kitti_class`, `truncated`, `occluded`, `bbox_xyxy`, `box_w`, `box_h`, `hwl`, `xyz`, `ry`, `gt_nearest_m`, `gt_lateral_m`, `fx`, `fy`, `cx`, `cy`, `img_w`, `img_h`, `calib_key`, `eval_vehicle: bool`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_kitti_object.py
import math
from geodepth.data.kitti_object import nearest_footprint, read_calib, read_labels

CALIB = """P0: 7.070493e+02 0 6.040814e+02 0 0 7.070493e+02 1.805066e+02 0 0 0 1 0
P1: 7.070493e+02 0 6.040814e+02 -3.797842e+02 0 7.070493e+02 1.805066e+02 0 0 0 1 0
P2: 7.070493e+02 0 6.040814e+02 4.575831e+01 0 7.070493e+02 1.805066e+02 -3.454157e-01 0 0 1 4.981016e-03
P3: 7.070493e+02 0 6.040814e+02 -3.341081e+02 0 7.070493e+02 1.805066e+02 2.330660e+00 0 0 1 3.201153e-03
R0_rect: 1 0 0 0 1 0 0 0 1
Tr_velo_to_cam: 0 -1 0 0 0 0 -1 0 1 0 0 0
Tr_imu_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0
"""

def test_read_calib(tmp_path):
    p = tmp_path / "c.txt"; p.write_text(CALIB)
    c = read_calib(p)
    assert math.isclose(c.fx, 707.0493) and math.isclose(c.cy, 180.5066)
    assert c.P2.shape == (3, 4) and "7.070493e+02" in c.key

def test_read_labels_skips_dontcare(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("Car 0.00 0 -1.58 587.0 173.3 614.1 200.1 1.65 1.67 3.64 -0.65 1.71 46.70 -1.59\n"
                 "DontCare -1 -1 -10 0 0 10 10 -1 -1 -1 -1000 -1000 -1000 -10\n")
    rows = read_labels(p)
    assert len(rows) == 1 and rows[0]["kitti_class"] == "Car"
    assert rows[0]["hwl"] == [1.65, 1.67, 3.64] and rows[0]["xyz"] == [-0.65, 1.71, 46.70]

def test_nearest_footprint_facing_camera():
    # ry = -pi/2: length along z; nearest corner z = 20 - 4/2 = 18
    z, lat = nearest_footprint([0.0, 1.6, 20.0], [1.5, 1.8, 4.0], -math.pi / 2)
    assert math.isclose(z, 18.0, abs_tol=1e-6) and math.isclose(lat, 0.0, abs_tol=1e-6)

def test_nearest_footprint_side_on():
    # ry = 0: length along x, width along z; nearest z = 10 - 1.8/2
    z, _ = nearest_footprint([3.0, 1.6, 10.0], [1.5, 1.8, 4.0], 0.0)
    assert math.isclose(z, 9.1, abs_tol=1e-6)
```

- [ ] **Step 2: Run, verify fail** — `$PY -m pytest tests/test_kitti_object.py -q` → FAIL ImportError.

- [ ] **Step 3: Implement**

```python
# src/geodepth/data/kitti_object.py
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class KittiCalib:
    P2: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    key: str


def read_calib(path: str | Path) -> KittiCalib:
    values: dict[str, list[float]] = {}
    raw: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        name, rest = line.split(":", 1)
        raw.append(rest.strip())
        values[name.strip()] = [float(v) for v in rest.split()]
    p2 = np.asarray(values["P2"], dtype=np.float64).reshape(3, 4)
    return KittiCalib(p2, float(p2[0, 0]), float(p2[1, 1]), float(p2[0, 2]), float(p2[1, 2]), "|".join(raw))


def read_labels(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        f = line.split()
        if not f or f[0] == "DontCare":
            continue
        rows.append({
            "kitti_class": f[0], "truncated": float(f[1]), "occluded": int(float(f[2])), "alpha": float(f[3]),
            "bbox_xyxy": [float(v) for v in f[4:8]], "hwl": [float(v) for v in f[8:11]],
            "xyz": [float(v) for v in f[11:14]], "ry": float(f[14]),
        })
    return rows


def nearest_footprint(xyz, hwl, ry) -> tuple[float, float]:
    """Longitudinal/lateral (vehicle axes: x fwd, y left) of the nearest bottom corner. Port of adas-monocular kitti_nearest_footprint."""
    x, _, z = (float(v) for v in xyz)
    _, width, length = (float(v) for v in hwl)
    c, s = math.cos(ry), math.sin(ry)
    corners = [(z - s * dx + c * dz, -(x + c * dx + s * dz))
               for dx in (length / 2, -length / 2) for dz in (width / 2, -width / 2)]
    nearest = min(k[0] for k in corners)
    tied = [k[1] for k in corners if k[0] - nearest <= 1e-6]
    lo, hi = min(tied), max(tied)
    lateral = 0.0 if lo <= 0.0 <= hi else (lo if abs(lo) < abs(hi) else hi)
    return nearest, lateral


def build_object_table(root: Path, cfg: dict) -> list[dict]:
    sub = cfg["eval_subset"]
    out: list[dict] = []
    label_dir, calib_dir, image_dir = root / "training" / "label_2", root / "training" / "calib", root / "training" / "image_2"
    for label_path in sorted(label_dir.glob("*.txt")):
        sid = label_path.stem
        calib = read_calib(calib_dir / f"{sid}.txt")
        img = cv2.imread(str(image_dir / f"{sid}.png"), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(image_dir / f"{sid}.png")
        h_img, w_img = img.shape[:2]
        for idx, lab in enumerate(read_labels(label_path)):
            x1, y1, x2, y2 = lab["bbox_xyxy"]
            gt, lat = nearest_footprint(lab["xyz"], lab["hwl"], lab["ry"])
            out.append({
                "object_id": f"{sid}_{idx}", "sample_id": sid, **lab,
                "box_w": x2 - x1, "box_h": y2 - y1, "gt_nearest_m": gt, "gt_lateral_m": lat,
                "fx": calib.fx, "fy": calib.fy, "cx": calib.cx, "cy": calib.cy,
                "img_w": w_img, "img_h": h_img, "calib_key": calib.key,
                "eval_vehicle": (lab["kitti_class"] in sub["classes"] and lab["truncated"] <= sub["max_truncation"]
                                 and lab["occluded"] <= sub["max_occlusion"] and gt > 0),
            })
    return out
```
```yaml
# configs/data/kitti_object.yaml
root: ${KITTI_OBJECT_ROOT}
eval_subset: {classes: [Car, Van, Truck], max_truncation: 0.3, max_occlusion: 2}
bins_m: [0, 10, 20, 30, 50, .inf]
split_day: {seed: 17, holdout_fraction: 0.1}
split_paper:
  train_list: ${GEODEPTH_OUTPUTS:-outputs}/splits/paper_train.txt
  val_list: ${GEODEPTH_OUTPUTS:-outputs}/splits/paper_val.txt
# KITTI class -> classifier head (None = no vehicle-type head)
head_for_class: {Car: car, Van: car, Truck: truck}
# KITTI class -> handoff broad_class (size_prior_v1 "classes" key)
broad_class: {Car: car, Van: car, Truck: truck, Pedestrian: person, Person_sitting: person, Cyclist: bicycle, Tram: bus, Misc: car}
```
`scripts/prepare_kitti.py`: argparse `--config configs/data/kitti_object.yaml`; `run = new_run_dir(paths()["outputs"], "objects")`; gọi `build_object_table` + `day_split` + (nếu file tồn tại) `paper_split` (Task 3) → thêm cột `split_day`, `split_paper`, `day_group`; `write_jsonl(run/"objects.jsonl")`; `write_json(run/"summary.json")` với số vật theo split × class × bin; in path run.

- [ ] **Step 4: Run tests** — `$PY -m pytest tests/test_kitti_object.py -q` → `4 passed`

- [ ] **Step 5: Commit** — `git commit -am "feat: KITTI object loader and nearest-footprint GT"` (add new files first).

---

### Task 3: Splits (ngày leak-free + split paper) + kiểm rò rỉ

**Files:**
- Create: `src/geodepth/data/splits.py`; Modify: `scripts/prepare_kitti.py`
- Test: `tests/test_splits.py`

**Interfaces:**
- Consumes: object rows (`sample_id`, `calib_key`) from Task 2.
- Produces: `day_split(rows, *, seed=17, holdout_fraction=0.1) -> dict[str, tuple[str, str]]` map `sample_id -> (split, group)` với split ∈ `{"train","holdout","val","test"}`, group = `g{i}_fx{fx:.2f}` (i theo số frame giảm dần); `paper_split(train_ids: set[str], val_ids: set[str]) -> dict[str, str]` (`"train"|"val"`, id không có trong list → `"unused"`); `read_id_list(path) -> set[str]`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_splits.py
from geodepth.data.splits import day_split, paper_split

def _rows():
    rows = []
    for i in range(100):
        rows.append({"sample_id": f"{i:06d}", "calib_key": "721.5377 a", "fx": 721.5377})
    for i in range(100, 130):
        rows.append({"sample_id": f"{i:06d}", "calib_key": "707.0493 b", "fx": 707.0493})
    for i in range(130, 140):
        rows.append({"sample_id": f"{i:06d}", "calib_key": "718.3351 c", "fx": 718.3351})
    return rows

def test_day_split_groups_by_calib_and_is_deterministic():
    a = day_split(_rows(), seed=17, holdout_fraction=0.1)
    b = day_split(_rows(), seed=17, holdout_fraction=0.1)
    assert a == b
    splits = [v[0] for v in a.values()]
    assert splits.count("holdout") == 10 and splits.count("train") == 90
    assert splits.count("val") == 30 and splits.count("test") == 10
    assert a["000120"][1] == "g1_fx707.05"

def test_day_split_no_calib_shared_across_splits():
    rows = _rows()
    sp = day_split(rows)
    by_key = {}
    for r in rows:
        s = sp[r["sample_id"]][0]
        s = "train" if s in ("train", "holdout") else s
        by_key.setdefault(r["calib_key"], set()).add(s)
    assert all(len(v) == 1 for v in by_key.values())

def test_paper_split_unused_and_disjoint():
    m = paper_split({"000001", "000002"}, {"000003"})
    assert m["000001"] == "train" and m["000003"] == "val" and m.get("000009", "unused") == "unused"
```

- [ ] **Step 2: Run, verify fail** → ImportError.

- [ ] **Step 3: Implement**

```python
# src/geodepth/data/splits.py
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path


def day_split(rows, *, seed: int = 17, holdout_fraction: float = 0.1) -> dict[str, tuple[str, str]]:
    frame_key: dict[str, tuple[str, float]] = {}
    for r in rows:
        frame_key.setdefault(r["sample_id"], (r["calib_key"], float(r["fx"])))
    sizes = Counter(k for k, _ in frame_key.values())
    ordered = sorted(sizes, key=lambda k: (-sizes[k], k))
    fx_of = {k: fx for k, fx in frame_key.values()}
    group = {k: f"g{i}_fx{fx_of[k]:.2f}" for i, k in enumerate(ordered)}
    train_ids = sorted(s for s, (k, _) in frame_key.items() if k == ordered[0])
    holdout = set(random.Random(seed).sample(train_ids, k=int(len(train_ids) * holdout_fraction)))
    out = {}
    for sid, (k, _) in frame_key.items():
        if k == ordered[0]:
            split = "holdout" if sid in holdout else "train"
        elif len(ordered) > 1 and k == ordered[1]:
            split = "val"
        else:
            split = "test"
        out[sid] = (split, group[k])
    return out


def read_id_list(path: str | Path) -> set[str]:
    return {line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()}


def paper_split(train_ids: set[str], val_ids: set[str]) -> dict[str, str]:
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(f"paper split overlaps on {len(overlap)} ids")
    return {**{s: "train" for s in train_ids}, **{s: "val" for s in val_ids}}
```
Note: `holdout` count = `int(90... )`: với 100 frame g0 → 10 holdout, 90 train (test khớp).

- [ ] **Step 4: Tải file split paper (CẦN USER DUYỆT)**

Hỏi user trước: "Tải `train.txt` (3712 id) + `val.txt` (3769 id) của split Chen et al. 3DOP từ `https://raw.githubusercontent.com/traveller59/second.pytorch/master/second/data/ImageSets/{train,val}.txt` (~30 KB mỗi file) về `outputs/splits/paper_{train,val}.txt`?" Sau khi duyệt:
```bash
mkdir -p $GD/outputs/splits
curl -fsSL -o $GD/outputs/splits/paper_train.txt https://raw.githubusercontent.com/traveller59/second.pytorch/master/second/data/ImageSets/train.txt
curl -fsSL -o $GD/outputs/splits/paper_val.txt https://raw.githubusercontent.com/traveller59/second.pytorch/master/second/data/ImageSets/val.txt
wc -l $GD/outputs/splits/paper_*.txt
```
Expected: 3712 và 3769 dòng. Nếu user không duyệt → P-paper bỏ, ghi rõ trong report.

- [ ] **Step 5: Wire vào prepare_kitti + chạy thật**

Trong `scripts/prepare_kitti.py` sau khi build bảng: `sp = day_split(rows, **cfg["split_day"])`; gán `r["split_day"], r["day_group"] = sp[r["sample_id"]]`; nếu 2 file list tồn tại → `pm = paper_split(read_id_list(...), read_id_list(...))`, `r["split_paper"] = pm.get(r["sample_id"], "unused")`, else `"unavailable"`. Assert leak: không calib_key nào xuất hiện ở cả {train,holdout} và {val,test}.
```bash
cd $GD && $PY scripts/prepare_kitti.py --config configs/data/kitti_object.yaml
```
Expected: in `outputs/<stamp>_objects/`; `summary.json` có 4 nhóm calib, val group `g1_fx707.05`, số vật eval_vehicle theo split. Ghi path run vào `configs/runs.yaml` (key `objects_run`) — file này là nơi duy nhất các script sau đọc run đầu vào.

- [ ] **Step 6: Tests pass + commit** — `$PY -m pytest tests -q` → all pass; `git add -A && git commit -m "feat: day and paper splits with leak checks"`.

---

### Task 4: Metrics + paired bootstrap + bảng

**Files:** Create `src/geodepth/eval/__init__.py`, `eval/metrics.py`, `eval/bootstrap.py`, `eval/report_tables.py`; Test `tests/test_metrics.py`

**Interfaces:**
- Produces: `distance_metrics(pred, gt) -> dict` keys `n, coverage, abs_rel, mae, rmse, delta1, p90_abs_err` (pred NaN = không trả lời; metric tính trên phần trả lời; coverage = n_answered/n_total); `binned_metrics(pred, gt, bins) -> dict[str, dict]` (key `"0-10"`, …, `">50"`); `paired_bootstrap(err_a, err_b, *, n_resamples=10000, seed=17) -> dict` (`delta`, `ci_low`, `ci_high`, `better: bool` = ci_high < 0) trên mean(err_a − err_b); `markdown_table(rows: list[dict], columns: list[str]) -> str`.

- [ ] **Step 1: Failing tests**

```python
# tests/test_metrics.py
import math
import numpy as np
from geodepth.eval.metrics import distance_metrics, binned_metrics
from geodepth.eval.bootstrap import paired_bootstrap

def test_distance_metrics_known_values():
    gt = np.array([10.0, 20.0, 40.0, 5.0])
    pred = np.array([11.0, 18.0, np.nan, 5.0])
    m = distance_metrics(pred, gt)
    assert m["n"] == 3 and math.isclose(m["coverage"], 0.75)
    assert math.isclose(m["abs_rel"], (0.1 + 0.1 + 0.0) / 3)
    assert math.isclose(m["mae"], 1.0)
    assert math.isclose(m["rmse"], math.sqrt((1 + 4 + 0) / 3))
    assert m["delta1"] == 1.0

def test_binned_metrics_keys():
    b = binned_metrics(np.array([5.0, 55.0]), np.array([5.0, 60.0]), [0, 10, 20, 30, 50, math.inf])
    assert set(b) == {"0-10", "10-20", "20-30", "30-50", ">50"}
    assert b["10-20"]["n"] == 0 and b[">50"]["n"] == 1

def test_paired_bootstrap_detects_improvement():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 0.1, 500)
    b = a + 0.05
    r = paired_bootstrap(a, b, n_resamples=2000, seed=17)
    assert r["better"] and r["ci_high"] < 0 and math.isclose(r["delta"], -0.05, abs_tol=1e-9)
```

- [ ] **Step 2: Run, fail** → ImportError.

- [ ] **Step 3: Implement**

```python
# src/geodepth/eval/metrics.py
from __future__ import annotations

import math
import numpy as np


def distance_metrics(pred, gt) -> dict:
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    total = int(gt.size)
    ok = np.isfinite(pred) & (pred > 0) & np.isfinite(gt) & (gt > 0)
    n = int(ok.sum())
    if n == 0:
        return {"n": 0, "coverage": 0.0 if total else math.nan, "abs_rel": math.nan, "mae": math.nan,
                "rmse": math.nan, "delta1": math.nan, "p90_abs_err": math.nan}
    p, g = pred[ok], gt[ok]
    err = np.abs(p - g)
    ratio = np.maximum(p / g, g / p)
    return {"n": n, "coverage": n / total, "abs_rel": float(np.mean(err / g)), "mae": float(np.mean(err)),
            "rmse": float(np.sqrt(np.mean(err**2))), "delta1": float(np.mean(ratio < 1.25)),
            "p90_abs_err": float(np.percentile(err, 90))}


def bin_label(lo: float, hi: float) -> str:
    return f">{lo:g}" if math.isinf(hi) else f"{lo:g}-{hi:g}"


def binned_metrics(pred, gt, bins) -> dict[str, dict]:
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (gt >= lo) & (gt < hi)
        out[bin_label(float(lo), float(hi))] = distance_metrics(pred[m], gt[m])
    return out
```
```python
# src/geodepth/eval/bootstrap.py
from __future__ import annotations

import numpy as np


def paired_bootstrap(err_a, err_b, *, n_resamples: int = 10_000, seed: int = 17) -> dict:
    a, b = np.asarray(err_a, float), np.asarray(err_b, float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired errors must be non-empty and the same shape")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_resamples, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"delta": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "better": bool(hi < 0), "n": int(d.size)}
```
```python
# src/geodepth/eval/report_tables.py
from __future__ import annotations


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 1 else f"{v:.3f}"
    return str(v)


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    head = "| " + " | ".join(columns) + " |\n|" + "---|" * len(columns) + "\n"
    return head + "".join("| " + " | ".join(_fmt(r.get(c, "")) for c in columns) + " |\n" for r in rows)
```
Memory note (scale): bootstrap index matrix = n_resamples × n (10,000 × ~3,000 int64 ≈ 240 MB) — nếu n > 5,000 thì loop theo chunk 1,000 resample (thêm trong implement: `for start in range(0, n_resamples, 1000)`).

- [ ] **Step 4: Pass** — `$PY -m pytest tests/test_metrics.py -q` → `3 passed`
- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: distance metrics, binned metrics, paired bootstrap"`

---

### Task 5: Vehicle-type classifier wrapper + phân loại crop KITTI

**Files:** Create `src/geodepth/perception/__init__.py`, `perception/vehicle_type.py`, `scripts/classify_crops.py`; Test `tests/test_vehicle_type.py`

**Interfaces:**
- Consumes: object rows (Task 2/3), `head_for_class` config.
- Produces: `HEADS = {"car": ["low","minibus_van","pickup","tall"], "truck": ["articulated_truck","pickup","single_unit_truck","work_van"]}`; `RUNTIME_LABEL_MAP = {"articulated_truck": "heavy_truck", "single_unit_truck": "heavy_truck"}`; `class VehicleTypeClassifier(weights: dict[str, Path], device: str = "cuda:0", min_box_height_px: float = 48)` với `classify(image_bgr: np.ndarray, boxes: list[list[float]], heads: list[str | None]) -> list[dict[str, float] | None]` (None khi head None hoặc box_h < min); `crop_box(image, box, pad_frac=0.0) -> np.ndarray` (clip mép ảnh, trả mảng rỗng khi box ngoài ảnh). Script ghi `type_probs.jsonl`: `{"object_id", "head", "probs": {label: p} | null}`.

- [ ] **Step 1: Failing tests (không cần GPU — classifier giả)**

```python
# tests/test_vehicle_type.py
import numpy as np
from geodepth.perception.vehicle_type import VehicleTypeClassifier, crop_box, HEADS

class _FakeProbs:
    def __init__(self, v): self.data = v
class _FakeResult:
    def __init__(self, v): self.probs = _FakeProbs(v)
class _FakeModel:
    def __init__(self, n): self.n = n; self.calls = 0
    def __call__(self, crops, **kw):
        self.calls += 1
        return [_FakeResult(np.eye(self.n)[0]) for _ in crops]

def _clf():
    c = VehicleTypeClassifier.__new__(VehicleTypeClassifier)
    c.min_box_height_px = 48
    c.models = {"car": _FakeModel(4), "truck": _FakeModel(4)}
    return c

def test_small_box_and_no_head_return_none():
    img = np.zeros((375, 1242, 3), np.uint8)
    out = _clf().classify(img, [[0, 0, 50, 30], [0, 0, 100, 100], [10, 10, 80, 120]], ["car", None, "truck"])
    assert out[0] is None and out[1] is None
    assert set(out[2]) == set(HEADS["truck"]) and abs(sum(out[2].values()) - 1) < 1e-6

def test_crop_clips_to_image():
    img = np.zeros((100, 200, 3), np.uint8)
    assert crop_box(img, [-10, -10, 50, 60]).shape == (60, 50, 3)
    assert crop_box(img, [300, 300, 400, 400]).size == 0
```

- [ ] **Step 2: Run, fail.**

- [ ] **Step 3: Implement**

```python
# src/geodepth/perception/vehicle_type.py
from __future__ import annotations

from pathlib import Path

import numpy as np

HEADS = {
    "car": ["low", "minibus_van", "pickup", "tall"],
    "truck": ["articulated_truck", "pickup", "single_unit_truck", "work_van"],
}
RUNTIME_LABEL_MAP = {"articulated_truck": "heavy_truck", "single_unit_truck": "heavy_truck"}


def crop_box(image: np.ndarray, box, pad_frac: float = 0.0) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    px, py = (x2 - x1) * pad_frac, (y2 - y1) * pad_frac
    xa, ya = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
    xb, yb = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
    if xb <= xa or yb <= ya:
        return image[0:0, 0:0]
    return image[ya:yb, xa:xb]


class VehicleTypeClassifier:
    def __init__(self, weights: dict[str, Path], device: str = "cuda:0", min_box_height_px: float = 48) -> None:
        from ultralytics import YOLO
        self.models = {head: YOLO(str(path)) for head, path in weights.items()}
        self.device = device
        self.min_box_height_px = min_box_height_px

    def classify(self, image_bgr: np.ndarray, boxes, heads) -> list[dict[str, float] | None]:
        out: list[dict[str, float] | None] = [None] * len(boxes)
        for head, labels in HEADS.items():
            idx = [i for i, (b, hd) in enumerate(zip(boxes, heads))
                   if hd == head and (b[3] - b[1]) >= self.min_box_height_px]
            crops = [crop_box(image_bgr, boxes[i]) for i in idx]
            keep = [(i, c) for i, c in zip(idx, crops) if c.size]
            if not keep:
                continue
            results = self.models[head]([c for _, c in keep], verbose=False, device=getattr(self, "device", "cpu"))
            for (i, _), res in zip(keep, results):
                p = np.asarray(getattr(res.probs.data, "cpu", lambda: res.probs.data)(), dtype=float).ravel()
                p = p / p.sum()
                out[i] = {lab: float(v) for lab, v in zip(labels, p)}
        return out
```
Lưu ý khi implement: kiểm thứ tự class của model (`self.models[head].names`) khớp `HEADS[head]`; nếu khác → raise lúc init (thêm assert `list(model.names.values()) == HEADS[head]`, bỏ qua với fake model).

`scripts/classify_crops.py`: đọc `objects.jsonl` (run trong `configs/runs.yaml`), group theo `sample_id`, `cv2.imread` ảnh, `head = cfg["head_for_class"].get(kitti_class)`, gọi `classify` → ghi `type_probs.jsonl` vào **cùng run dir mới** `new_run_dir(outputs, "type_probs")`; weights `{"car": $HANDOFF_MODELS/yolo11s-cls-car_best.pt, "truck": .../yolo11s-cls-truck_best.pt}`; summary: số vật được classify / null theo class, phân bố argmax theo split.

- [ ] **Step 4: Tests pass, chạy thật**

```bash
$PY -m pytest tests/test_vehicle_type.py -q
$PY scripts/classify_crops.py --config configs/data/kitti_object.yaml
```
Expected: `2 passed`; summary in tỉ lệ coverage (vật Car h≥48 px) và phân bố label. Ghi run vào `configs/runs.yaml` (`type_probs_run`).

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: vehicle-type classifier wrapper and KITTI crop classification"`

---

### Task 6: Method registry + size prior G1 (class) và A (type-aware)

**Files:** Create `src/geodepth/depth/__init__.py`, `depth/base.py`, `depth/size_prior.py`, `configs/method/g1_class_prior.yaml`, `configs/method/a_type_prior.yaml`, `scripts/fit_priors.py`; Test `tests/test_size_prior.py`

**Interfaces:**
- Produces:
  - `depth.base`: `class DistanceMethod(Protocol)`: `name: str`; `fit(rows: list[dict]) -> None`; `predict(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]` (Z, σ; NaN = abstain); `state() -> dict`; `REGISTRY: dict[str, type]`; decorator `register(name)`; `build_method(cfg: dict) -> DistanceMethod` (cfg có `method:` + params).
  - `depth.size_prior`: `fit_priors(rows, key_fn, *, min_count=20) -> dict[str, dict]` (mỗi key: `height_m, width_m, length_m, sigma_m` (= std chiều cao), `n`); `ClassSizePrior` (`@register("g1_class_prior")`, key = `broad_class` của KITTI class); `TypeAwareSizePrior` (`@register("a_type_prior")`, params `soft: bool = True`, `min_box_height_px = 48`, `bbox_sigma_px = 2.0`), key prior = `"{head}:{argmax_label}"` fit theo **nhãn dự đoán** trên train; `expected_height(probs, priors, head) -> tuple[float, float]` (mean, mixture std).
  - Rows cần thêm cột `type_probs` (dict | None) và `head` (merge từ Task 5 trong loader `geodepth.data.table.load_table()` — xem Step 3).

- [ ] **Step 1: Failing tests**

```python
# tests/test_size_prior.py
import math
import numpy as np
from geodepth.depth.size_prior import ClassSizePrior, TypeAwareSizePrior, expected_height, fit_priors

def _row(cls="Car", h3d=1.5, box_h=60.0, probs=None, head="car", fy=700.0, split="train"):
    return {"kitti_class": cls, "broad_class": {"Car": "car", "Truck": "truck", "Pedestrian": "person"}[cls],
            "hwl": [h3d, 1.7, 4.0], "box_h": box_h, "box_w": box_h * 1.5, "fy": fy, "fx": fy,
            "type_probs": probs, "head": head, "split_day": split, "truncated": 0.0}

def test_fit_priors_mean_std():
    rows = [_row(h3d=h) for h in (1.4, 1.5, 1.6)]
    p = fit_priors(rows, lambda r: r["broad_class"], min_count=1)
    assert math.isclose(p["car"]["height_m"], 1.5) and math.isclose(p["car"]["sigma_m"], np.std([1.4, 1.5, 1.6], ddof=1))

def test_expected_height_mixture():
    pri = {"car:low": {"height_m": 1.45, "sigma_m": 0.05}, "car:tall": {"height_m": 1.75, "sigma_m": 0.05}}
    mu, sd = expected_height({"low": 0.5, "tall": 0.5}, pri, "car")
    assert math.isclose(mu, 1.6) and math.isclose(sd, math.sqrt(0.05**2 + 0.15**2))

def test_type_prior_beats_class_prior_on_bimodal_heights():
    rows = []
    for _ in range(50):
        rows.append(_row(h3d=1.45, box_h=700 * 1.45 / 20, probs={"low": .9, "minibus_van": 0, "pickup": 0, "tall": .1}))
        rows.append(_row(h3d=1.80, box_h=700 * 1.80 / 20, probs={"low": .1, "minibus_van": 0, "pickup": 0, "tall": .9}))
    for r in rows:
        r["gt_nearest_m"] = 20.0
    g1, a = ClassSizePrior(), TypeAwareSizePrior(min_count=1)
    g1.fit(rows); a.fit(rows)
    zg, _ = g1.predict(rows); za, _ = a.predict(rows)
    assert np.mean(np.abs(za - 20) / 20) < 0.5 * np.mean(np.abs(zg - 20) / 20)

def test_fallbacks_small_box_no_probs_person():
    rows = [_row(h3d=1.5) for _ in range(30)] + [_row("Pedestrian", 1.7, head=None) for _ in range(30)]
    a = TypeAwareSizePrior(min_count=1); a.fit(rows)
    test = [_row(box_h=30.0, probs={"low": 1, "minibus_van": 0, "pickup": 0, "tall": 0}),
            _row(probs=None), _row("Pedestrian", 1.7, head=None)]
    z, s = a.predict(test)
    assert np.all(np.isfinite(z)) and np.all(s > 0)
    assert a.last_prior_keys == ["classes.car", "classes.car", "classes.person"]
```

- [ ] **Step 2: Run, fail.**

- [ ] **Step 3: Implement**

```python
# src/geodepth/depth/base.py
from __future__ import annotations

from typing import Protocol

import numpy as np

REGISTRY: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return deco


class DistanceMethod(Protocol):
    name: str
    def fit(self, rows: list[dict]) -> None: ...
    def predict(self, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]: ...
    def state(self) -> dict: ...


def build_method(cfg: dict):
    params = {k: v for k, v in cfg.items() if k != "method"}
    return REGISTRY[cfg["method"]](**params)
```
```python
# src/geodepth/depth/size_prior.py
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .base import register

TRAIN_SPLITS = ("train",)


def fit_priors(rows, key_fn, *, min_count: int = 20) -> dict[str, dict]:
    groups: dict[str, list[list[float]]] = defaultdict(list)
    for r in rows:
        k = key_fn(r)
        if k is not None:
            groups[k].append(r["hwl"])
    out = {}
    for k, dims in groups.items():
        if len(dims) < min_count:
            continue
        a = np.asarray(dims, float)
        out[k] = {"height_m": float(a[:, 0].mean()), "width_m": float(a[:, 1].mean()), "length_m": float(a[:, 2].mean()),
                  "sigma_m": float(a[:, 0].std(ddof=1)) if len(a) > 1 else 0.1, "n": int(len(a))}
    return out


def expected_height(probs: dict[str, float], priors: dict[str, dict], head: str) -> tuple[float, float]:
    items = [(p, priors[f"{head}:{lab}"]) for lab, p in probs.items() if f"{head}:{lab}" in priors and p > 0]
    w = sum(p for p, _ in items)
    if w <= 0:
        raise KeyError("no prior for any probable label")
    mu = sum(p * q["height_m"] for p, q in items) / w
    second = sum(p * (q["sigma_m"] ** 2 + q["height_m"] ** 2) for p, q in items) / w
    return mu, math.sqrt(max(second - mu * mu, 1e-12))


def _z_sigma(fy, h_m, sd_m, box_h, bbox_sigma_px):
    z = fy * h_m / box_h
    return z, z * math.sqrt((sd_m / h_m) ** 2 + (bbox_sigma_px / box_h) ** 2)


def _train(rows):
    return [r for r in rows if r.get("split_day") in TRAIN_SPLITS]


@register("g1_class_prior")
class ClassSizePrior:
    def __init__(self, bbox_sigma_px: float = 2.0, min_count: int = 20) -> None:
        self.bbox_sigma_px, self.min_count, self.priors = bbox_sigma_px, min_count, {}

    def fit(self, rows):
        self.priors = fit_priors(_train(rows), lambda r: r["broad_class"], min_count=self.min_count)

    def predict(self, rows):
        z, s = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        for i, r in enumerate(rows):
            p = self.priors.get(r["broad_class"])
            if p and r["box_h"] > 0:
                z[i], s[i] = _z_sigma(r["fy"], p["height_m"], p["sigma_m"], r["box_h"], self.bbox_sigma_px)
        return z, s

    def state(self):
        return {"priors": self.priors}


@register("a_type_prior")
class TypeAwareSizePrior(ClassSizePrior):
    def __init__(self, soft: bool = True, min_box_height_px: float = 48, bbox_sigma_px: float = 2.0, min_count: int = 20) -> None:
        super().__init__(bbox_sigma_px, min_count)
        self.soft, self.min_box_height_px = soft, min_box_height_px
        self.type_priors: dict[str, dict] = {}
        self.last_prior_keys: list[str] = []

    @staticmethod
    def _argmax_key(r):
        if not r.get("type_probs") or not r.get("head"):
            return None
        lab = max(r["type_probs"], key=r["type_probs"].get)
        return f"{r['head']}:{lab}"

    def fit(self, rows):
        super().fit(rows)
        self.type_priors = fit_priors(_train(rows), self._argmax_key, min_count=self.min_count)

    def _height(self, r):
        probs, head = r.get("type_probs"), r.get("head")
        if probs and head and r["box_h"] >= self.min_box_height_px:
            try:
                if self.soft:
                    mu, sd = expected_height(probs, self.type_priors, head)
                    return mu, sd, f"vehicle_types.{head}:soft"
                key = self._argmax_key(r)
                if key in self.type_priors:
                    q = self.type_priors[key]
                    return q["height_m"], q["sigma_m"], f"vehicle_types.{key}"
            except KeyError:
                pass
        q = self.priors.get(r["broad_class"])
        return (q["height_m"], q["sigma_m"], f"classes.{r['broad_class']}") if q else (None, None, "none")

    def predict(self, rows):
        z, s = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        self.last_prior_keys = []
        for i, r in enumerate(rows):
            h, sd, key = self._height(r)
            self.last_prior_keys.append(key)
            if h and r["box_h"] > 0:
                z[i], s[i] = _z_sigma(r["fy"], h, sd, r["box_h"], self.bbox_sigma_px)
        return z, s

    def state(self):
        return {"priors": self.priors, "type_priors": self.type_priors, "soft": self.soft}
```
Note: test `test_fallbacks_small_box_no_probs_person` expects `"classes.person"` — `broad_class` của Pedestrian là `person` ✔. Test 1 ở `test_type_prior...` dùng `split_day="train"` cho fit; predict trên cùng rows (đủ cho unit test).

Thêm `src/geodepth/data/table.py`: `load_table(runs_cfg) -> list[dict]` — đọc `objects.jsonl` + `type_probs.jsonl` (join theo `object_id`), thêm `broad_class` (từ config map) và `head`; dùng chung cho mọi script.

`configs/method/g1_class_prior.yaml`: `method: g1_class_prior`; `a_type_prior.yaml`: `method: a_type_prior\nsoft: true\nmin_box_height_px: 48`; thêm `a_type_prior_hard.yaml` (`soft: false`) cho ablation.

`scripts/fit_priors.py`: fit G1 + A trên train → ghi `priors.json` (run dir mới) — dùng cho Task 12 (`size_prior_v1.json`) và report.

- [ ] **Step 4: Pass** — `$PY -m pytest tests/test_size_prior.py -q` → `4 passed`
- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: method registry, class and type-aware size priors"`

---

### Task 7: Evaluator dùng chung (P-day / P-paper) + vòng chọn trên val

**Files:** Create `scripts/evaluate.py`, `configs/eval/p_day.yaml`, `configs/eval/p_paper.yaml`; Test `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `load_table`, `build_method`, metrics, bootstrap.
- Produces: `evaluate(rows, methods: list[dict], *, split_field: str, fit_splits, eval_split: str, bins, baseline: str, primary: str = "abs_rel") -> dict` (trong `scripts/evaluate.py`, import được từ test qua `geodepth.eval.runner.evaluate` — đặt logic ở `src/geodepth/eval/runner.py`, script chỉ là CLI). Output dict: `{"common_n", "methods": {name: {"overall": metrics, "bins": {...}, "by_class": {...}}}, "paired_vs_baseline": {name: bootstrap dict}}`. Common set = hàng mà **mọi** method trả lời.
- CLI: `--eval-config configs/eval/p_day.yaml --split val|test`; với `test` → kiểm/ghi `outputs/TEST_OPENED.json` (nếu đã tồn tại cho cùng config sha → từ chối trừ khi `--confirm-reopen`).

- [ ] **Step 1: Failing test**

```python
# tests/test_evaluate.py
import numpy as np
from geodepth.eval.runner import evaluate
from geodepth.depth.base import register

@register("const_test")
class _Const:
    def __init__(self, value: float = 10.0): self.value = value
    def fit(self, rows): pass
    def predict(self, rows):
        z = np.array([np.nan if r.get("skip") else self.value for r in rows]); return z, np.ones(len(rows))
    def state(self): return {}

def test_common_set_and_paired():
    rows = [{"object_id": str(i), "gt_nearest_m": 10.0, "split_day": "val", "broad_class": "car",
             "kitti_class": "Car", "eval_vehicle": True, "skip": i == 0} for i in range(20)]
    res = evaluate(rows, [{"method": "const_test", "value": 10.0, "label": "good"},
                          {"method": "const_test", "value": 12.0, "label": "bad"}],
                   split_field="split_day", fit_splits=("train",), eval_split="val",
                   bins=[0, 10, 20, float("inf")], baseline="bad")
    assert res["common_n"] == 19
    assert res["methods"]["good"]["overall"]["abs_rel"] == 0.0
    assert res["paired_vs_baseline"]["good"]["better"] is True
```

- [ ] **Step 2: Run, fail.**

- [ ] **Step 3: Implement `src/geodepth/eval/runner.py`**

```python
from __future__ import annotations

from collections import defaultdict

import numpy as np

from geodepth.depth.base import build_method
from .bootstrap import paired_bootstrap
from .metrics import binned_metrics, distance_metrics


def evaluate(rows, methods, *, split_field, fit_splits, eval_split, bins, baseline, primary="abs_rel"):
    fit_rows = [r for r in rows if r.get(split_field) in fit_splits]
    ev = [r for r in rows if r.get(split_field) == eval_split and r.get("eval_vehicle")]
    gt = np.array([r["gt_nearest_m"] for r in ev], float)
    preds = {}
    for cfg in methods:
        m = build_method({k: v for k, v in cfg.items() if k != "label"})
        m.fit(fit_rows)
        preds[cfg.get("label", cfg["method"])] = m.predict(ev)[0]
    answered = np.all([np.isfinite(p) for p in preds.values()], axis=0)
    out = {"common_n": int(answered.sum()), "n_eval_rows": len(ev), "methods": {}, "paired_vs_baseline": {}}
    classes = np.array([r["kitti_class"] for r in ev])
    for name, p in preds.items():
        pc, gc = p[answered], gt[answered]
        by_class = {c: distance_metrics(pc[classes[answered] == c], gc[classes[answered] == c]) for c in sorted(set(classes))}
        out["methods"][name] = {"overall": distance_metrics(pc, gc), "own_coverage": distance_metrics(p, gt)["coverage"],
                                "bins": binned_metrics(pc, gc, bins), "by_class": by_class}
    def err(p):
        return np.abs(p[answered] - gt[answered]) / gt[answered] if primary == "abs_rel" else np.abs(p[answered] - gt[answered])
    for name, p in preds.items():
        if name != baseline:
            out["paired_vs_baseline"][name] = paired_bootstrap(err(p), err(preds[baseline]))
    out["_predictions"] = {name: p.tolist() for name, p in preds.items()}
    out["_object_ids"] = [r["object_id"] for r in ev]
    return out
```
`fit_splits` for P-day = `("train",)` (holdout dùng cho early stop của model học, Task 8); P-paper: `split_field="split_paper"`, fit `("train",)`, eval `"val"`, chỉ `kitti_class == "Car"` (config `class_filter: [Car]`) — thêm tham số `class_filter: list[str] | None = None` lọc `ev`.

`configs/eval/p_day.yaml`:
```yaml
split_field: split_day
fit_splits: [train]
bins: [0, 10, 20, 30, 50, .inf]
baseline: g1_class_prior
primary: abs_rel
methods:
  - {method: g1_class_prior, label: g1_class_prior}
  - {method: a_type_prior, soft: false, label: a_type_prior_hard}
  - {method: a_type_prior, soft: true, label: a_type_prior}
```
(Task 8/9 sẽ thêm DisNet, DAv2, B, C vào danh sách này.)

`scripts/evaluate.py`: load table, chạy `evaluate`, ghi `results.json` (bỏ `_predictions` ra file riêng `predictions.jsonl`) + `tables.md` (overall, bins, by_class, paired) vào `new_run_dir(outputs, f"eval_{name}_{split}")`.

- [ ] **Step 4: Pass + chạy val**

```bash
$PY -m pytest tests -q
$PY scripts/evaluate.py --eval-config configs/eval/p_day.yaml --split val
```
Expected: tests pass; `tables.md` có 3 method. **Checkpoint nghiên cứu:** ghi kết quả val (AbsRel A vs G1) vào `reports/logs/research_log.md` (ngày, run path, số).

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: shared evaluator with common set and paired bootstrap"`

---

### Task 8: Baseline DisNet + dense depth DAv2 median-in-box

**Files:** Create `src/geodepth/depth/disnet.py`, `src/geodepth/depth/dense.py`, `scripts/cache_dense_depth.py`, `configs/method/disnet.yaml`, `configs/method/dav2.yaml`; Test `tests/test_disnet.py`, `tests/test_dense.py`

**Interfaces:**
- Produces: `disnet_features(row, class_dims: dict) -> np.ndarray` (6 feature: `img_h/box_h, img_w/box_w, img_diag/box_diag` (= 1/B chuẩn hoá theo DisNet, Haseeb et al. 2018), và `h, w, l` trung bình class); `@register("disnet") class DisNet(hidden=(100,100,100), epochs=300, lr=1e-3, seed=17, device="cpu")` train MSE trên `log(gt)` với early-stop trên `split_day=="holdout"`; `@register("dav2_box_median") class DenseBoxMedian(cache_run: str, core_frac: float = 0.5)` đọc depth đã cache `<cache_run>/<sample_id>.npy` (float16, mét, độ phân giải model) và `meta.json` (`input_wh`) → scale box → median trong lõi box (`core_frac` = tỉ lệ cạnh lõi quanh tâm). `box_depth_median(depth, box_xyxy, image_wh, core_frac) -> float` (pure function, testable).

- [ ] **Step 1: Failing tests**

```python
# tests/test_dense.py
import numpy as np
from geodepth.depth.dense import box_depth_median

def test_box_scaled_to_depth_resolution():
    depth = np.full((100, 200), 50.0, np.float32)
    depth[25:50, 50:100] = 10.0        # object occupies image box [500,250,1000,500] in a 2000x1000 image
    v = box_depth_median(depth, [500, 250, 1000, 500], image_wh=(2000, 1000), core_frac=0.5)
    assert v == 10.0

def test_box_outside_returns_nan():
    depth = np.ones((10, 10), np.float32)
    assert np.isnan(box_depth_median(depth, [50, 50, 60, 60], image_wh=(10, 10), core_frac=1.0))
```
```python
# tests/test_disnet.py
import numpy as np
from geodepth.depth.disnet import DisNet, disnet_features

def _rows(n, split):
    rng = np.random.default_rng(1 if split == "train" else 2)
    out = []
    for _ in range(n):
        z = rng.uniform(5, 60); h = 700 * 1.5 / z
        out.append({"box_h": h, "box_w": 1.6 * h, "img_w": 1242, "img_h": 375, "fy": 700.0, "fx": 700.0,
                    "broad_class": "car", "hwl": [1.5, 1.6, 4.0], "gt_nearest_m": z, "split_day": split})
    return out

def test_features_shape():
    f = disnet_features(_rows(1, "train")[0], {"car": [1.5, 1.6, 4.0]})
    assert f.shape == (6,)

def test_disnet_learns_inverse_height():
    tr = _rows(400, "train") + _rows(50, "holdout")
    m = DisNet(epochs=200, seed=17); m.fit(tr)
    te = _rows(50, "val")
    z, _ = m.predict(te)
    gt = np.array([r["gt_nearest_m"] for r in te])
    assert np.mean(np.abs(z - gt) / gt) < 0.1
```

- [ ] **Step 2: Run, fail.**

- [ ] **Step 3: Implement**

```python
# src/geodepth/depth/dense.py
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .base import register


def box_depth_median(depth: np.ndarray, box_xyxy, image_wh, core_frac: float) -> float:
    dh, dw = depth.shape[:2]
    sx, sy = dw / float(image_wh[0]), dh / float(image_wh[1])
    x1, y1, x2, y2 = box_xyxy
    cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * core_frac / 2, (y2 - y1) * core_frac / 2
    xa, xb = int(np.floor((cx - hw) * sx)), int(np.ceil((cx + hw) * sx))
    ya, yb = int(np.floor((cy - hh) * sy)), int(np.ceil((cy + hh) * sy))
    xa, ya, xb, yb = max(xa, 0), max(ya, 0), min(xb, dw), min(yb, dh)
    if xb <= xa or yb <= ya:
        return float("nan")
    patch = depth[ya:yb, xa:xb].astype(np.float64)
    patch = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(patch)) if patch.size else float("nan")


@register("dav2_box_median")
class DenseBoxMedian:
    def __init__(self, cache_run: str, core_frac: float = 0.5, rel_sigma: float = 0.2) -> None:
        self.cache = Path(cache_run)
        self.core_frac, self.rel_sigma = core_frac, rel_sigma

    def fit(self, rows):
        pass

    def predict(self, rows):
        z = np.full(len(rows), np.nan)
        cache: dict[str, np.ndarray] = {}
        for i, r in enumerate(rows):
            sid = r["sample_id"]
            if sid not in cache:
                p = self.cache / f"{sid}.npy"
                cache = {sid: np.load(p)} if p.exists() else {sid: None}
            d = cache[sid]
            if d is not None:
                z[i] = box_depth_median(d, r["bbox_xyxy"], (r["img_w"], r["img_h"]), self.core_frac)
        return z, z * self.rel_sigma

    def state(self):
        return {"cache": str(self.cache), "core_frac": self.core_frac}
```
Note: `predict` giữ đúng 1 depth map trong RAM (rows phải sort theo `sample_id` — runner đã giữ thứ tự file → chấp nhận; nếu không sort thì vẫn đúng nhưng đọc lại nhiều lần).

```python
# src/geodepth/depth/disnet.py
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .base import register
from .size_prior import fit_priors


def disnet_features(row, class_dims: dict) -> np.ndarray:
    bh, bw = max(row["box_h"], 1.0), max(row["box_w"], 1.0)
    h, w, l = class_dims.get(row["broad_class"], (1.5, 1.6, 4.0))
    return np.array([row["img_h"] / bh, row["img_w"] / bw, math.hypot(row["img_w"], row["img_h"]) / math.hypot(bw, bh), h, w, l], float)


def _mlp(n_in, hidden):
    layers, d = [], n_in
    for hdim in hidden:
        layers += [nn.Linear(d, hdim), nn.SELU()]
        d = hdim
    return nn.Sequential(*layers, nn.Linear(d, 1))


@register("disnet")
class DisNet:
    def __init__(self, hidden=(100, 100, 100), epochs: int = 300, lr: float = 1e-3, seed: int = 17, batch: int = 256,
                 patience: int = 30, rel_sigma: float = 0.1) -> None:
        self.hidden, self.epochs, self.lr, self.seed, self.batch, self.patience, self.rel_sigma = tuple(hidden), epochs, lr, seed, batch, patience, rel_sigma

    def _xy(self, rows):
        x = np.stack([disnet_features(r, self.dims) for r in rows])
        y = np.log([r["gt_nearest_m"] for r in rows]) if rows and "gt_nearest_m" in rows[0] else None
        return x, y

    def fit(self, rows):
        torch.manual_seed(self.seed)
        tr = [r for r in rows if r.get("split_day") == "train"]
        ho = [r for r in rows if r.get("split_day") == "holdout"]
        pri = fit_priors(tr, lambda r: r["broad_class"], min_count=1)
        self.dims = {k: (v["height_m"], v["width_m"], v["length_m"]) for k, v in pri.items()}
        x, y = self._xy(tr)
        self.mu, self.sd = x.mean(0), np.where(x.std(0) < 1e-6, 1.0, x.std(0))
        xt = torch.tensor((x - self.mu) / self.sd, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)[:, None]
        xh, yh = (self._xy(ho) if ho else (x, y))
        xh = torch.tensor((xh - self.mu) / self.sd, dtype=torch.float32); yh = torch.tensor(yh, dtype=torch.float32)[:, None]
        self.net = _mlp(x.shape[1], self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        best, best_state, wait = math.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(xt), generator=g).split(self.batch):
                opt.zero_grad(); loss = nn.functional.mse_loss(self.net(xt[idx]), yt[idx]); loss.backward(); opt.step()
            self.net.eval()
            with torch.no_grad():
                v = nn.functional.mse_loss(self.net(xh), yh).item()
            if v < best - 1e-6:
                best, best_state, wait = v, {k: t.clone() for k, t in self.net.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)

    def predict(self, rows):
        x = np.stack([disnet_features(r, self.dims) for r in rows])
        with torch.no_grad():
            z = np.exp(self.net(torch.tensor((x - self.mu) / self.sd, dtype=torch.float32)).numpy().ravel())
        return z, z * self.rel_sigma

    def state(self):
        return {"params": int(sum(p.numel() for p in self.net.parameters())), "dims": self.dims}
```
`scripts/cache_dense_depth.py`: dùng `transformers` `AutoModelForDepthEstimation` + `AutoImageProcessor` với model id đọc từ `configs/method/dav2.yaml` (`model_id: depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` — cùng id runtime handoff dùng); cho mỗi ảnh có vật eval (val + test + holdout), lưu `predicted_depth` (độ phân giải output model) float16 `.npy` + `meta.json` (`model_id`, `input_wh`). Đây là tải model HF lần đầu (~100 MB) — **hỏi user trước** nếu chưa có trong cache HF (kiểm `~/.cache/huggingface` và đặt `HF_HOME=D:/adas_work/hf` để không đầy ổ C).

- [ ] **Step 4: Pass + chạy**

```bash
$PY -m pytest tests/test_dense.py tests/test_disnet.py -q
HF_HOME=/d/adas_work/hf $PY scripts/cache_dense_depth.py --splits holdout val test
```
Thêm vào `p_day.yaml`: `{method: disnet, label: disnet}`, `{method: dav2_box_median, cache_run: <run>, label: dav2_box_median}` (cache_run đọc từ `configs/runs.yaml` — evaluator thay `${runs.dense_cache}`; implement: trong `scripts/evaluate.py` resolve chuỗi bắt đầu `runs.` bằng `configs/runs.yaml`). Chạy `evaluate.py --split val`; ghi research log.

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: DisNet and DAv2 box-median baselines"`

---

### Task 9: Method B — residual corrector (geometry-anchored)

**Files:** Create `src/geodepth/depth/residual.py`, `configs/method/b_residual.yaml`; Test `tests/test_residual.py`

**Interfaces:**
- Consumes: `TypeAwareSizePrior` (A) — B bọc A.
- Produces: `residual_features(row, z_a: float, labels: list[str]) -> np.ndarray` (13 feature: `box_h, box_w, box_w/box_h, y2/img_h, ((x1+x2)/2)/img_w, truncated, occluded, log z_a`, + 4 prob của car head (0 nếu không có) + 1 flag `has_type`); `@register("b_residual") class ResidualCorrector(base: dict = {"method": "a_type_prior"}, hidden=(32, 32), epochs=400, lr=3e-3, weight_decay=1e-4, seed=17, patience=40)`; loss Laplace NLL trên `r = log(gt/z_a)`, head ra `(r̂, log b)`; `predict` → `z = z_a·exp(r̂)`, `σ = z·√2·b` (std Laplace trong log-space ≈ tương đối). Abstain khi A abstain.

- [ ] **Step 1: Failing test**

```python
# tests/test_residual.py
import numpy as np
from geodepth.depth.residual import ResidualCorrector

def _rows(n, split, seed):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        z = rng.uniform(5, 60); trunc = float(rng.uniform(0, 0.3))
        h_true = 1.5
        box_h = 700 * h_true / z * (1 - trunc)   # truncation shrinks the box -> A overestimates Z
        out.append({"box_h": box_h, "box_w": 1.6 * box_h, "bbox_xyxy": [600, 150, 600 + 1.6 * box_h, 150 + box_h],
                    "img_w": 1242, "img_h": 375, "fy": 700.0, "fx": 700.0, "truncated": trunc, "occluded": 0,
                    "broad_class": "car", "kitti_class": "Car", "hwl": [h_true, 1.6, 4.0], "gt_nearest_m": z,
                    "split_day": split, "type_probs": None, "head": "car"})
    return out

def test_residual_corrects_truncation_bias():
    rows = _rows(600, "train", 1) + _rows(100, "holdout", 2)
    b = ResidualCorrector(base={"method": "a_type_prior", "min_count": 1}, epochs=300, seed=17)
    b.fit(rows)
    te = _rows(200, "val", 3)
    zb, sb = b.predict(te)
    za, _ = b.base.predict(te)
    gt = np.array([r["gt_nearest_m"] for r in te])
    assert np.mean(np.abs(zb - gt) / gt) < 0.5 * np.mean(np.abs(za - gt) / gt)
    assert np.all(sb > 0)
```

- [ ] **Step 2: Run, fail.**

- [ ] **Step 3: Implement**

```python
# src/geodepth/depth/residual.py
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .base import build_method, register

CAR_LABELS = ["low", "minibus_van", "pickup", "tall"]


def residual_features(row, z_a: float, labels=CAR_LABELS) -> np.ndarray:
    x1, y1, x2, y2 = row["bbox_xyxy"]
    probs = row.get("type_probs") if row.get("head") == "car" else None
    p = [float(probs.get(k, 0.0)) for k in labels] if probs else [0.0] * len(labels)
    return np.array([row["box_h"], row["box_w"], row["box_w"] / max(row["box_h"], 1.0), y2 / row["img_h"],
                     ((x1 + x2) / 2) / row["img_w"], row.get("truncated", 0.0), row.get("occluded", 0),
                     math.log(z_a), *p, 1.0 if probs else 0.0], float)


class _Head(nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        self.body, self.out = nn.Sequential(*layers), nn.Linear(d, 2)
        nn.init.zeros_(self.out.weight); nn.init.constant_(self.out.bias, 0.0); self.out.bias.data[1] = math.log(0.1)

    def forward(self, x):
        o = self.out(self.body(x))
        return o[:, 0], o[:, 1].clamp(min=math.log(0.005))


@register("b_residual")
class ResidualCorrector:
    def __init__(self, base: dict | None = None, hidden=(32, 32), epochs: int = 400, lr: float = 3e-3,
                 weight_decay: float = 1e-4, seed: int = 17, patience: int = 40, batch: int = 256) -> None:
        self.base = build_method(base or {"method": "a_type_prior"})
        self.hidden, self.epochs, self.lr, self.wd, self.seed, self.patience, self.batch = tuple(hidden), epochs, lr, weight_decay, seed, patience, batch

    def _prep(self, rows):
        za, _ = self.base.predict(rows)
        ok = np.isfinite(za)
        x = np.stack([residual_features(r, z) for r, z, k in zip(rows, za, ok) if k]) if ok.any() else np.zeros((0, 13))
        return za, ok, x

    def fit(self, rows):
        torch.manual_seed(self.seed)
        self.base.fit(rows)
        tr = [r for r in rows if r.get("split_day") == "train"]
        ho = [r for r in rows if r.get("split_day") == "holdout"] or tr
        za, ok, x = self._prep(tr)
        y = np.log(np.array([r["gt_nearest_m"] for r in tr])[ok] / za[ok])
        self.mu, self.sd = x.mean(0), np.where(x.std(0) < 1e-6, 1.0, x.std(0))
        zah, okh, xh = self._prep(ho)
        yh = np.log(np.array([r["gt_nearest_m"] for r in ho])[okh] / zah[okh])
        T = lambda a: torch.tensor(a, dtype=torch.float32)
        xt, yt, xv, yv = T((x - self.mu) / self.sd), T(y), T((xh - self.mu) / self.sd), T(yh)
        self.net = _Head(x.shape[1], self.hidden)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        nll = lambda m, lb, t: (torch.abs(t - m) / torch.exp(lb) + lb).mean()
        best, best_state, wait = math.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(xt), generator=g).split(self.batch):
                opt.zero_grad(); m, lb = self.net(xt[idx]); nll(m, lb, yt[idx]).backward(); opt.step()
            self.net.eval()
            with torch.no_grad():
                v = nll(*self.net(xv), yv).item()
            if v < best - 1e-6:
                best, best_state, wait = v, {k: t.clone() for k, t in self.net.state_dict().items()}, 0
            elif (wait := wait + 1) >= self.patience:
                break
        self.net.load_state_dict(best_state)

    def predict(self, rows):
        za, ok, x = self._prep(rows)
        z, s = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        if ok.any():
            with torch.no_grad():
                m, lb = self.net(torch.tensor((x - self.mu) / self.sd, dtype=torch.float32))
            z[ok] = za[ok] * np.exp(m.numpy())
            s[ok] = z[ok] * math.sqrt(2) * np.exp(lb.numpy())
        return z, s

    def state(self):
        return {"params": int(sum(p.numel() for p in self.net.parameters())), "base": self.base.state()}
```

- [ ] **Step 4: Pass + chạy 3 seed trên val**

```bash
$PY -m pytest tests/test_residual.py -q
```
Thêm vào `p_day.yaml`: `{method: b_residual, seed: 17, label: b_residual_s17}`, tương tự seed 29, 43. Chạy `evaluate.py --split val`; ghi research log (mean ± std AbsRel 3 seed).

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: geometry-anchored residual corrector (method B)"`

---

### Task 10: Method C (fusion) + vòng nghiên cứu trên val + mở test 1 lần + P-paper

**Files:** Create `src/geodepth/depth/fusion.py`, `configs/method/c_fusion.yaml`; Test `tests/test_fusion.py`; Modify `configs/eval/p_day.yaml`, `p_paper.yaml`; append `reports/logs/research_log.md`

**Interfaces:**
- Produces: `inverse_variance(zs: list[float], sigmas: list[float], *, disagreement_sigma=3.0) -> tuple[float, float, str]` (Z, σ, reason: `"OK"` | `"NO_CUE"` | `"CUE_DISAGREEMENT_3SIGMA"`; khi lệch → trả cue có σ nhỏ nhất, reason ghi lại — offline eval không abstain để so công bằng); `ground_contact_z(row, camera_height_m=1.65) -> tuple[float, float]` (`Z = fy·H_cam/(y2 − cy)`, σ = `Z²·σ_px/(fy·H_cam)` với σ_px = 2 + pitch slack 3 px; y2 ≤ cy → NaN); `@register("c_fusion") class FusedRange(primary: dict, use_ground: bool = True, dense: dict | None = None)`.

- [ ] **Step 1: Failing tests**

```python
# tests/test_fusion.py
import math
from geodepth.depth.fusion import ground_contact_z, inverse_variance

def test_inverse_variance_weights():
    z, s, why = inverse_variance([10.0, 20.0], [1.0, 1e3])
    assert why == "OK" and abs(z - 10.0) < 1e-3

def test_disagreement_returns_tightest():
    z, s, why = inverse_variance([10.0, 30.0], [1.0, 2.0])
    assert why == "CUE_DISAGREEMENT_3SIGMA" and z == 10.0

def test_ground_contact_above_horizon_nan():
    z, s = ground_contact_z({"bbox_xyxy": [0, 0, 10, 100], "fy": 700.0, "cy": 180.0})
    assert math.isnan(z)

def test_ground_contact_value():
    z, s = ground_contact_z({"bbox_xyxy": [0, 150, 10, 237.75], "fy": 700.0, "cy": 180.0}, camera_height_m=1.65)
    assert abs(z - 700 * 1.65 / 57.75) < 1e-9 and s > 0
```

- [ ] **Step 2: Run, fail.**

- [ ] **Step 3: Implement**

```python
# src/geodepth/depth/fusion.py
from __future__ import annotations

import math

import numpy as np

from .base import build_method, register


def inverse_variance(zs, sigmas, *, disagreement_sigma: float = 3.0):
    cues = [(z, s) for z, s in zip(zs, sigmas) if np.isfinite(z) and np.isfinite(s) and z > 0 and s > 0]
    if not cues:
        return math.nan, math.nan, "NO_CUE"
    for i, (za, sa) in enumerate(cues):
        for zb, sb in cues[i + 1:]:
            if abs(za - zb) > disagreement_sigma * math.hypot(sa, sb):
                z, s = min(cues, key=lambda c: c[1])
                return z, s, "CUE_DISAGREEMENT_3SIGMA"
    w = sum(1 / s**2 for _, s in cues)
    return sum(z / s**2 for z, s in cues) / w, math.sqrt(1 / w), "OK"


def ground_contact_z(row, camera_height_m: float = 1.65, sigma_px: float = 5.0):
    dv = row["bbox_xyxy"][3] - row["cy"]
    if dv <= 1.0:
        return math.nan, math.nan
    z = row["fy"] * camera_height_m / dv
    return z, z * z * sigma_px / (row["fy"] * camera_height_m)


@register("c_fusion")
class FusedRange:
    def __init__(self, primary: dict, use_ground: bool = True, dense: dict | None = None, camera_height_m: float = 1.65) -> None:
        self.primary = build_method(primary)
        self.dense = build_method(dense) if dense else None
        self.use_ground, self.camera_height_m = use_ground, camera_height_m
        self.reasons: list[str] = []

    def fit(self, rows):
        self.primary.fit(rows)
        if self.dense:
            self.dense.fit(rows)

    def predict(self, rows):
        zp, sp = self.primary.predict(rows)
        zd, sd = self.dense.predict(rows) if self.dense else (np.full(len(rows), np.nan),) * 2
        z, s, self.reasons = np.full(len(rows), np.nan), np.full(len(rows), np.nan), []
        for i, r in enumerate(rows):
            zg, sg = ground_contact_z(r, self.camera_height_m) if self.use_ground and r.get("truncated", 0) < 0.1 else (math.nan, math.nan)
            z[i], s[i], why = inverse_variance([zp[i], zg, zd[i]], [sp[i], sg, sd[i]])
            self.reasons.append(why)
        return z, s

    def state(self):
        return {"primary": self.primary.state(), "use_ground": self.use_ground, "dense": bool(self.dense)}
```

- [ ] **Step 4: Vòng nghiên cứu trên val (quy tắc dừng cố định trước)**

Thêm vào `p_day.yaml`: `c_fusion` với `primary: {method: b_residual, seed: 17}` (+ biến thể `use_ground: false`, `dense: dav2_box_median`). Chạy `evaluate.py --split val`.
Quy tắc chọn (viết vào research_log **trước** khi xem test):
1. Ứng viên = method có AbsRel val thấp nhất trong {A soft, B (mean 3 seed), C}; tie (< 0.002) → chọn đơn giản hơn (A < B < C).
2. Nếu ứng viên **không** thắng baseline tốt nhất (G1 / DisNet / DAv2) trên val với CI95 < 0: thử tối đa 3 cải tiến được ghi lý do trước trong log (vd: `min_box_height_px` 32, thêm width cue khi truncated = 0, prior hiệu chỉnh theo bin khoảng cách), mỗi lần ghi kết quả val. Hết 3 lần vẫn không thắng → vẫn mở test với ứng viên tốt nhất và báo trung thực.
3. Mở test: `$PY scripts/evaluate.py --eval-config configs/eval/p_day.yaml --split test` (ghi `TEST_OPENED.json`). Báo: AbsRel all/bins/class, paired CI vs từng baseline.

- [ ] **Step 5: P-paper**

`configs/eval/p_paper.yaml`: `split_field: split_paper`, `fit_splits: [train]`, `eval_split: val`, `class_filter: [Car]`, `primary: abs_rel`, cùng danh sách method nhưng DisNet/B fit trên paper train (methods đọc `split_day` để chọn train/holdout → thêm tham số `train_field` vào DisNet/ResidualCorrector/ClassSizePrior, mặc định `"split_day"`; p_paper truyền `train_field: split_paper` và holdout = 10 % ngẫu nhiên seed 17 của paper train, tạo bởi `prepare_kitti` thành cột `split_paper` ∈ {train, holdout, val}). Chạy và xuất bảng đặt cạnh số paper (từ unified md §5: Zhu & Fang VGG16 AbsRel 0.150 / RMSE 3.580 / δ1 0.848; ResNet-50 0.178–0.188; DisNet tái hiện 0.265 / 6.17 / 0.702) kèm 3 ghi chú: GT khác (kiểm định nghĩa GT trong PDF `papers/02_Geometric_Distance_TTC/07_2019_Zhu-Fang_...pdf` và ghi đúng), split rò rỉ, box GT.

- [ ] **Step 6: Tests + commit** — `$PY -m pytest tests -q`; `git add -A && git commit -m "feat: fusion method C, model selection, test and paper-protocol results"`

---

### Task 11: Fusion hook cho runtime handoff (FUS-02) + depth frames (DEP-01)

**Files:**
- Create: `src/geodepth/integration/__init__.py`, `src/geodepth/integration/handoff_hook.py`, `configs/integration/hook.yaml`
- Create (handoff repo): `$PKG/khang/__init__.py`, `$PKG/khang/fusion_hook.py`, `$PKG/khang/tests/test_fusion_hook.py`
- Test: `tests/test_handoff_hook.py`

**Interfaces:**
- Consumes: `adas_baselines.depth.geometric` (`RangeCue`, `estimate_size_range`, `estimate_ground_contact_range`, `fuse_range_cues`, `GeometricRangeFilter`), `adas_baselines.depth.ttc` (`DistanceObservation`, `estimate_ttc`, `classify_warning`), `adas_baselines.lane.relation` (`TrackFootprint`, `classify_track_lane_relation`), `lane_ground.load_camera_profile`, `lane_ground.detection_ground_contact`; size_prior_v1.json (Task 12) + residual model state (Task 9, lưu `torch.save` vào `outputs/<run>/b_residual.pt` + `b_residual.json`).
- Produces: `class FusionEngine(config: dict)` với `__call__(frame, track_row, lane_row, lane_ground, depth, ages_ms) -> list[dict]`; module-level `hook = FusionEngine.from_env()` callable (config path từ env `GEODEPTH_HOOK_CONFIG`, mặc định `configs/integration/hook.yaml`); `size_cue(det, prior, fx, fy) -> RangeCue`; `depth_cue(det, depth, image_wh, core_frac, age_ms, stale_ms) -> RangeCue`; side-writer `DepthFrameWriter(out_dir)` ghi `depth/maps/<frame_id>.npy` + `depth/depth_frames.jsonl` theo `depth_frame_v1` mỗi khi `depth["frame_id"]` mới.

Logic mỗi detection có `broad_class` thuộc schema (`person, bicycle, motorcycle, car, bus, truck`; bỏ class khác):
1. Track state theo `track_id`: `{filter, history: list[DistanceObservation], last_ts}`; nếu `track_id` mới hoặc `timestamp_ns <= last_ts` → tạo mới (reason `TRACK_RESET`). Track không thấy > 1 s → xoá (giới hạn bộ nhớ).
2. Cues: `size` = type-aware prior (`vehicle_types.<label>` trộn với `classes.<class>` theo `vehicle_type.confidence`, đúng gợi ý template) qua `estimate_size_range(yaw_deg=0, bbox_sigma_px=2)`, sau đó nếu có residual model → nhân `exp(r̂)` (features từ det + image_wh; `y2/img_h`...; truncated = box chạm mép ảnh ≤ 2 px ? 0.3 : 0; occluded = 0); `ground_contact` = `estimate_ground_contact_range(contact_point_px=det["contact_point_px"], camera_profile, contact_point_sigma_px=5)` chỉ khi profile `calibration_valid`; `box_core_median`/`box_full_median` = depth cue (core 0.5 / full 1.0) chỉ khi `ages_ms["depth"]` ≤ 300, else reason `DEPTH_STALE`; `mask_median` = invalid `NO_MASK` (yolov10s không có mask).
3. `fuse_range_cues(track_id, cues=[size, ground, box_core], timestamp_ns)` (box_full chỉ báo cáo, không fuse — tránh double-count depth).
4. Nếu fused hợp lệ → `filter.update(...)`, append `DistanceObservation(ts/1e9, temporal.range_m)`; `estimate_ttc(history[-10:], method="linear_regression")` khi history ≥ 2.
5. Lane: nếu `lane_ground` có `valid` và tuổi lane ≤ 300 ms → `TrackFootprint(longitudinal=fused, lateral=fused lateral or 0, half_width=prior width/2, lateral_velocity=0, uncertainty=σ, ts)` → `classify_track_lane_relation(...)`; else relation `UNKNOWN`, reason `LANE_INVALID_OR_STALE`.
6. Risk: `in_ego_path = True` nếu SAME_LANE/CUT_IN, `False` nếu ADJACENT/OUTSIDE_COVERAGE, `None` nếu UNKNOWN; `level = classify_warning(...)` chỉ khi `in_ego_path is True` và có range, else `"safe"`; `presentation: "OFF"`.
7. Row `track_range_risk_v1` đủ trường (null + reason khi abstain; `value_m`/`sigma_m` cùng null hoặc cùng có).

- [ ] **Step 1: Failing tests** (schema + fail-closed, dùng validator của handoff)

```python
# tests/test_handoff_hook.py
import json, os, sys
from pathlib import Path
import numpy as np
import pytest

PKG = Path(os.environ["HANDOFF_ROOT"]) / "Phân chia" / "Integration_Triet_Khang"
sys.path[:0] = [str(PKG / "gates"), str(PKG / "runtime")]
from jsonschema_lite import validate  # noqa: E402
from checks import _check_range_risk_rows  # noqa: E402
from geodepth.integration.handoff_hook import FusionEngine  # noqa: E402

SCHEMA = json.loads((PKG / "contracts" / "track_range_risk_v1.schema.json").read_text(encoding="utf-8"))

def _engine(tmp_path):
    return FusionEngine.from_files(
        size_prior=PKG / "gates" / "fixtures" / "example_pass" / "khang" / "fusion" / "size_prior_v1.json",
        camera=Path(os.environ["HANDOFF_ROOT"]).parent / "camera_profiles" / "kitti_tracking" / "0000.json",
        residual=None, depth_out=tmp_path / "depth")

def _track(ts, box=(500, 150, 620, 240), vt=None, tid="7"):
    return {"frame_id": f"f{ts}", "timestamp_ns": ts, "image_wh": [1242, 375], "detections": [
        {"track_id": tid, "broad_class": "car", "label": "car", "confidence": 0.9, "bbox_xyxy_px": list(box),
         "contact_point_px": [(box[0] + box[2]) / 2, box[3]], "truncated": False, "vehicle_type": vt}]}

def test_rows_valid_and_fail_closed(tmp_path):
    eng = _engine(tmp_path)
    rows = []
    depth = {"map": np.full((188, 621), 12.0, np.float32), "input_wh": [621, 188], "frame_wh": [1242, 375], "frame_id": "d0"}
    for k, ts in enumerate([0, 100_000_000, 200_000_000, 700_000_000]):
        age = {"depth": 0.0 if k < 3 else 450.0, "lane": None}
        rows += eng({"frame_id": f"f{ts}", "timestamp_ns": ts, "image_wh": [1242, 375]},
                    _track(ts, vt={"label": "tall", "confidence": 0.9, "model_id": "yolo11s-cls-car"}),
                    None, None, depth, age)
    for r in rows:
        assert validate(r, SCHEMA, SCHEMA) == []
    assert _check_range_risk_rows(rows) == []
    assert rows[-1]["cues"]["box_core_median"]["value_m"] is None
    assert "DEPTH_STALE" in rows[-1]["cues"]["box_core_median"]["reason_codes"]
    assert all(r["lane_relation"]["relation"] == "UNKNOWN" and r["risk"]["in_ego_path"] is None for r in rows)

def test_track_reappears_with_older_timestamp_resets(tmp_path):
    eng = _engine(tmp_path)
    f = lambda ts: {"frame_id": f"f{ts}", "timestamp_ns": ts, "image_wh": [1242, 375]}
    eng(f(500), _track(500), None, None, None, {"depth": None})
    rows = eng(f(400), _track(400), None, None, None, {"depth": None})
    assert rows and "TRACK_RESET" in rows[0]["fused"]["reason_codes"]

def test_depth_frames_written_once_per_depth_frame(tmp_path):
    eng = _engine(tmp_path)
    depth = {"map": np.full((10, 20), 5.0, np.float32), "input_wh": [20, 10], "frame_wh": [1242, 375], "frame_id": "d0"}
    for ts in (0, 100, 200):
        eng({"frame_id": f"f{ts}", "timestamp_ns": ts, "image_wh": [1242, 375]}, _track(ts), None, None, depth, {"depth": 0.0})
    lines = (tmp_path / "depth" / "depth_frames.jsonl").read_text().splitlines()
    assert len(lines) == 1
```
Note: kiểm trước trong `checks.py` tên hàm `_check_range_risk_rows` (agent đã báo ở `fus_02`, dòng ~443–452); nếu đổi tên → dùng `fus_02` trên thư mục tạm.

- [ ] **Step 2: Run, fail.**

- [ ] **Step 3: Implement `handoff_hook.py`** theo 7 bước logic ở trên. Khung bắt buộc:

```python
# src/geodepth/integration/handoff_hook.py (skeleton các phần chính — implement đủ 7 bước)
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from adas_baselines.depth.geometric import (GeometricRangeFilter, RangeCue, estimate_ground_contact_range,
                                            estimate_size_range, fuse_range_cues)
from adas_baselines.depth.ttc import DistanceObservation, classify_warning, estimate_ttc
from adas_baselines.lane.relation import TrackFootprint, classify_track_lane_relation

from geodepth.config import PROJECT_ROOT, load_yaml
from geodepth.depth.dense import box_depth_median
from geodepth.io import sha256_file

SCHEMA_CLASSES = {"person", "bicycle", "motorcycle", "car", "bus", "truck"}
STALE_MS = 300.0
TRACK_TTL_NS = 1_000_000_000


def _cue_json(cue: RangeCue | None, reason: str, prior: str | None = None) -> dict:
    if cue is None or not cue.valid:
        reasons = list(cue.reason_codes) if cue is not None and cue.reason_codes else [reason]
        out = {"value_m": None, "sigma_m": None, "reason_codes": reasons}
    else:
        out = {"value_m": float(cue.longitudinal_m), "sigma_m": float(cue.sigma_m), "reason_codes": list(cue.reason_codes)}
    if prior is not None:
        out["prior"] = prior
    return out


@dataclass
class _Track:
    filt: GeometricRangeFilter = field(default_factory=GeometricRangeFilter)
    history: list = field(default_factory=list)
    last_ts: int = -1


class DepthFrameWriter:
    def __init__(self, out_dir: Path) -> None:
        self.dir = Path(out_dir); (self.dir / "maps").mkdir(parents=True, exist_ok=True)
        self.last_id, self.last_ts = None, -1

    def maybe_write(self, depth: dict, frame: dict, age_ms: float | None) -> None:
        if depth is None or depth.get("frame_id") == self.last_id:
            return
        ts = int(frame["timestamp_ns"] - (age_ms or 0.0) * 1e6)
        if ts <= self.last_ts:
            return
        self.last_id, self.last_ts = depth.get("frame_id"), ts
        path = self.dir / "maps" / f"{depth['frame_id']}.npy"
        arr = np.asarray(depth["map"], np.float32)
        np.save(path, arr)
        row = {"schema": "depth-frame-v1", "frame_id": str(depth["frame_id"]), "timestamp_ns": ts,
               "model": {"model_id": "depth-anything-v2-metric-outdoor-small", "weights_sha256": os.environ.get("GEODEPTH_DEPTH_SHA", "0" * 64),
                         "input_wh": list(depth["input_wh"]), "dtype": "float32"},
               "depth": {"path": f"depth/maps/{path.name}", "format": "npy", "width": int(arr.shape[1]), "height": int(arr.shape[0]),
                         "sha256": sha256_file(path), "units": "m", "scale_type": "metric",
                         "valid_ratio": float(np.mean(np.isfinite(arr) & (arr > 0)))},
               "timing_ms": {}}
        with (self.dir / "depth_frames.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row) + "\n")
```
Khi implement `depth_frame_v1`: đọc `$PKG/contracts/depth_frame_v1.schema.json` để điền đúng trường bắt buộc (vd `timing_ms` required keys, `weights_sha256` pattern) và lấy sha thật của weights DAv2 (từ cache HF, file `model.safetensors`) qua env `GEODEPTH_DEPTH_SHA` do `build_submission.py` set. Thêm test validate 1 dòng depth_frames với schema đó.

`FusionEngine.from_files(size_prior, camera, residual, depth_out)`; `FusionEngine.from_env()` đọc `configs/integration/hook.yaml`:
```yaml
size_prior: ${GEODEPTH_SIZE_PRIOR}
camera: ${GEODEPTH_CAMERA}
residual: ${GEODEPTH_RESIDUAL:-}
depth_out: ${GEODEPTH_HOOK_OUT}
stale_ms: 300
box_core_frac: 0.5
contact_point_sigma_px: 5.0
ttc_window: 10
```
Adapter handoff:
```python
# $PKG/khang/fusion_hook.py
"""Thin adapter: parallel_perception --fusion-hook khang.fusion_hook:hook -> geodepth FusionEngine."""
from __future__ import annotations

from geodepth.integration.handoff_hook import FusionEngine

_engine = None


def hook(frame, track_row, lane_row, lane_ground, depth, ages_ms):
    global _engine
    if _engine is None:
        _engine = FusionEngine.from_env()
    return _engine(frame, track_row, lane_row, lane_ground, depth, ages_ms)
```
`$PKG/khang/tests/test_fusion_hook.py`: import `khang.fusion_hook`, set env tới fixture size prior + camera 0000 + tmp depth_out, gọi `hook` 2 frame → rows qua schema.

- [ ] **Step 4: Pass** — `$PY -m pytest tests/test_handoff_hook.py -q && cd "$PKG" && $PY -m pytest -q khang/tests gates/tests`
- [ ] **Step 5: Commit** (2 repo): geodepth `git commit -m "feat: handoff fusion engine (FUS-02, DEP-01)"`; handoff repo: tạo nhánh con `git checkout -b khang/geodepth-fusion` (nếu là git checkout; bản zip không có `.git` → làm trên `FA26AI71-...` clone? cả 2 đều không phải git repo — **hỏi user** có muốn clone nhánh GitHub để commit hay chỉ giữ file trong zip-extract).

---

### Task 12: size_prior_v1.json có nguồn (FUS-01) + export residual

**Files:** Create `scripts/build_size_prior_json.py`; Test `tests/test_size_prior_json.py`

**Interfaces:**
- Consumes: `priors.json` từ `scripts/fit_priors.py` (Task 6), template `$PKG/contracts/size_prior_v1.template.json`.
- Produces: `build_size_prior(template: dict, class_priors: dict, type_priors: dict, *, citation: str) -> dict` — điền `classes.{car,truck,bus,person,bicycle,motorcycle}` và `vehicle_types.{low,tall,pickup,minibus_van,work_van,heavy_truck}`, `status: "filled"`. Nguồn số: KITTI train (day split g0) — citation `"KITTI Object 3D labels, train split (calib group g0), statistics computed by geodepth scripts/fit_priors.py run <run>; Geiger et al. 2012 https://www.cvlibs.net/datasets/kitti/eval_object.php (accessed 2026-10-08)"`. Class KITTI thiếu/ít mẫu: `bus` (Tram trong KITTI không phải bus), `motorcycle` (KITTI không có) → lấy từ nuScenes stats công bố hoặc tiêu chuẩn kích thước — **kiểm nguồn bằng WebSearch/WebFetch trước khi điền, ghi URL + ngày truy cập**; `vehicle_types` keyed theo runtime label (`heavy_truck` = gộp `articulated_truck` + `single_unit_truck` từ priors truck head, trung bình có trọng số n).

- [ ] **Step 1: Failing test**

```python
# tests/test_size_prior_json.py
import json, os
from pathlib import Path
from geodepth.integration.size_prior_export import build_size_prior

PKG = Path(os.environ["HANDOFF_ROOT"]) / "Phân chia" / "Integration_Triet_Khang"

def test_all_entries_positive_with_citation():
    tmpl = json.loads((PKG / "contracts" / "size_prior_v1.template.json").read_text(encoding="utf-8"))
    cls = {k: {"height_m": 1.5, "width_m": 1.6, "length_m": 4.0, "sigma_m": 0.1, "n": 50, "citation": "x https://e.org"} for k in ["car", "truck", "bus", "person", "bicycle", "motorcycle"]}
    typ = {k: {"height_m": 1.5, "width_m": 1.6, "length_m": 4.0, "sigma_m": 0.1, "n": 50} for k in ["car:low", "car:tall", "car:pickup", "car:minibus_van", "truck:work_van", "truck:pickup", "truck:articulated_truck", "truck:single_unit_truck"]}
    out = build_size_prior(tmpl, cls, typ, citation="KITTI https://www.cvlibs.net/datasets/kitti/")
    assert out["status"] == "filled"
    for sect in ("classes", "vehicle_types"):
        for name, e in out[sect].items():
            assert all(e[k] > 0 for k in ("length_m", "width_m", "height_m", "sigma_m")), name
            assert "http" in e["citation"]
```
`build_size_prior` nằm trong `src/geodepth/integration/size_prior_export.py`.

- [ ] **Step 2: Fail → Step 3: Implement** `size_prior_export.py` (map type keys: `car:low→low`, `car:tall→tall`, `car:minibus_van→minibus_van`, `pickup` = trộn `car:pickup` + `truck:pickup` theo n, `truck:work_van→work_van`, `heavy_truck` = trộn articulated + single_unit); script ghi `outputs/<run>/size_prior_v1.json`; residual model export `torch.save(state_dict)` + `b_residual.json` (mu, sd, hidden, base priors) để hook load.
- [ ] **Step 4: Pass + chạy** — `$PY -m pytest tests/test_size_prior_json.py -q && $PY scripts/build_size_prior_json.py`
- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: size_prior_v1 export with citations"`

---

### Task 13: Chạy pipeline song song KITTI 0000–0003 + TTC eval + bài nộp (trừ FUS-03)

**Files:** Create `scripts/run_parallel.py`, `scripts/evaluate_ttc.py`, `scripts/build_submission.py`, `configs/data/kitti_tracking.yaml`, `src/geodepth/data/kitti_tracking.py`; Test `tests/test_kitti_tracking.py`

**Interfaces:**
- Produces: `read_tracking_labels(path) -> dict[int, list[dict]]` (frame → objects với `track_id, kitti_class, bbox_xyxy, hwl, xyz, ry`, `gt_nearest_m` qua `nearest_footprint`); `match_tracks(pred_rows, gt_frames, iou=0.5) -> list[dict]` (cặp pred track/gt object theo frame, IoU Hungarian đơn giản = greedy theo IoU giảm dần); `run_parallel.py --seq 0000 [...]` gọi `parallel_perception.py` qua `subprocess` với env `GEODEPTH_*` (camera = profile seq tương ứng) và `--fusion-hook khang.fusion_hook:hook --source-fps 10 --every depth=3`, out-dir `outputs/<stamp>_par_<seq>`; `build_submission.py` gom `depth/`, `fusion/size_prior_v1.json`, `fusion/track_range_risk.jsonl` (nối các seq, giữ timestamp tăng theo track — prefix track_id bằng seq: `"0000:7"`), `env/gate_env.json` (copy từ setup Task 0), `manifest.json` (schema `submission_manifest_v1`, role `khang`, sha256 mọi file).

- [ ] **Step 1: Failing test** `tests/test_kitti_tracking.py`: label line mẫu `0 7 Car 0 0 -1.79 296.74 161.75 455.23 292.25 2.00 1.82 4.43 -4.55 1.65 11.79 -1.74` → frame 0 có track 7, `gt_nearest_m` < 11.79; `match_tracks` với 1 pred trùng box → 1 cặp.
- [ ] **Step 2–4:** implement, pass, chạy:
```bash
for s in 0000 0001 0002 0003; do $PY scripts/run_parallel.py --seq $s; done
grep -c FUSION_HOOK_ERROR outputs/*_par_*/run_report.json   # expect 0 each (exact report file name: check parallel_perception README "Outputs")
$PY scripts/evaluate_ttc.py --runs-glob "outputs/*_par_*" --sequences 0000 0001 0002 0003
$PY scripts/build_submission.py --out outputs/submission_khang
```
`evaluate_ttc.py`: khớp `track_range_risk` với GT tracking → MAE khoảng cách theo class (fused + temporal) + TTC MAE (GT TTC = −range/range_rate từ GT nearest qua finite difference cửa sổ 5 frame, chỉ khi đang tiến lại) + warning P/R; ghi `ttc_eval.json`. Ngoài ra chạy P-ttc chuẩn trên **0018–0020** (test) và 0014–0017 (val) với cùng script.
- [ ] **Step 5: Commit** — `git commit -am "feat: parallel runs, TTC eval, submission builder"`

---

### Task 14: CARLA capture GT + distance_eval.json (FUS-03)

**Files:** Create `scripts/carla/capture_distance_gt.py`, `scripts/carla/eval_carla.py`, `configs/data/carla.yaml`, `scripts/carla/README.md`; Test `tests/test_carla_geometry.py`

**Interfaces:**
- Produces: `actor_nearest_longitudinal(cam_tf_matrix_inv: np.ndarray, bbox_world_vertices: np.ndarray) -> float` (pure numpy: biến 8 đỉnh bbox actor về hệ camera UE (x fwd), lấy min x trong 4 đỉnh đáy) — test được không cần CARLA; capture ghi `frames/<i>.png`, `gt.jsonl` (`frame`, `actor_id`, `type_id`, `bbox_px` (chiếu 8 đỉnh, clip ảnh), `gt_nearest_m`, `occluded_ratio` bỏ qua → chỉ giữ actor có bbox_px h ≥ 20 px và trong 0–80 m), `camera.json` (K từ FOV: `fx = W/(2·tan(fov/2))`).
- `eval_carla.py` (venv 3.11): chạy YOLOv10s + classifier trên `frames/`, match IoU ≥ 0.5 với GT bbox, chạy DAv2 → tính 4 method `mask_median` (n=0, coverage 0 — **kiểm** fixture `gates/fixtures/example_pass/khang/fusion/distance_eval.json` xem cách ghi method không có mask, làm theo), `box_core_median`, `box_full_median`, `fused` (engine Task 11 ở chế độ single-frame) → `distance_eval.json` theo `distance_eval_v1` (`gt_source: "carla_actor_geometry"`, `size_prior_sha256` = sha file Task 12, `tuned_on_this_set: false`).

- [ ] **Step 1: Failing test** `tests/test_carla_geometry.py`: hộp 4×2×1.5 tâm (20,0,0.75) world, camera tại gốc nhìn +x (inv = I) → `actor_nearest_longitudinal == 18.0`.
- [ ] **Step 2–3: Implement + venv CARLA (Python 3.12)**
```bash
py -3.12 -m venv /d/adas_work/.venv_carla
/d/adas_work/.venv_carla/Scripts/python.exe -m pip install "$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.16-cp312-cp312-win_amd64.whl" numpy pillow pyyaml
```
Khởi động server (PowerShell, cửa sổ riêng): `& "$env:CARLA_ROOT\CarlaUE4.exe" -RenderOffScreen -quality-level=Low`. Capture: `configs/data/carla.yaml` (`town: Town10HD_Opt`, `n_frames: 300`, `n_vehicles: 40`, `image_wh: [1242, 375]`, `fov_deg: 81.0` (≈ KITTI fx 721), `camera_height_m: 1.65`, `seed: 17`, `sync_delta_s: 0.1`), synchronous mode, ghi vào `outputs/<stamp>_carla_capture`.
- [ ] **Step 4:** test pass; chạy capture rồi `eval_carla.py`; copy `distance_eval.json` vào submission.
- [ ] **Step 5: Commit** — `git commit -am "feat: CARLA GT capture and FUS-03 distance eval"`
Nếu server không chạy được → ghi lỗi + log vào `reports/logs/carla_issue.md`, FUS-03 = PENDING, tiếp Task 15.

---

### Task 15: Gate role khang

- [ ] **Step 1:**
```bash
cd "$PKG" && $PY gates/gate_handoff.py --role khang --submission $GD/outputs/submission_khang --out $GD/outputs/submission_khang.gate_report.json
```
Expected: dòng `OVERALL READY` (exit 0). FAIL → đọc chi tiết từng REQ trong report, sửa nguyên nhân gốc (không sửa gate/contract), chạy lại vào file `--out` mới (gate từ chối ghi đè).
- [ ] **Step 2:** Lưu dòng OVERALL vào `reports/logs/gate_khang.txt`; commit.

---

### Task 16: Video 3 module

**Files:** Create `src/geodepth/viz/__init__.py`, `viz/overlay.py`, `viz/render_video.py`, `scripts/make_video.py`, `configs/video/kitti_demo.yaml`; Test `tests/test_overlay.py`

**Interfaces:**
- Consumes: run dir của `run_parallel.py` (`parallel/track_frames.jsonl`, `parallel/lane_frames.jsonl`, `parallel/track_range_risk.jsonl` — đường dẫn chính xác lấy từ README runtime "Outputs") + ảnh gốc.
- Produces: `draw_frame(image_bgr, track_row, lane_row, risk_rows: dict[str, dict], style: dict) -> np.ndarray` (box màu theo `risk.level`: safe xanh lá, caution vàng, warning đỏ; nhãn `#{id} {label}/{vehicle_type} {Z:.1f}±{σ:.1f}m TTC {t:.1f}s`; lane polyline `points_px` (ego_left/ego_right đậm); panel trên cùng: frame id, số track, trạng thái lane, mức cảnh báo cao nhất); `render_video(image_dir, run_dir, out_mp4, fps) -> dict` (số frame, frame thiếu JSONL → vẽ ảnh gốc + "NO DATA"); mp4 codec `mp4v` (fallback `avc1` nếu có).

- [ ] **Step 1: Failing test** `tests/test_overlay.py`: ảnh đen 375×1242, 1 track warning + 1 lane → output khác ảnh gốc, pixel tại cạnh box có kênh đỏ = 255 (BGR (0,0,255)); track không có risk row → nhãn không có Z, không crash.
- [ ] **Step 2–4:** implement, pass, chạy:
```bash
$PY scripts/make_video.py --config configs/video/kitti_demo.yaml
```
`kitti_demo.yaml`: `sequences: ["0000", "0001", "0002", "0003"]` (ghép nối, có title card 1 s mỗi seq), `fps: 10`, `out: ${GEODEPTH_OUTPUTS:-outputs}/video/geodepth_demo.mp4`. Kiểm: mở bằng `cv2.VideoCapture` đếm frame = tổng frame + title; trích 3 frame PNG vào `reports/figures/video_frame_*.png` để dán report.
- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: overlay renderer and 3-module demo video"`

---

### Task 17: Report + review cuối

**Files:** Create `reports/geodepth_report.md`, `reports/figures/*` (matplotlib: AbsRel theo bin cho mọi method; scatter Z_pred vs GT; histogram chiều cao theo subtype dự đoán vs class; confusion classifier vs quantile chiều cao), `reports/tables/*.md`; update `README.md`.

- [ ] **Step 1: Script figures** `scripts/make_figures.py` đọc results JSON (path trong `configs/runs.yaml`) → PNG.
- [ ] **Step 2: Viết report** (tiếng Việt, thuật ngữ EN giữ nguyên), mục theo spec §8: 1 Tóm tắt (1 câu claim + số + CI) · 2 Kiến trúc module (sơ đồ cue → fuse → Kalman → TTC → lane → risk) · 3 Dữ liệu & split (bảng số vật theo split/bin) · 4 Phương pháp A/B/C (công thức §3 spec) · 5 Kết quả P-day test (bảng overall/bins/class + paired CI) · 6 P-paper (cạnh số paper + 3 ghi chú) · 7 TTC + runtime KITTI 0000–0003 · 8 CARLA FUS-03 · 9 **Vì sao tốt hơn**: (a) phương sai chiều cao trong class trước/sau khi điều kiện theo subtype (std m), (b) lỗi theo subtype, (c) lỗi theo bin — nơi cải thiện lớn nhất, (d) soft vs hard ablation, (e) B sửa bias gì (lỗi theo truncation/y_bottom) · 10 Giới hạn (domain BDD→KITTI, coverage classifier, lane chỉ kiểm CULane, latency PROVISIONAL) · 11 Dataset đề xuất (nuScenes, Waymo Open, Argoverse 2, KITTI-360 — kiểm URL/license qua web trước khi ghi) · 12 Tái lập (lệnh theo thứ tự + run path + sha256) · gate OVERALL line · link video.
- [ ] **Step 3: Verify toàn bộ** — `$PY -m pytest -q` (geodepth) + `cd "$PKG" && $PY -m pytest -q gates/tests khang/tests` + `$PY -m ruff check src scripts tests` (nếu ruff có trong venv; không có → bỏ, ghi chú); dán output vào `reports/logs/final_verify.txt`.
- [ ] **Step 4: Review** — dispatch `feature-dev:code-reviewer` trên toàn repo; sửa finding mức cao; commit `docs: geodepth report, figures, final verification`.
