"""Bounded, resume-safe AC RGB ego-side segmentation training."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from scripts.export_quan_lane_onnx import linux_path
from scripts.quan_ac_instance_model import SmallUNetSide
from scripts.validate_quan_carla_roadline_dynamic import sha


class SideDataset(Dataset):
    def __init__(self, rows: list[dict], *, augment: bool):
        self.rows = rows
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        image = cv2.imread(str(linux_path(row["rgb_path"])), cv2.IMREAD_COLOR)
        label = cv2.imread(str(linux_path(row["label_path"])), cv2.IMREAD_GRAYSCALE)
        if (image is None or label is None or image.shape[:2] != (590, 1640)
                or label.shape != (590, 1640)
                or not np.isin(label, (0, 1, 2, 255)).all()):
            raise RuntimeError("AC train image/label decode mismatch")
        rgb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (800, 288),
                         interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        label = cv2.resize(label, (800, 288), interpolation=cv2.INTER_NEAREST)
        if self.augment:
            if random.random() < .5:
                rgb = rgb[:, ::-1]
                label = label[:, ::-1]
                swapped = label.copy()
                swapped[label == 1] = 2
                swapped[label == 2] = 1
                label = swapped
            rgb = np.clip(rgb * random.uniform(.85, 1.15), 0, 1)
        rgb = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        label = np.ascontiguousarray(label.astype(np.int64))
        return torch.from_numpy(rgb), torch.from_numpy(label)


def _write_report(path: Path, report: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def train(protocol_path: Path, output_dir: Path, *, resume_checkpoint: Path | None = None) -> dict:
    if os.name != "posix" or not torch.cuda.is_available():
        raise RuntimeError("AC training requires WSL CUDA")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-ac0-instance-aware-pilot-protocol-v1"
            or protocol.get("status") != "LOCKED_BEFORE_TRAINING"
            or protocol["sources"]["train_script"]["sha256"] != sha(Path(__file__))
            or protocol["sources"]["model_script"]["sha256"] != sha(Path(__file__).with_name(
                "quan_ac_instance_model.py"))):
        raise RuntimeError("AC protocol/code mismatch")
    for item in protocol["sources"].values():
        if sha(linux_path(item["path"])) != item["sha256"]:
            raise RuntimeError("AC locked source drift")
    dataset_item = protocol["sources"]["ac_dataset"]
    dataset = json.loads(linux_path(dataset_item["path"]).read_text(encoding="utf-8"))
    if dataset.get("status") != "TRAIN_LABELS_READY" or len(dataset["records"]) != 240:
        raise RuntimeError("AC training label source mismatch")
    for row in dataset["records"]:
        if (sha(linux_path(row["rgb_path"])) != row["rgb_sha256"]
                or sha(linux_path(row["label_path"])) != row["label_sha256"]):
            raise RuntimeError("AC training source file hash drift")
    plan = protocol["training"]
    if (plan["seed"] != 17 or plan["max_epochs"] != 12
            or plan["batch_size"] != 8 or plan["input_wh"] != [800, 288]):
        raise RuntimeError("AC training plan drift")
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = SmallUNetSide().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["learning_rate"],
                                  weight_decay=plan["weight_decay"])
    checkpoint_meta = protocol["warm_start"]
    warm_path = linux_path(checkpoint_meta["checkpoint_path"])
    if sha(warm_path) != checkpoint_meta["checkpoint_sha256"]:
        raise RuntimeError("AC warm-start checkpoint drift")
    start_epoch = 1
    metrics = []
    if resume_checkpoint is not None:
        if not output_dir.exists() or resume_checkpoint.parent != output_dir:
            raise RuntimeError("AC resume must use checkpoint inside existing run_id")
        state = torch.load(resume_checkpoint, map_location="cpu", weights_only=True)
        if (state.get("protocol_sha256") != sha(protocol_path)
                or state.get("seed") != 17
                or state.get("epoch") not in range(1, 13)):
            raise RuntimeError("AC resume provenance mismatch")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"] + 1
        report_path = output_dir / "training_report.json"
        prior = json.loads(report_path.read_text(encoding="utf-8"))
        metrics = prior["metrics"]
        if len(metrics) != state["epoch"] or sha(resume_checkpoint) != metrics[-1]["checkpoint_sha256"]:
            raise RuntimeError("AC resume report/checkpoint drift")
    else:
        if output_dir.exists():
            raise RuntimeError("AC output exists; use new run_id or explicit resume")
        warm = torch.load(warm_path, map_location="cpu", weights_only=True)
        if warm.get("epoch") != checkpoint_meta["epoch"] or warm.get("seed") != 17:
            raise RuntimeError("AC warm-start metadata mismatch")
        compatible = {key: value for key, value in warm["model"].items()
                      if not key.startswith("output.")}
        result = model.load_state_dict(compatible, strict=False)
        if set(result.missing_keys) != {"output.weight", "output.bias"} or result.unexpected_keys:
            raise RuntimeError("AC warm-start non-output mismatch")
        output_dir.mkdir(parents=True)
        config = {"schema": "quan-ac1-training-config-v1",
                  "protocol_sha256": sha(protocol_path),
                  "dataset_sha256": dataset_item["sha256"],
                  "warm_start_sha256": checkpoint_meta["checkpoint_sha256"],
                  "seed": 17, "epochs": 12, "batch_size": 8,
                  "input_wh": [800, 288], "optimizer": "AdamW",
                  "learning_rate": plan["learning_rate"],
                  "weight_decay": plan["weight_decay"],
                  "loss": plan["loss"],
                  "augmentation": plan["augmentation"],
                  "model_parameters": sum(p.numel() for p in model.parameters()),
                  "predictor_inputs": ["RGB"], "warning_enabled": False}
        (output_dir / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8")
    loader = DataLoader(SideDataset(dataset["records"], augment=True),
                        batch_size=8, shuffle=True, num_workers=2,
                        pin_memory=True,
                        generator=torch.Generator().manual_seed(17 + start_epoch - 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 12., 12.], device="cuda"),
                                    ignore_index=255)
    started = time.monotonic()
    status = "INCOMPLETE"
    try:
        for epoch in range(start_epoch, 13):
            if time.monotonic()-started >= plan["max_gpu_seconds"]:
                status = "INCOMPLETE_TIME_CAP"
                break
            model.train()
            losses = []
            for image, label in loader:
                image = image.cuda(non_blocking=True)
                label = label.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(image), label)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
            path = output_dir / f"epoch_{epoch:02d}.pt"
            with path.open("xb") as stream:
                torch.save({"epoch": epoch, "seed": 17,
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "protocol_sha256": sha(protocol_path),
                            "config_sha256": sha(output_dir / "config.json")}, stream)
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                   "checkpoint_path": str(path), "checkpoint_sha256": sha(path),
                   "elapsed_seconds_this_invocation": time.monotonic()-started}
            metrics.append(row)
            report = {"schema": "quan-ac1-instance-aware-training-v1",
                      "status": "TRAINING_COMPLETE_SELECTION_PENDING" if epoch == 12 else "INCOMPLETE_RESUMABLE",
                      "created_at_utc": datetime.now(timezone.utc).isoformat(),
                      "protocol_sha256": sha(protocol_path),
                      "config_sha256": sha(output_dir / "config.json"),
                      "script_sha256": sha(Path(__file__)),
                      "model_script_sha256": sha(Path(__file__).with_name(
                          "quan_ac_instance_model.py")),
                      "epochs_completed": len(metrics), "metrics": metrics,
                      "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                      "checkpoint_frozen": False, "warning_enabled": False}
            _write_report(output_dir / "training_report.json", report)
            print(json.dumps(row), flush=True)
        if len(metrics) == 12:
            status = "TRAINING_COMPLETE_SELECTION_PENDING"
    finally:
        if status != "TRAINING_COMPLETE_SELECTION_PENDING":
            report_path = output_dir / "training_report.json"
            if report_path.exists():
                current = json.loads(report_path.read_text(encoding="utf-8"))
                current["status"] = status
                _write_report(report_path, current)
    return json.loads((output_dir / "training_report.json").read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path)
    args = parser.parse_args()
    report = train(args.protocol, args.output_dir,
                   resume_checkpoint=args.resume_checkpoint)
    print(json.dumps({"status": report["status"], "epochs": report["epochs_completed"]}))
    return 0 if report["status"] == "TRAINING_COMPLETE_SELECTION_PENDING" else 2


if __name__ == "__main__":
    raise SystemExit(main())
