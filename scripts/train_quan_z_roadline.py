"""Bounded seed-17 RGB RoadLine segmentation training; all epochs retained for validation-only selection."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from scripts.export_quan_lane_onnx import linux_path
from scripts.quan_z_roadline_model import SmallUNet
from scripts.validate_quan_carla_roadline_dynamic import sha


class RoadLineDataset(Dataset):
    def __init__(self, records: list[dict], *, augment: bool):
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.records[index]
        image = cv2.imread(str(linux_path(row["rgb_path"])), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(linux_path(row["mask_path"])), cv2.IMREAD_GRAYSCALE)
        if (image is None or mask is None or image.shape[:2] != (590, 1640)
                or mask.shape != (590, 1640)):
            raise RuntimeError("Z2 training image/mask decode mismatch")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (800, 288), interpolation=cv2.INTER_AREA)
        target = cv2.resize(mask, (800, 288), interpolation=cv2.INTER_AREA)
        image = image.astype(np.float32) / 255.0
        target = target.astype(np.float32) / 255.0
        if self.augment:
            if random.random() < .5:
                image, target = image[:, ::-1], target[:, ::-1]
            brightness = random.uniform(.85, 1.15)
            image = np.clip(image * brightness, 0, 1)
        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        target = np.ascontiguousarray(target[None])
        return torch.from_numpy(image), torch.from_numpy(target)


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    numerator = 2 * (prob * target).sum(dim=(1, 2, 3)) + 1
    denominator = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1
    return (1 - numerator / denominator).mean()


def train(protocol_path: Path, dataset_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("Z2 training output exists; use new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-z1b-rgb-roadline-pilot-protocol-v1"
            or dataset.get("status") != "FROZEN_FOR_TRAINING"
            or dataset.get("protocol_sha256") != sha(protocol_path)
            or dataset.get("counts") != {"train": 240, "validation": 120}
            or not torch.cuda.is_available()):
        raise RuntimeError("Z2 training source/GPU gate mismatch")
    plan = protocol["training_plan"]
    if (plan != {"architecture": "small U-Net from scratch", "input_width": 800,
                 "input_height": 288, "seed": 17, "max_epochs": 20,
                 "batch_size": 8, "loss": "BCE plus soft Dice",
                 "checkpoint_selection": "validation per-side proposal recall then false-candidate count",
                 "validation_split_unit": "route, not frame", "new_run_id_on_retry": True}):
        raise RuntimeError("Z2 training plan drift")
    rows = dataset["records"]
    routes = {split: {(r["map"], r["road_id"]) for r in rows if r["split"] == split}
              for split in ("train", "validation")}
    if routes["train"] & routes["validation"]:
        raise RuntimeError("Z2 route leakage")
    for row in rows:
        for key in ("rgb", "mask"):
            if sha(linux_path(row[key + "_path"])) != row[key + "_sha256"]:
                raise RuntimeError("Z2 data hash mismatch")
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = SmallUNet().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([12.0], device="cuda"))
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validation"]
    training = DataLoader(RoadLineDataset(train_rows, augment=True), batch_size=8,
                          shuffle=True, num_workers=2, pin_memory=True,
                          generator=torch.Generator().manual_seed(17))
    validation = DataLoader(RoadLineDataset(val_rows, augment=False), batch_size=8,
                            shuffle=False, num_workers=2, pin_memory=True)
    output_dir.mkdir(parents=True)
    config = {"schema": "quan-z2-training-config-v1", "protocol_sha256": sha(protocol_path),
              "dataset_sha256": sha(dataset_path), "seed": 17, "epochs": 20,
              "batch_size": 8, "input_wh": [800, 288], "optimizer": "AdamW",
              "learning_rate": 1e-3, "weight_decay": 1e-4,
              "loss": "BCEWithLogits(pos_weight=12) + soft Dice",
              "augmentation": "horizontal flip p=.5, brightness uniform .85..1.15",
              "checkpoint_selection": "later by validation proposal recall only",
              "model_parameters": sum(p.numel() for p in model.parameters()),
              "predictor_inputs": ["RGB"], "warning_enabled": False}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n",
                                             encoding="utf-8")
    started = time.monotonic()
    metrics = []
    status = "INCOMPLETE"
    try:
        for epoch in range(1, 21):
            if time.monotonic() - started >= 7200:
                status = "INCOMPLETE_TIME_CAP"
                break
            model.train()
            losses = []
            for image, target in training:
                image, target = image.cuda(non_blocking=True), target.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(image)
                loss = bce(logits, target) + dice_loss(logits, target)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            model.eval()
            val_losses = []
            with torch.no_grad():
                for image, target in validation:
                    image, target = image.cuda(non_blocking=True), target.cuda(non_blocking=True)
                    logits = model(image)
                    val_losses.append((bce(logits, target) + dice_loss(logits, target)).item())
            checkpoint = output_dir / f"epoch_{epoch:02d}.pt"
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "seed": 17,
                        "config_sha256": sha(output_dir / "config.json"),
                        "dataset_sha256": sha(dataset_path)}, checkpoint)
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                   "validation_loss_diagnostic_only": float(np.mean(val_losses)),
                   "checkpoint_path": str(checkpoint),
                   "checkpoint_sha256": sha(checkpoint),
                   "elapsed_seconds": time.monotonic()-started}
            metrics.append(row)
            print(json.dumps(row), flush=True)
        if len(metrics) == 20:
            status = "TRAINING_COMPLETE_SELECTION_PENDING"
    finally:
        report = {"schema": "quan-z2-binary-roadline-training-v1",
                  "status": status,
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "protocol_sha256": sha(protocol_path),
                  "dataset_sha256": sha(dataset_path),
                  "config_sha256": sha(output_dir / "config.json"),
                  "script_sha256": sha(Path(__file__)),
                  "model_script_sha256": sha(Path(__file__).with_name(
                      "quan_z_roadline_model.py")),
                  "epochs_completed": len(metrics),
                  "elapsed_seconds": time.monotonic()-started,
                  "gpu": torch.cuda.get_device_name(0),
                  "torch": torch.__version__, "metrics": metrics,
                  "checkpoint_frozen": False, "warning_enabled": False}
        (output_dir / "training_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = train(args.protocol, args.dataset, args.output_dir)
    print(json.dumps({"status": result["status"], "epochs": result["epochs_completed"],
                      "elapsed_seconds": result["elapsed_seconds"]}))
    return 0 if result["status"] == "TRAINING_COMPLETE_SELECTION_PENDING" else 2


if __name__ == "__main__":
    raise SystemExit(main())
