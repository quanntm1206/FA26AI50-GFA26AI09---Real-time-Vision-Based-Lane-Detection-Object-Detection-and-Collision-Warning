"""VTID2 images and dashcam-style augmentation (blur, JPEG, low resolution, dark/bright, occlusion, box jitter)."""

import io
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_split(path, split):
    d = json.loads(Path(path).read_text(encoding="utf-8"))["files"]
    return sorted((f, v["label"]) for f, v in d.items() if v["split"] == split)


class DashcamDegrade:
    """Random degradations of a dashcam crop: downscale to a small box then back up, JPEG, blur (each with probability p)."""

    def __init__(self, p=0.5, min_side=(32, 112), jpeg=(20, 70)):
        self.p, self.min_side, self.jpeg = p, min_side, jpeg

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            s = random.randint(*self.min_side)
            w, h = img.size
            k = s / min(w, h)
            if k < 1:
                img = img.resize(
                    (max(1, int(w * k)), max(1, int(h * k))), Image.BILINEAR
                ).resize((w, h), Image.BILINEAR)
        if random.random() < self.p:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=random.randint(*self.jpeg))
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        if random.random() < self.p * 0.6:
            a = np.asarray(img)
            img = Image.fromarray(cv2.GaussianBlur(a, (0, 0), random.uniform(0.5, 1.8)))
        return img


def transforms(size: int, train: bool):
    norm = [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)]
    if not train:
        return T.Compose([T.Resize((size, size), antialias=True)] + norm)
    return T.Compose(
        [
            DashcamDegrade(),
            T.RandomResizedCrop(
                size, scale=(0.70, 1.0), ratio=(0.75, 1.33), antialias=True
            ),  # box jitter / partial crop
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.5, contrast=0.4, saturation=0.3, hue=0.03),
            T.RandomGrayscale(p=0.05),
        ]
        + norm
        + [T.RandomErasing(p=0.3, scale=(0.02, 0.15))]
    )


class VTID2(Dataset):
    def __init__(
        self,
        base: Path,
        items,
        classes,
        size: int,
        train: bool,
        preload_side: int = 288,
    ):
        self.items, self.cls_idx = items, {c: i for i, c in enumerate(classes)}
        self.tf = transforms(size, train)
        self.imgs = []
        for f, _ in items:  # small dataset: keep decoded, downsized images in memory
            im = Image.open(base / f).convert("RGB")
            k = preload_side / max(im.size)
            if k < 1:
                im = im.resize((int(im.width * k), int(im.height * k)), Image.BILINEAR)
            self.imgs.append(im)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.tf(self.imgs[i]), self.cls_idx[self.items[i][1]]

    def labels(self):
        return np.array([self.cls_idx[c] for _, c in self.items])
