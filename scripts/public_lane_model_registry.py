"""Download and record provenance for public pretrained lane models."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Sequence
from urllib.request import Request, urlopen
from zipfile import ZipFile


@dataclass(frozen=True)
class PublicLaneModel:
    model_id: str
    family: str
    dataset: str
    repository_url: str
    repository_revision: str
    license_spdx: str
    checkpoint_url: str
    download_name: str
    checkpoint_name: str
    archive_member_pattern: str | None = None


PUBLIC_LANE_MODELS = (
    PublicLaneModel(
        model_id="clrnet-dla34-culane",
        family="clrnet",
        dataset="CULane",
        repository_url="https://github.com/Turoad/CLRNet.git",
        repository_revision="7269e9d1c1c650343b6c7febb8e764be538b1aed",
        license_spdx="Apache-2.0",
        checkpoint_url="https://github.com/Turoad/CLRNet/releases/download/models/culane_dla34.pth.zip",
        download_name="culane_dla34.pth.zip",
        checkpoint_name="culane_dla34.pth",
        archive_member_pattern=r"(^|/)culane_dla34\.pth$",
    ),
    PublicLaneModel(
        model_id="ufldv2-r34-culane",
        family="ufldv2",
        dataset="CULane",
        repository_url="https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2.git",
        repository_revision="c903880678454dfd9b55a63022368db05c00bc6d",
        license_spdx="MIT",
        checkpoint_url="https://drive.google.com/uc?id=1AjnvAD3qmqt_dGPveZJsLZ1bOyWv62Yj",
        download_name="ufldv2_culane_res34.pth",
        checkpoint_name="ufldv2_culane_res34.pth",
    ),
    PublicLaneModel(
        model_id="ufldv2-r34-curvelanes",
        family="ufldv2",
        dataset="CurveLanes",
        repository_url="https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2.git",
        repository_revision="c903880678454dfd9b55a63022368db05c00bc6d",
        license_spdx="MIT",
        checkpoint_url="https://drive.google.com/uc?id=1O1kPSr85Icl2JbwV3RBlxWZYhLEHo8EN",
        download_name="ufldv2_curvelanes_res34.pth",
        checkpoint_name="ufldv2_curvelanes_res34.pth",
    ),
    PublicLaneModel(
        model_id="laneatt-r34-culane",
        family="laneatt",
        dataset="CULane",
        repository_url="https://github.com/lucastabelini/LaneATT.git",
        repository_revision="2f8583ba14eccba05e6779668bc3a38bc751984a",
        license_spdx="MIT",
        checkpoint_url="https://drive.google.com/uc?id=1R638ou1AMncTCRvrkQY6I-11CPwZy23T",
        download_name="laneatt_experiments.zip",
        checkpoint_name="laneatt_r34_culane.pt",
        archive_member_pattern=r"(^|/)laneatt_r34_culane/models/model_[0-9]+\.pt$",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_registry(models: Sequence[PublicLaneModel]) -> None:
    seen: set[str] = set()
    for model in models:
        if model.model_id in seen:
            raise ValueError(f"duplicate model_id: {model.model_id}")
        seen.add(model.model_id)
        if not re.fullmatch(r"[0-9a-f]{40}", model.repository_revision):
            raise ValueError(f"invalid repository revision: {model.model_id}")
        if not model.repository_url.startswith("https://") or not model.checkpoint_url.startswith("https://"):
            raise ValueError(f"non-HTTPS source: {model.model_id}")
        if model.license_spdx not in {"Apache-2.0", "MIT"}:
            raise ValueError(f"unsupported or unknown license: {model.model_id}")


def artifact_record(model: PublicLaneModel, checkpoint: str | Path) -> dict[str, Any]:
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"empty checkpoint: {path}")
    return {
        **asdict(model),
        "checkpoint_path": str(path.resolve()),
        "bytes": size,
        "sha256": _sha256(path),
        "human_verified": False,
        "release_class": "public-pretrained/machine-provisional",
    }


def write_download_receipt(records: Sequence[dict[str, Any]], output: str | Path) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "PASS",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "human_verified": False,
        "release_class": "public-pretrained/machine-provisional",
        "models": list(records),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    if "drive.google.com" in url:
        subprocess.run([sys.executable, "-m", "gdown", url, "-O", str(temporary)], check=True)
    else:
        request = Request(url, headers={"User-Agent": "FA26AI71-public-lane-model-downloader"})
        with urlopen(request, timeout=120) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise ValueError(f"download produced an empty artifact: {url}")
    temporary.replace(output)


def _extract_checkpoint(model: PublicLaneModel, download: Path, checkpoint_root: Path) -> Path:
    output = checkpoint_root / model.checkpoint_name
    output.parent.mkdir(parents=True, exist_ok=True)
    if model.archive_member_pattern is None:
        shutil.copy2(download, output)
        return output
    with ZipFile(download) as archive:
        matches = [name for name in archive.namelist() if re.search(model.archive_member_pattern, name)]
        if not matches:
            raise ValueError(f"checkpoint member not found for {model.model_id}")
        member = sorted(matches)[-1]
        with archive.open(member) as source, output.open("wb") as destination:
            shutil.copyfileobj(source, destination)
    return output


def _clone_repository(model: PublicLaneModel, repository_root: Path) -> Path:
    name = model.repository_url.removesuffix(".git").rsplit("/", 1)[-1]
    path = repository_root / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--filter=blob:none", model.repository_url, str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "fetch", "--depth", "1", "origin", model.repository_revision], check=True)
    subprocess.run(["git", "-C", str(path), "checkout", "--detach", model.repository_revision], check=True)
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != model.repository_revision:
        raise ValueError(f"repository revision mismatch for {model.model_id}")
    return path


def acquire_models(
    models: Sequence[PublicLaneModel],
    *,
    download_root: Path,
    checkpoint_root: Path,
    repository_root: Path,
    receipt_path: Path,
) -> dict[str, Any]:
    validate_registry(models)
    records = []
    cloned: set[tuple[str, str]] = set()
    for model in models:
        repo_key = (model.repository_url, model.repository_revision)
        if repo_key not in cloned:
            _clone_repository(model, repository_root)
            cloned.add(repo_key)
        download = download_root / model.download_name
        if not download.is_file():
            _download(model.checkpoint_url, download)
        checkpoint = _extract_checkpoint(model, download, checkpoint_root)
        records.append(artifact_record(model, checkpoint))
    write_download_receipt(records, receipt_path)
    return {"models": len(records), "receipt": str(receipt_path.resolve()), "status": "PASS"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--model", action="append", choices=[model.model_id for model in PUBLIC_LANE_MODELS])
    return parser


def emit_json(value: Any, *, stream: Any = None) -> None:
    stream = sys.stdout if stream is None else stream
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
    stream.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    selected = [model for model in PUBLIC_LANE_MODELS if not args.model or model.model_id in args.model]
    result = acquire_models(
        selected,
        download_root=args.download_root,
        checkpoint_root=args.checkpoint_root,
        repository_root=args.repository_root,
        receipt_path=args.receipt,
    )
    emit_json(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
