"""Export first three seconds of audio for sessions without a confirmed tone.

WAV and spectrogram are for human review, not automatic beep confirmation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np


def unverified_sessions(report: dict) -> list[str]:
    return [row["session"] for row in report["sessions"]
            if row["tone_candidate"]["onset_video_ms"] is None]


def spectrogram(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    size, hop = 512, 128
    if len(samples) < size:
        raise ValueError("Audio is too short for spectrogram")
    windows = np.stack([samples[i:i + size] for i in range(0, len(samples) - size + 1, hop)])
    power = np.abs(np.fft.rfft(windows * np.hanning(size), axis=1)).T
    max_bin = round(4000 * size / sample_rate)
    db = 20 * np.log10(np.maximum(power[:max_bin + 1], 1e-5))
    hi = float(np.percentile(db, 99))
    normalized = np.clip((db - (hi - 65)) * 255 / 65, 0, 255).astype(np.uint8)
    scaled = cv2.resize(normalized[::-1], (1200, 500), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    canvas = cv2.copyMakeBorder(color, 36, 30, 52, 10, cv2.BORDER_CONSTANT, value=(10, 10, 10))
    cv2.putText(canvas, "Audio 0-3 s, 0-4 kHz; inspect 1.2/2.4 kHz tone manually",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    for frequency in (1200, 2400):
        y = 36 + round(500 * (1 - frequency / 4000))
        cv2.line(canvas, (52, y), (1252, y), (255, 255, 255), 1)
        cv2.putText(canvas, f"{frequency}", (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(qc_path: Path, raw: Path, out: Path) -> dict:
    report = json.loads(qc_path.read_text(encoding="utf-8"))
    sessions = unverified_sessions(report)
    out.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for session in sessions:
        if not re.fullmatch(r"20261004_\d{6}", session):
            raise ValueError(f"Unexpected session id: {session}")
        video = raw / "Movies" / "LaneTeach" / f"LaneTeach_{session}.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
        wav = out / f"{session}_first3s.wav"
        png = out / f"{session}_spectrogram.png"
        if not wav.exists():
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(video),
                            "-vn", "-sn", "-dn", "-t", "3", "-ac", "1", "-ar", "16000",
                            "-c:a", "pcm_s16le", str(wav)], check=True, capture_output=True, text=True)
        with wave.open(str(wav), "rb") as stream:
            if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
                raise ValueError(f"Unexpected WAV format: {wav}")
            rate = stream.getframerate()
            audio = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        if not png.exists():
            ok, encoded = cv2.imencode(".png", spectrogram(audio, rate))
            if not ok:
                raise RuntimeError(f"Could not encode {png}")
            png.write_bytes(encoded.tobytes())
        artifacts.append({"session": session, "wav": str(wav), "wav_sha256": digest(wav),
                          "spectrogram": str(png), "spectrogram_sha256": digest(png),
                          "audio_duration_s": round(len(audio) / rate, 3), "human_confirmed": False})
    result = {"schema": "a73-beep-human-review-v1", "source_qc": str(qc_path),
              "unverified_sessions": len(sessions), "artifacts": artifacts,
              "note": "Do not infer beep onset from this export without listening/inspection."}
    (out / "review_manifest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qc", "raw", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.qc, args.raw, args.out)
    print(json.dumps({"unverified_sessions": result["unverified_sessions"],
                      "exported": len(result["artifacts"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
