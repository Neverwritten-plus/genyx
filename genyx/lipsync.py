"""Lip sync for an uploaded clip.

The mouth region of each frame is stretched in step with the loudness of a
voice track. This is a loudness-driven approximation: it opens and closes
the mouth with speech energy, not with phonemes, and the report says so.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from .audio import (
    apply_lip_motion,
    decode_video,
    mux_audio,
    speech_envelope,
)
from .media import write_video

DEFAULT_BOX = (0.3, 0.6, 0.7, 0.95)


def decode_audio_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Decode any audio stream PyAV understands into mono float samples."""

    import av

    parts: list[np.ndarray] = []
    rate = 16000
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        rate = int(stream.rate or 16000)
        for frame in container.decode(stream):
            array = frame.to_ndarray()
            if array.ndim == 2:
                array = array.mean(axis=0)
            array = np.asarray(array)
            if array.dtype == np.int16:
                array = array.astype(np.float32) / 32768.0
            elif array.dtype == np.int32:
                array = array.astype(np.float32) / 2147483648.0
            elif array.dtype == np.uint8:
                array = (array.astype(np.float32) - 128.0) / 128.0
            else:
                array = array.astype(np.float32)
            parts.append(array)

    if not parts:
        return np.zeros(0, dtype=np.float32), rate
    return np.concatenate(parts), rate


def write_wav(path: str | Path, samples: np.ndarray, rate: int) -> Path:
    import wave

    path = Path(path)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(rate))
        handle.writeframes(pcm.tobytes())
    return path


def lip_sync(
    video_path: str | Path,
    audio_path: str | Path,
    out_path: str | Path,
    strength: float = 0.35,
    box: tuple[float, float, float, float] = DEFAULT_BOX,
) -> dict:
    frames, fps = decode_video(video_path)
    fps = max(1, round(fps))
    samples, rate = decode_audio_mono(audio_path)

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = write_wav(Path(tmp) / "voice.wav", samples, rate)
        envelope = speech_envelope(wav_path, frames.shape[0], fps)
        moved = apply_lip_motion(frames, envelope, box=box, strength=strength)
        silent_path = Path(tmp) / "silent.mp4"
        write_video(silent_path, moved, fps=fps)
        ok = mux_audio(silent_path, wav_path, out_path)

    speaking = int((envelope > 1e-4).sum())
    moved_frames = int((envelope > 1e-4).sum())

    if not ok:
        raise RuntimeError("could not write the lip-synced clip")

    return {
        "path": str(out_path),
        "frames": int(frames.shape[0]),
        "fps": fps,
        "speech_seconds": round(len(samples) / max(rate, 1), 2),
        "speaking_frames": speaking,
        "moved_frames": moved_frames,
        "strength": strength,
        "lip_sync": "loudness-driven approximation, not phoneme-aligned",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync a mouth to a voice track.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--strength", type=float, default=0.35)
    parser.add_argument("--top", type=float, default=DEFAULT_BOX[0])
    parser.add_argument("--right", type=float, default=DEFAULT_BOX[1])
    parser.add_argument("--bottom", type=float, default=DEFAULT_BOX[2])
    parser.add_argument("--left", type=float, default=DEFAULT_BOX[3])
    args = parser.parse_args(argv)

    report = lip_sync(
        args.video,
        args.audio,
        args.out,
        strength=args.strength,
        box=(args.top, args.right, args.bottom, args.left),
    )
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
