"""Speech, mouth motion and audio muxing.

Section 13 of the programme asks for audio, dialogue and lip-sync. This
module does the part that can be done honestly on a CPU box with no GPU:

* `synthesize_speech` turns a line of dialogue into a WAV with the local
  eSpeak NG voice.
* `speech_envelope` reduces that WAV to one loudness number per video
  frame.
* `apply_lip_motion` opens and closes the mouth region of every frame in
  step with that envelope.
* `mux_audio` puts the dialogue into the MP4 as a real audio stream.

What this is not: it is not phoneme-level viseme mapping. eSpeak NG does
not publish per-phoneme timings, so the mouth is driven by loudness
rather than by the phoneme that was spoken. The motion is aligned with
the audio -- frame `t` is driven by the audio at time `t/fps` -- but it is
an approximation of lip-sync, not a talking-head model. The distinction
matters, so it is stated here, in the studio, and in the tests.

Everything degrades cleanly: if eSpeak NG is missing, `synthesize_speech`
returns False and the caller keeps the silent clip.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

ESPEAK = "espeak-ng"

# Where the mouth sits in a head-and-shoulders frame, as fractions of the
# frame width and height. A caller that knows the framing can override it.
DEFAULT_MOUTH_BOX = (0.42, 0.62, 0.58, 0.78)


def espeak_available() -> bool:
    """True when a local eSpeak NG binary can be used for speech."""

    return shutil.which(ESPEAK) is not None


def synthesize_speech(
    text: str,
    wav_path: str | Path,
    voice: str = "en-us+m3",
    speed: int = 175,
    pitch: int = 50,
) -> bool:
    """Speak `text` into `wav_path`. Returns False if no voice is available.

    The voice is written to the file, never to stdout, so the raw audio
    never travels through a shell argument list.
    """

    text = (text or "").strip()
    if not text or not espeak_available():
        return False

    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        ESPEAK,
        "-v",
        voice,
        "-s",
        str(int(speed)),
        "-p",
        str(int(pitch)),
        "-w",
        str(wav_path),
        "--",
        text,
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return False

    return completed.returncode == 0 and wav_path.exists()


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a mono or multi-channel WAV into float samples in [-1, 1]."""

    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())

    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    return data, rate


def speech_envelope(
    wav_path: str | Path,
    frames: int,
    fps: int,
) -> np.ndarray:
    """One loudness value per video frame, in [0, 1].

    The audio is resampled by taking the mean of the samples that fall
    inside each frame's time window, then the whole track is scaled so the
    loudest frame is 1.0. Silent parts give exactly 0.
    """

    frames = max(int(frames), 1)
    fps = max(int(fps), 1)
    samples, rate = read_wav(wav_path)

    if samples.size == 0:
        return np.zeros(frames, dtype=np.float32)

    per_frame = max(int(rate / fps), 1)
    usable = (samples.size // per_frame) * per_frame
    if usable == 0:
        return np.zeros(frames, dtype=np.float32)

    blocks = samples[:usable].reshape(-1, per_frame)
    energy = np.sqrt((blocks**2).mean(axis=1))

    envelope = np.zeros(frames, dtype=np.float32)
    count = min(frames, energy.shape[0])
    envelope[:count] = energy[:count]

    peak = float(envelope.max())
    if peak > 1e-6:
        envelope = envelope / peak

    return envelope


def apply_lip_motion(
    frames: np.ndarray,
    envelope: np.ndarray,
    box: tuple[float, float, float, float] = DEFAULT_MOUTH_BOX,
    strength: float = 0.35,
) -> np.ndarray:
    """Open and close the mouth region of each frame in step with speech.

    `frames` is (T, H, W, 3) uint8. The region inside `box` -- fractions
    of width and height -- is stretched vertically about its own centre by
    up to `strength` (25% by default), which is what a jaw does when it
    opens. Frames where the envelope is zero are left untouched.
    """

    video = np.asarray(frames)
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError("frames must be (T, H, W, 3)")
    if envelope is None or len(envelope) == 0:
        return video.copy()

    out = video.copy()
    count = min(video.shape[0], len(envelope))
    height, width = video.shape[1], video.shape[2]

    x0 = int(round(max(0.0, min(box[0], box[2])) * width))
    x1 = int(round(max(0.0, max(box[0], box[2])) * width))
    y0 = int(round(max(0.0, min(box[1], box[3])) * height))
    y1 = int(round(max(0.0, max(box[1], box[3])) * height))

    x0, x1 = max(0, min(x0, width - 1)), max(1, min(x1, width))
    y0, y1 = max(0, min(y0, height - 1)), max(1, min(y1, height))

    if x1 <= x0 or y1 <= y0:
        return out

    region_height = y1 - y0
    centre = (y0 + y1) / 2.0

    for index in range(count):
        opening = float(envelope[index]) * float(strength)
        if opening <= 1e-4:
            continue

        half = region_height / 2.0 * (1.0 + opening)
        top = int(round(centre - half))
        bottom = int(round(centre + half))
        # The jaw opens past the mouth box -- the chin moves with it -- but
        # never past the edge of the frame.
        top = max(0, min(top, height - 2))
        bottom = max(top + 1, min(bottom, height - 1))

        src = out[index, y0:y1, x0:x1]
        target = out[index, top:bottom, x0:x1]
        if src.shape[0] == target.shape[0]:
            continue

        # Sample the source region onto the stretched target row by row.
        positions = np.linspace(0, src.shape[0] - 1, target.shape[0])
        lower = np.floor(positions).astype(int)
        upper = np.minimum(lower + 1, src.shape[0] - 1)
        weight = (positions - lower).astype(np.float32)[:, None, None]
        target[:] = (
            src[lower] * (1.0 - weight) + src[upper] * weight
        ).astype(np.uint8)

    return out


def decode_video(path: str | Path) -> tuple[np.ndarray, float]:
    """Decode a video file into (T, H, W, 3) uint8 frames and its frame rate."""

    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate or 24.0)
        decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]

    if not decoded:
        raise ValueError(f"no frames decoded from {path}")

    return np.stack(decoded), rate


def mux_audio(
    video_path: str | Path,
    wav_path: str | Path,
    out_path: str | Path,
) -> bool:
    """Write the clip again with the WAV as an AAC track. True on success.

    The video is re-encoded rather than copied: PyAV's stream-copy path
    refuses to attach an audio stream to a copied video stream, and
    re-encoding keeps the timing of the two tracks under our control.
    """

    import av

    samples, rate = read_wav(wav_path)
    if samples.size == 0:
        return False

    frames, fps = decode_video(video_path)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with av.open(str(out_path), "w") as target:
            video_stream = target.add_stream("h264", rate=max(round(fps), 1))
            video_stream.width = frames.shape[2]
            video_stream.height = frames.shape[1]
            video_stream.pix_fmt = "yuv420p"

            audio_stream = target.add_stream("aac", rate=rate)

            for pixels in frames:
                image = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                for packet in video_stream.encode(image):
                    target.mux(packet)
            for packet in video_stream.encode(None):
                target.mux(packet)

            chunk = 1024
            for start in range(0, len(pcm), chunk):
                block = pcm[start : start + chunk]
                frame = av.AudioFrame.from_ndarray(
                    block.reshape(1, -1), format="s16", layout="mono"
                )
                frame.sample_rate = rate
                frame.pts = start
                for packet in audio_stream.encode(frame):
                    target.mux(packet)
            for packet in audio_stream.encode(None):
                target.mux(packet)
    except Exception:
        return False

    return out_path.exists() and out_path.stat().st_size > 0


def audio_duration(wav_path: str | Path) -> float:
    """Length of the WAV in seconds."""

    samples, rate = read_wav(wav_path)
    if rate <= 0:
        return 0.0
    return float(samples.size) / float(rate)


def add_dialogue(
    video_path: str | Path,
    dialogue: str,
    out_path: str | Path,
    fps: float | None = None,
    voice: str = "en-us+m3",
    speed: int = 165,
    strength: float = 0.35,
) -> dict:
    """Give the clip a spoken line and a mouth that moves with it.

    Returns a report: how long the speech is, how many frames carry
    speech energy, how many frames the mouth moved on, and the path of
    the finished file. If no voice is available the original clip is
    returned untouched and the report says why.
    """

    import tempfile

    from .media import write_video

    dialogue = (dialogue or "").strip()
    report: dict[str, object] = {
        "path": str(video_path),
        "speech_seconds": 0.0,
        "speaking_frames": 0,
        "moved_frames": 0,
        "voice": voice,
        "lip_sync": "loudness-driven approximation, not phoneme-aligned",
    }

    if not dialogue:
        report["error"] = "no dialogue given"
        return report

    if not espeak_available():
        report["error"] = "espeak-ng is not installed, so there is no voice"
        return report

    video_path = Path(video_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames, rate = decode_video(video_path)
    fps = float(fps) if fps else (rate or 12.0)

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "dialogue.wav"
        if not synthesize_speech(dialogue, wav_path, voice=voice, speed=speed):
            report["error"] = "speech synthesis failed"
            return report

        seconds = audio_duration(wav_path)
        report["speech_seconds"] = round(seconds, 3)

        needed = int(np.ceil(seconds * fps))
        if needed > frames.shape[0]:
            padding = np.repeat(frames[-1:], needed - frames.shape[0], axis=0)
            frames = np.concatenate([frames, padding], axis=0)

        envelope = speech_envelope(wav_path, frames.shape[0], fps)
        report["speaking_frames"] = int((envelope > 0.02).sum())

        moving = apply_lip_motion(frames, envelope, strength=strength)
        difference = np.abs(
            moving.astype(np.int16) - frames.astype(np.int16)
        ).sum(axis=(1, 2, 3))
        report["moved_frames"] = int((difference > 0).sum())

        silent = out_path.with_name(out_path.stem + "_silent.mp4")
        write_video(silent, moving, fps=max(round(fps), 1))

        if not mux_audio(silent, wav_path, out_path):
            report["error"] = "audio muxing failed"
            return report

        silent.unlink(missing_ok=True)

    report["path"] = str(out_path)
    return report
