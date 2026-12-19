"""Generate a clip with spoken dialogue and a mouth that moves with it.

    python scripts/voice_and_lipsync.py --prompt "a woman speaks to camera" \
        --dialogue "You should have left when you had the chance." \
        --output genyx/samples/dialogue.mp4

The mouth is driven by the loudness of the speech, not by the phoneme that
was spoken -- eSpeak NG does not publish per-phoneme timings -- so this is
an approximation of lip-sync and is labelled as such wherever it appears.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genyx import audio as genyx_audio  # noqa: E402
from genyx.media import write_video  # noqa: E402


def sample_clip(prompt: str, output: Path, steps: int, frames: int, fps: int) -> Path:
    """Run the real sampler to produce the clip the dialogue is added to."""

    command = [
        sys.executable,
        "-m",
        "genyx.sample",
        "--prompt",
        prompt,
        "--output",
        str(output),
        "--steps",
        str(steps),
        "--frames",
        str(frames),
        "--fps",
        str(fps),
    ]
    subprocess.run(command, check=True, cwd=str(Path(__file__).resolve().parents[1]))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="a person speaking to the camera")
    parser.add_argument("--dialogue", required=True, help="the line to speak")
    parser.add_argument("--existing", default=None, help="use this clip instead of sampling")
    parser.add_argument("--output", default="genyx/samples/dialogue.mp4")
    parser.add_argument("--voice", default="en-us+m3")
    parser.add_argument("--speed", type=int, default=165)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--strength", type=float, default=0.35)
    args = parser.parse_args()

    if not genyx_audio.espeak_available():
        raise SystemExit("espeak-ng is not installed; install it for spoken dialogue")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "dialogue.wav"

        if not genyx_audio.synthesize_speech(
            args.dialogue, wav_path, voice=args.voice, speed=args.speed
        ):
            raise SystemExit("speech synthesis failed")

        duration = genyx_audio.audio_duration(wav_path)
        print(f"[genyx] speech: {duration:.2f}s of audio from '{args.dialogue}'")

        if args.existing:
            source = Path(args.existing)
        else:
            source = sample_clip(args.prompt, Path(tmp) / "clip.mp4", args.steps, args.frames, args.fps)

        frames, rate = genyx_audio.decode_video(source)
        fps = args.fps if rate <= 0 else round(rate)
        print(f"[genyx] clip: {frames.shape[0]} frames at {fps} fps")

        # If the line is longer than the clip, hold the last frame rather than
        # cutting the dialogue off mid-sentence.
        needed = int(np.ceil(duration * fps))
        if needed > frames.shape[0]:
            padding = np.repeat(frames[-1:], needed - frames.shape[0], axis=0)
            frames = np.concatenate([frames, padding], axis=0)
            print(f"[genyx] held the last frame for {needed - frames.shape[0]} frames")

        envelope = genyx_audio.speech_envelope(wav_path, frames.shape[0], fps)
        speaking = int((envelope > 0.02).sum())
        print(f"[genyx] {speaking}/{frames.shape[0]} frames have speech energy")

        moving = genyx_audio.apply_lip_motion(frames, envelope, strength=args.strength)
        changed = int((np.abs(moving.astype(np.int16) - frames.astype(np.int16)).sum(axis=(1, 2, 3)) > 0).sum())
        print(f"[genyx] mouth moved on {changed} frames")

        silent = write_video(output, moving, fps=fps)
        final = Path(output).with_name(output.stem + "_voiced.mp4")

        if not genyx_audio.mux_audio(silent, wav_path, final):
            raise SystemExit("audio muxing failed")

    print(f"[genyx] wrote {final}")

    import av

    with av.open(str(final)) as container:
        kinds = [stream.type for stream in container.streams]
    print(f"[genyx] streams: {kinds}")


if __name__ == "__main__":
    main()
