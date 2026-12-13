"""Tests for the speech, mouth-motion and audio-muxing path.

These cover the honest limits of the implementation as well as the happy
path: the mouth is driven by loudness, so a silent frame must not move, and
the module must fail cleanly when no voice is installed.
"""

from __future__ import annotations

import os
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from honey import audio as honey_audio
from honey.media import write_video


class SpeechSynthesisTests(unittest.TestCase):
    def test_espeak_availability_is_reported(self):
        self.assertIsInstance(honey_audio.espeak_available(), bool)

    @unittest.skipUnless(honey_audio.espeak_available(), "espeak-ng not installed")
    def test_synthesis_produces_readable_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "line.wav"
            self.assertTrue(
                honey_audio.synthesize_speech("You should have left.", wav_path)
            )
            self.assertTrue(wav_path.exists())

            samples, rate = honey_audio.read_wav(wav_path)
            self.assertGreater(samples.size, 0)
            self.assertGreater(rate, 0)
            self.assertGreater(float(np.abs(samples).max()), 0.01)

    def test_empty_text_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "none.wav"
            self.assertFalse(honey_audio.synthesize_speech("   ", wav_path))

    def test_silence_envelope_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "silence.wav"
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(22050)
                handle.writeframes(b"\x00\x00" * 22050)

            envelope = honey_audio.speech_envelope(wav_path, frames=10, fps=12)
            self.assertEqual(len(envelope), 10)
            self.assertAlmostEqual(float(np.abs(envelope).max()), 0.0)


class LipMotionTests(unittest.TestCase):
    def _frames(self, count=12, height=64, width=64):
        rng = np.random.default_rng(0)
        return rng.integers(0, 255, size=(count, height, width, 3), dtype=np.uint8)

    def test_silent_frames_are_untouched(self):
        frames = self._frames()
        envelope = np.zeros(frames.shape[0], dtype=np.float32)
        out = honey_audio.apply_lip_motion(frames, envelope)
        self.assertTrue(np.array_equal(out, frames))

    def test_speaking_frames_change_inside_the_mouth_box(self):
        frames = self._frames()
        envelope = np.ones(frames.shape[0], dtype=np.float32)
        out = honey_audio.apply_lip_motion(frames, envelope, strength=0.4)

        self.assertFalse(np.array_equal(out, frames))
        difference = np.abs(out.astype(np.int16) - frames.astype(np.int16)).sum(axis=(1, 2, 3))
        self.assertTrue((difference > 0).any())

    def test_motion_is_confined_to_the_mouth_region(self):
        frames = self._frames()
        envelope = np.ones(frames.shape[0], dtype=np.float32)
        out = honey_audio.apply_lip_motion(frames, envelope, box=(0.42, 0.62, 0.58, 0.78))

        # A pixel far from the mouth must be byte-identical.
        self.assertTrue(np.array_equal(out[:, :10, :10, :], frames[:, :10, :10, :]))

    def test_envelope_length_matches_frame_count(self):
        frames = self._frames(count=8)
        envelope = np.linspace(0, 1, 8).astype(np.float32)
        out = honey_audio.apply_lip_motion(frames, envelope)
        self.assertEqual(out.shape, frames.shape)

    def test_bad_frame_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            honey_audio.apply_lip_motion(np.zeros((4, 4, 3), dtype=np.uint8), np.zeros(4))


class MuxingTests(unittest.TestCase):
    def test_audio_is_muxed_into_the_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "clip.mp4"
            frames = np.full((8, 32, 32, 3), 90, dtype=np.uint8)
            write_video(video_path, frames, fps=8)

            wav_path = Path(tmp) / "line.wav"
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(22050)
                handle.writeframes(np.zeros(2205, dtype="<i2").tobytes())

            out_path = Path(tmp) / "clip_voiced.mp4"
            self.assertTrue(honey_audio.mux_audio(video_path, wav_path, out_path))
            self.assertTrue(out_path.exists())

            import av

            with av.open(str(out_path)) as container:
                kinds = [stream.type for stream in container.streams]
            self.assertIn("audio", kinds)
            self.assertIn("video", kinds)

    def test_decode_returns_frames_and_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "clip.mp4"
            frames = np.full((6, 16, 16, 3), 40, dtype=np.uint8)
            write_video(video_path, frames, fps=6)

            decoded, rate = honey_audio.decode_video(video_path)
            self.assertEqual(decoded.shape, (6, 16, 16, 3))
            self.assertAlmostEqual(rate, 6.0, places=1)

    def test_muxing_without_audio_returns_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "clip.mp4"
            frames = np.full((4, 16, 16, 3), 10, dtype=np.uint8)
            write_video(video_path, frames, fps=4)

            wav_path = Path(tmp) / "empty.wav"
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(22050)

            self.assertFalse(
                honey_audio.mux_audio(video_path, wav_path, Path(tmp) / "out.mp4")
            )


class DialogueTests(unittest.TestCase):
    @unittest.skipUnless(honey_audio.espeak_available(), "espeak-ng not installed")
    def test_dialogue_is_added_to_a_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "clip.mp4"
            rng = np.random.default_rng(1)
            frames = rng.integers(0, 255, size=(24, 32, 32, 3), dtype=np.uint8)
            write_video(video_path, frames, fps=12)

            out_path = Path(tmp) / "clip_voiced.mp4"
            report = honey_audio.add_dialogue(
                video_path, "You should have left.", out_path, fps=12
            )

            self.assertNotIn("error", report)
            self.assertGreater(report["speech_seconds"], 0)
            self.assertGreater(report["speaking_frames"], 0)
            self.assertGreater(report["moved_frames"], 0)
            self.assertTrue(out_path.exists())

            import av

            with av.open(str(out_path)) as container:
                kinds = [stream.type for stream in container.streams]
            self.assertIn("audio", kinds)

    def test_dialogue_is_refused_without_a_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = honey_audio.add_dialogue(
                Path(tmp) / "missing.mp4", "  ", Path(tmp) / "out.mp4"
            )
            self.assertIn("error", report)


if __name__ == "__main__":
    unittest.main()
