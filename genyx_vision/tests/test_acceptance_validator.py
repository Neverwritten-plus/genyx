"""Tests for the evidence validator.

These tests are the CPU-side half of the acceptance test: they check that
the validator accepts a genuine GPU run and rejects every failure mode that
would otherwise be waved through — missing clips, a still image, noise,
inconsistent frames and a prompt-agnostic model.
"""

import json
import tempfile
import unittest
from pathlib import Path

from genyx_vision.acceptance import check_report, check_tuning


def make_report(**overrides) -> dict:
    report = {
        "preset": "wan-1.3b-t2v",
        "suite": "standard",
        "tag": "baseline",
        "seeds": [0],
        "resolution": [832, 480],
        "frames": 49,
        "precision": "float16",
        "quality": {
            "clips": 6,
            "mean_clip_score": 0.28,
            "mean_temporal_consistency": 0.93,
            "mean_motion": 6.4,
            "mean_sharpness": 9.1,
            "retrieval_correct": 5,
            "retrieval_accuracy": "5/6",
            "chance_retrieval": "1/6",
            "distinct_prompts": 6,
        },
        "clips": [
            {
                "prompt": f"prompt {index}",
                "seed": 0,
                "path": f"clip_{index}.mp4",
                "metrics": {},
                "resources": {"frames": 49, "peak_vram_gb": 11.2},
            }
            for index in range(6)
        ],
    }
    report.update(overrides)
    return report


class AcceptanceChecksTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for index in range(6):
            (self.dir / f"clip_{index}.mp4").write_bytes(b"\x00" * 1024)
        self.report = make_report()

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_real_run_passes(self):
        result = check_report(self.report, self.dir / "report.json")
        self.assertTrue(result.passed, result.failures)
        self.assertEqual(len(result.criteria), 9)

    def test_missing_clips_fail(self):
        (self.dir / "clip_0.mp4").unlink()
        result = check_report(self.report, self.dir / "report.json")
        self.assertFalse(result.passed)
        self.assertIn("clips_on_disk", [c.name for c in result.failures])

    def test_an_empty_clip_fails(self):
        (self.dir / "clip_0.mp4").write_bytes(b"")
        result = check_report(self.report, self.dir / "report.json")
        self.assertFalse(result.passed)
        self.assertIn("clips_on_disk", [c.name for c in result.failures])

    def test_a_still_image_fails(self):
        self.report["quality"]["mean_motion"] = 0.0
        result = check_report(self.report, self.dir / "report.json")
        self.assertFalse(result.passed)
        self.assertIn("moves", [c.name for c in result.failures])

    def test_a_blank_output_fails(self):
        self.report["quality"]["mean_sharpness"] = 0.0
        result = check_report(self.report, self.dir / "report.json")
        self.assertFalse(result.passed)
        self.assertIn("sharp", [c.name for c in result.failures])

    def test_a_flickering_output_fails(self):
        self.report["quality"]["mean_temporal_consistency"] = 0.2
        result = check_report(self.report, self.dir / "report.json")
        self.assertFalse(result.passed)
        self.assertIn("temporally_consistent", [c.name for c in result.failures])

    def test_a_prompt_agnostic_model_fails(self):
        self.report["quality"]["retrieval_correct"] = 0
        result = check_report(self.report, self.dir / "report.json")
        self.assertFalse(result.passed)
        self.assertIn("above_chance_retrieval", [c.name for c in result.failures])

    def test_a_cpu_run_fails(self):
        self.report["precision"] = "float32"
        result = check_report(self.report, self.dir / "report.json")
        self.assertFalse(result.passed)
        self.assertIn("gpu_run", [c.name for c in result.failures])

    def test_no_clips_fails(self):
        self.report["clips"] = []
        result = check_report(self.report, self.dir / "report.json")
        self.assertFalse(result.passed)
        self.assertIn("clips_produced", [c.name for c in result.failures])

    def test_the_report_is_serialisable(self):
        result = check_report(self.report, self.dir / "report.json")
        json.dumps(result.as_dict())


class TuningChecksTest(unittest.TestCase):
    def test_an_improved_finetune_passes(self):
        baseline = make_report()
        tuned = make_report(tag="tuned")
        tuned["quality"]["mean_clip_score"] = 0.31
        for clip in tuned["clips"]:
            clip["metrics"] = {"clip_score": 0.31, "temporal_consistency": 0.94}
        for clip in baseline["clips"]:
            clip["metrics"] = {"clip_score": 0.28, "temporal_consistency": 0.93}
        result = check_tuning(baseline, tuned)
        self.assertTrue(result.passed, result.failures)

    def test_an_unchanged_finetune_fails(self):
        baseline = make_report()
        tuned = make_report(tag="tuned")
        for clip in baseline["clips"] + tuned["clips"]:
            clip["metrics"] = {"clip_score": 0.28, "temporal_consistency": 0.93}
        result = check_tuning(baseline, tuned)
        self.assertFalse(result.passed)
        self.assertIn("clip_score_improved", [c.name for c in result.failures])

    def test_unpaired_runs_fail(self):
        baseline = make_report()
        tuned = make_report(tag="tuned")
        tuned["clips"][0]["seed"] = 99
        result = check_tuning(baseline, tuned)
        self.assertFalse(result.passed)


class RunnerAcceptanceTest(unittest.TestCase):
    def test_the_runner_can_validate_evidence(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for index in range(6):
                (directory / f"clip_{index}.mp4").write_bytes(b"\x00" * 1024)
            report = make_report()
            (directory / "report.json").write_text(json.dumps(report))

            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "genyx_vision.runner",
                    "acceptance",
                    "--report",
                    str(directory / "report.json"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertIn("acceptance: PASSED", completed.stdout)

    def test_the_runner_exits_non_zero_on_a_failed_run(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            report = make_report()
            report["quality"]["mean_motion"] = 0.0
            (directory / "report.json").write_text(json.dumps(report))

            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "genyx_vision.runner",
                    "acceptance",
                    "--report",
                    str(directory / "report.json"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 1)
            self.assertIn("acceptance: FAILED", completed.stdout)


if __name__ == "__main__":
    unittest.main()
