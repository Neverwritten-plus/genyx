"""Tests for the temporal-term A/B analyser.

The analyser reads the trainer's own evaluation lines out of a log and turns
them into a paired comparison between two arms. The parsing is the part that
can go quietly wrong — a line that is not an evaluation, a log that holds two
runs, a metric that is missing — so it is pinned here.
"""

from __future__ import annotations

import unittest

from genyx.temporal_ab import load_arm, paired, parse_log, run, split_runs

EVAL = (
    "[genyx] eval at step 60100: clip_alignment=0.2207 consistency=0.8424 "
    "motion=48.4085 flicker=8.9881 sharpness=13.9179 contrast=74.4082 "
    "blank=0.0000 retrieval_top1=0.4286 retrieval_mean_rank=2.0000 "
    "text_gap=1.0599 retrieval_clips=7.0000 retrieval_chance=0.1429"
)


class ParseLogTests(unittest.TestCase):
    def test_an_evaluation_line_is_parsed(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.log"
            path.write_text(EVAL + "\n", encoding="utf-8")
            parsed = parse_log(path)
        self.assertEqual(list(parsed), [60100])
        self.assertAlmostEqual(parsed[60100]["flicker"], 8.9881)
        self.assertAlmostEqual(parsed[60100]["retrieval_top1"], 0.4286)

    def test_other_lines_are_ignored(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.log"
            path.write_text(
                "[genyx] step 60100/60600 loss=0.6919 mse=0.5009 lr=1.78e-10\n"
                "[genyx] saved checkpoint at step 60500\n" + EVAL + "\n",
                encoding="utf-8",
            )
            parsed = parse_log(path)
        self.assertEqual(list(parsed), [60100])


class SplitRunsTests(unittest.TestCase):
    def test_two_runs_in_one_log_are_separated(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.log"
            path.write_text(
                EVAL + "\n"
                "[genyx] resumed from step 60000\n"
                "[genyx] eval at step 60100: flicker=1.0000 motion=2.0000\n",
                encoding="utf-8",
            )
            runs = split_runs(path)
        self.assertEqual(len(runs), 2)
        self.assertAlmostEqual(runs[0][60100]["flicker"], 8.9881)
        self.assertAlmostEqual(runs[1][60100]["flicker"], 1.0)


class PairedTests(unittest.TestCase):
    def test_only_shared_steps_are_compared(self):
        left = {1: {"flicker": 10.0}, 2: {"flicker": 12.0}}
        right = {1: {"flicker": 8.0}, 3: {"flicker": 4.0}}
        result = paired(left, right, "flicker")
        self.assertEqual(result["pairs"], 1)
        self.assertAlmostEqual(result["mean_difference"], 2.0)

    def test_no_shared_steps_gives_no_result(self):
        result = paired({1: {"flicker": 1.0}}, {2: {"flicker": 1.0}}, "flicker")
        self.assertEqual(result["pairs"], 0)

    def test_the_interval_brackets_the_mean(self):
        left = {i: {"flicker": 10.0 + i} for i in range(1, 6)}
        right = {i: {"flicker": 9.0 + i} for i in range(1, 6)}
        result = paired(left, right, "flicker")
        self.assertAlmostEqual(result["mean_difference"], 1.0)
        self.assertLessEqual(result["ci_low"], result["mean_difference"])
        self.assertGreaterEqual(result["ci_high"], result["mean_difference"])


class ArmTests(unittest.TestCase):
    def _log(self, tmp, name, lines):
        from pathlib import Path

        path = Path(tmp) / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_a_log_with_two_runs_is_refused_for_one_arm(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = self._log(
                tmp,
                "both.log",
                [
                    "[genyx] resumed from step 60000",
                    EVAL,
                    "[genyx] resumed from step 60000",
                    EVAL,
                ],
            )
            with self.assertRaises(ValueError):
                load_arm(path)

    def test_every_arm_is_compared_with_the_plain_one(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            plain = self._log(
                tmp,
                "plain.log",
                ["[genyx] resumed from step 60000", "[genyx] eval at step 60100: flicker=10.0000 motion=20.0000"],
            )
            structure = self._log(
                tmp,
                "structure.log",
                ["[genyx] resumed from step 60000", "[genyx] eval at step 60100: flicker=12.0000 motion=21.0000"],
            )
            report = run(plain, {"structure": structure})
        self.assertIn("structure_vs_plain", report["paired"])
        flicker = report["paired"]["structure_vs_plain"]["flicker"]
        self.assertAlmostEqual(flicker["mean_difference"], 2.0)
        self.assertEqual(report["design"]["arms"]["plain"], str(plain))


if __name__ == "__main__":
    unittest.main()
