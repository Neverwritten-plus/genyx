"""The status script has to read the queue and say nothing more.

The queue is the reason two of the Milestone 2 items are unfinished, so the
state has to be readable in one command. These tests check that it reads the
state out of what the Kaggle command line says, that a failure is reported as
unknown rather than guessed at, and that the script never pushes anything.
"""

from __future__ import annotations

import unittest
from unittest import mock

from scripts import kaggle_status


class StateTests(unittest.TestCase):
    def test_the_state_is_read_out_of_the_output(self):
        with mock.patch.object(
            kaggle_status,
            "run_kaggle",
            return_value=(0, 'k has status "KernelWorkerStatus.QUEUED"'),
        ):
            self.assertEqual(kaggle_status.state_of("k"), "QUEUED")

    def test_a_finished_run_is_read_as_finished(self):
        with mock.patch.object(
            kaggle_status,
            "run_kaggle",
            return_value=(0, 'k has status "KernelWorkerStatus.COMPLETE"'),
        ):
            self.assertEqual(kaggle_status.state_of("k"), "COMPLETE")

    def test_a_failure_is_unknown(self):
        with mock.patch.object(kaggle_status, "run_kaggle", return_value=(1, "boom")):
            self.assertEqual(kaggle_status.state_of("k"), "UNKNOWN")

    def test_output_without_a_status_is_unknown(self):
        with mock.patch.object(kaggle_status, "run_kaggle", return_value=(0, "hello")):
            self.assertEqual(kaggle_status.state_of("k"), "UNKNOWN")


class ReportTests(unittest.TestCase):
    def test_it_reports_every_kernel(self):
        with mock.patch.object(kaggle_status, "state_of", return_value="QUEUED"):
            with mock.patch.dict("os.environ", {"KAGGLE_API_TOKEN": "token"}):
                with mock.patch("builtins.print") as printed:
                    kaggle_status.main()
        lines = [call.args[0] for call in printed.call_args_list if call.args]
        for kernel in kaggle_status.KERNELS:
            self.assertTrue(any(kernel in line for line in lines), kernel)

    def test_it_asks_for_a_token_first(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with mock.patch("builtins.print") as printed:
                code = kaggle_status.main()
        self.assertEqual(code, 2)
        self.assertTrue(
            any("KAGGLE_API_TOKEN" in call.args[0] for call in printed.call_args_list if call.args)
        )

    def test_it_only_asks_kaggle_for_the_state(self):
        with mock.patch.dict("os.environ", {"KAGGLE_API_TOKEN": "token"}):
            with mock.patch.object(
                kaggle_status,
                "run_kaggle",
                return_value=(0, 'k has status "KernelWorkerStatus.QUEUED"'),
            ) as run:
                kaggle_status.main()
        self.assertTrue(run.called)
        for call in run.call_args_list:
            self.assertEqual(call.args[0], "kernels")
            self.assertEqual(call.args[1], "status")


if __name__ == "__main__":
    unittest.main()
