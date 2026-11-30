"""Regression checks for evaluation restarts and detached controller startup."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data.datasets import make_testset
from fm_receiver.evaluation.paired import evaluate
from fm_receiver.jobs import implementation_hashes
from fm_receiver.jobs.controller import main as jobs_main
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.runtime import prepare_cache, seed_all
from fm_receiver.training.checkpoint import source_hashes
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import build_training

ROOT = Path(__file__).resolve().parents[1]
prepare_cache(ROOT)


class RecoveryTests(unittest.TestCase):
    def test_comparison_restart_reproduces_inputs_and_rejects_changed_checkpoints(self):
        seed_all(42, "cpu")
        experiment, _ = load_experiment(ROOT / "configs/experiments/b2.toml")
        config = replace(experiment.link, runtime=replace(experiment.link.runtime, device="cpu"))
        experiment = replace(experiment, link=config)
        options = TrainOptions.from_experiment(experiment, "joint", 42)
        model, codec, networks = build_training(experiment, "cpu", options)
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            directory = Path(temporary)
            weights = directory / "weights"
            weights.mkdir()
            outer_path, joint_path = weights / "outer.pt", weights / "joint.pt"
            checkpoint = {"format_version": 1, "layout_id": model.components.adapter.layout_id,
                          "codec_layout_id": codec.layout_id, "source_hashes": source_hashes(ROOT),
                          "outer": networks.outer.state_dict()}
            torch.save({**checkpoint, "inner": None}, outer_path)
            torch.save({**checkpoint, "inner": networks.inner.state_dict()}, joint_path)
            output = directory / "comparison"
            testset, _, _ = load_testset(ROOT / "configs/testsets/round1_paired.toml")
            dataset = directory / "testset"
            make_testset(replace(testset, frames_per_point=2), config, dataset, "cpu", ROOT,
                         points=(("awgn", -4), ("tdl-a", 4)))
            receivers = ["b0=b0", f"b1=b1:checkpoint={outer_path}", f"b2=b2:checkpoint={joint_path}"]
            with redirect_stdout(io.StringIO()):
                evaluate(dataset, receivers, output, ROOT, device="cpu")
                original = json.loads((output / "metrics.json").read_text())
                evaluate(dataset, receivers, output, ROOT, device="cpu", resume=True)
            resumed = json.loads((output / "metrics.json").read_text())
            self.assertEqual(len(resumed), 6)
            fields = ("receiver", "channel", "snr_db", "input_sha256", "bit_errors", "total_bits",
                      "block_errors", "total_blocks", "crc_failures")
            self.assertEqual([{key: row[key] for key in fields} for row in original],
                             [{key: row[key] for key in fields} for row in resumed])
            self.assertTrue(json.loads((output / "manifest.json").read_text())["restarted_from_beginning"])
            # A changed file must fail identity validation before loading weights or overwriting results.
            previous_manifest = (output / "manifest.json").read_bytes()
            with joint_path.open("ab") as stream:
                stream.write(b"changed-checkpoint")
            with self.assertRaisesRegex(ValueError, "identical inputs"):
                evaluate(dataset, receivers, output, ROOT, device="cpu", resume=True)
            self.assertEqual((output / "manifest.json").read_bytes(), previous_manifest)

    def test_resume_requires_a_new_controller_heartbeat(self):
        graph = load_pipeline(ROOT / "configs/pipelines/round1.toml")
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            directory = Path(temporary)
            initial = {"status": "failed", "jobs": {"tdl": {"status": "interrupted", "attempt": 1}},
                       "controller_pid": 12345, "heartbeat_epoch": 1, "started_epoch": 1, "max_hours": 1,
                       "pipeline": {"name": graph.name, "sha256": graph.sha256},
                       "source_hashes": implementation_hashes(ROOT), "smoke": False, "workers": []}
            for heartbeat in ("missing", "stale", "fresh"):
                with self.subTest(heartbeat=heartbeat):
                    (directory / "state.json").write_text(json.dumps(initial))

                    def launch(command, check):
                        self.assertIn("_run", command)
                        if heartbeat != "missing":
                            state = json.loads((directory / "state.json").read_text())
                            state.update(controller_pid=67890,
                                         heartbeat_epoch=state["started_epoch"] if heartbeat == "fresh" else 2)
                            (directory / "state.json").write_text(json.dumps(state))
                        return subprocess.CompletedProcess(command, 0)

                    with patch("fm_receiver.jobs.controller.subprocess.run", side_effect=launch), \
                         patch("fm_receiver.jobs.controller.time.sleep"), \
                         redirect_stdout(io.StringIO()):
                        code = jobs_main(["resume", "--pipeline", str(graph.path),
                                          "--run", str(directory), "--max-hours", "1"])
                    state = json.loads((directory / "state.json").read_text())
                    self.assertEqual(state["jobs"]["tdl"], {"status": "pending", "attempt": 2})
                    if heartbeat == "fresh":
                        self.assertEqual(code, 0)
                        self.assertEqual(state["controller_pid"], 67890)
                    else:
                        self.assertEqual(code, 2)
                        self.assertEqual(state["status"], "launch_unconfirmed")
                        self.assertNotIn("controller_pid", state)

    def test_resume_rejects_source_changes_before_launch(self):
        graph = load_pipeline(ROOT / "configs/pipelines/round1.toml")
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            directory = Path(temporary)
            initial = {"status": "failed", "pipeline": {"name": graph.name, "sha256": graph.sha256},
                       "source_hashes": {"src/fm_receiver/jobs/controller.py": "old"}}
            path = directory / "state.json"
            path.write_text(json.dumps(initial))
            stderr = io.StringIO()
            with patch("fm_receiver.jobs.controller.subprocess.run") as launch, redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as error:
                    jobs_main(["resume", "--pipeline", str(graph.path), "--run", str(directory)])
            self.assertEqual(error.exception.code, 2)
            launch.assert_not_called()
            self.assertIn("source changed", stderr.getvalue())
            self.assertEqual(json.loads(path.read_text()), initial)

    def test_resume_keeps_unknown_jobs_until_manually_reset(self):
        graph = load_pipeline(ROOT / "configs/pipelines/round1.toml")
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            unknown = {"status": "unknown", "attempt": 1, "worker": "node", "session": "job-screen"}
            initial = {"status": "blocked", "jobs": {"tdl": unknown}, "pipeline": {"name": graph.name},
                       "smoke": False, "workers": [], "started_epoch": 100, "max_hours": 1, "deadline_epoch": 3700}
            path = Path(temporary) / "state.json"
            path.write_text(json.dumps(initial))
            args = ["--pipeline", str(graph.path), "--run", temporary]
            hint = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(hint):
                self.assertEqual(jobs_main(["status", *args]), 0)
            self.assertIn("Check Screen session job-screen on node", hint.getvalue())
            self.assertIn("--reset-unknown", hint.getvalue())
            with patch("fm_receiver.jobs.controller._check_source"), \
                 patch("fm_receiver.jobs.controller.time.time", return_value=200), \
                 patch("fm_receiver.jobs.controller._launch", return_value=0) as launch:
                self.assertEqual(jobs_main(["resume", *args]), 0)
                state = launch.call_args.args[2]
                self.assertEqual(state["jobs"]["tdl"], unknown)
                self.assertNotIn("unknown_resets", state)
                self.assertEqual(jobs_main(["resume", *args, "--reset-unknown"]), 0)
                state = launch.call_args.args[2]
                self.assertEqual(state["jobs"]["tdl"], {"status": "pending", "attempt": 2})
                self.assertEqual(state["unknown_resets"], [{"job": "tdl", "epoch": 200, "attempt": 2,
                    "worker": "node", "session": "job-screen", "reason": "manual_confirmation"}])

    def test_resume_preserves_deadline_and_records_explicit_budget_change(self):
        graph = load_pipeline(ROOT / "configs/pipelines/round1.toml")
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            initial = {"status": "failed", "jobs": {}, "pipeline": {"name": graph.name}, "smoke": False,
                       "workers": [], "started_epoch": 100, "max_hours": 1, "deadline_epoch": 3700}
            path = Path(temporary) / "state.json"
            path.write_text(json.dumps(initial))
            args = ["resume", "--pipeline", str(graph.path), "--run", temporary]
            with patch("fm_receiver.jobs.controller._check_source"), \
                 patch("fm_receiver.jobs.controller.time.time", return_value=200) as now, \
                 patch("fm_receiver.jobs.controller._launch", return_value=0) as launch:
                self.assertEqual(jobs_main(args), 0)
                state = launch.call_args.args[2]
                self.assertEqual((state["started_epoch"], state["deadline_epoch"], state["max_hours"]), (200, 3700, 1))
                self.assertNotIn("budget_changes", state)
                launch.reset_mock()
                now.return_value = 3700
                with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                    jobs_main(args)
                self.assertIn("deadline has expired; use resume --max-hours", stderr.getvalue())
                launch.assert_not_called()
                self.assertEqual(json.loads(path.read_text()), initial)
                self.assertEqual(jobs_main([*args, "--max-hours", "2"]), 0)
                state = launch.call_args.args[2]
                self.assertEqual((state["started_epoch"], state["deadline_epoch"], state["max_hours"]), (3700, 10900, 2))
                self.assertEqual(state["budget_changes"], [{"epoch": 3700, "previous_deadline_epoch": 3700,
                    "deadline_epoch": 10900, "previous_max_hours": 1, "max_hours": 2}])

    def test_resume_job_budget_override_persists_independently_of_deadline(self):
        graph = load_pipeline(ROOT / "configs/pipelines/round1.toml")
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            initial = {"status": "failed", "jobs": {}, "pipeline": {"name": graph.name}, "smoke": False,
                       "workers": [], "started_epoch": 100, "max_hours": 20, "deadline_epoch": 72100}
            path = Path(temporary) / "state.json"
            path.write_text(json.dumps(initial))
            args = ["resume", "--pipeline", str(graph.path), "--run", temporary]
            with patch("fm_receiver.jobs.controller._check_source"), \
                 patch("fm_receiver.jobs.controller.time.time", return_value=200), \
                 patch("fm_receiver.jobs.controller._launch", return_value=0) as launch:
                self.assertEqual(jobs_main([*args, "--job-max-hours", "12"]), 0)
                state = launch.call_args.args[2]
                self.assertEqual((state["deadline_epoch"], state["job_max_hours"]), (72100, 12))
                self.assertEqual(state["budget_changes"], [{"epoch": 200, "previous_job_max_hours": graph.job_max_hours,
                                                           "job_max_hours": 12}])
                path.write_text(json.dumps(state))
                self.assertEqual(jobs_main(args), 0)
                self.assertEqual(launch.call_args.args[2]["job_max_hours"], 12)
