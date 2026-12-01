"""B1 comparison rules and a CPU fixture through both analysis modes."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import replace
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fm_receiver.config import load_testset
from fm_receiver.data import shards
from fm_receiver.data.datasets import make_testset
from fm_receiver.data.schema import ReceiverResult
from fm_receiver.evaluation import compare
from fm_receiver.evaluation.paired import ReceiverSpec, evaluate
from scripts import analyze_b1_ablation as b1

ROOT = Path(__file__).resolve().parents[1]


class CompareTests(unittest.TestCase):
    def test_script_self_test(self):
        with patch("sys.argv", [str(b1.__file__), "--self-test"]), redirect_stdout(io.StringIO()) as stdout:
            b1.main()
        self.assertIn("B1 self-test passed", stdout.getvalue())

    def test_x10_threshold_with_unequal_frame_counts(self):
        values, kinds = compare.x10([0, 1, 3], [[6, 4, 1], [4, 5, 2]], [20, 40, 10])
        np.testing.assert_array_equal(kinds, ["exact", "gt"])
        np.testing.assert_array_equal(values, [1, 3])
        values, kinds = compare.x10([0, 1, 3], [[6, 4, 1], [4, 5, 2]], [20, 40, 20])
        np.testing.assert_array_equal(kinds, ["exact", "exact"])
        np.testing.assert_array_equal(values, [1, 3])

    def test_two_repeats_require_same_direction_and_strict_exclusion(self):
        def detected(first, second):
            return compare.two_repeats_detected([dict(ci_lo=lo, ci_hi=hi) for lo, hi in (first, second)])

        self.assertTrue(detected((-2, -1), (-np.inf, -0.1)))
        self.assertTrue(detected((1, 2), (0.1, np.inf)))
        self.assertFalse(detected((0, 2), (0.1, np.inf)))
        self.assertFalse(detected((-2, -1), (1, 2)))

    def test_formal_confirmation_can_only_be_claimed_once_per_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            b1.claim_confirmation(run, run / "first", "a" * 64)
            with self.assertRaisesRegex(ValueError, "already attempted"):
                b1.claim_confirmation(run, run / "second", "a" * 64)
            record = shards.read_json(run / "b1_confirmation_attempt.json")
            self.assertEqual(record["output"], str(run / "first"))

    def test_smoke_dev_then_confirmation_through_official_evaluator(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            run = root / "run"
            plan = root / "PLAN.md"
            plan.write_text("Synthetic test plan\n")
            run.mkdir()
            jobs = ["devset", "confirmset", *(f"train_{a}_{s}" for s in b1.SEEDS for a in b1.ARMS),
                    *(f"eval_{s}" for s in b1.SEEDS)]
            state = {"smoke": True, "jobs": {job: {"status": "completed"} for job in jobs}}
            shards.write_json(run / "state.json", state)
            for seed in b1.SEEDS:
                for arm in b1.ARMS:
                    last = b1.checkpoint_path(run, seed, f"{arm}_last")
                    last.parent.mkdir(parents=True)
                    torch.save(dict(step=2, seed=seed, arm=arm, version="last"), last)
                    torch.save(dict(step=2, seed=seed, arm=arm, version="best"), last.with_name("best.pt"))
                    copy = Path(f"configs/experiments/b1_ablation/{arm}.toml")
                    system = Path("configs/system/pusch_4prb_mcs9.toml")
                    for relative in (copy, system):
                        destination = last.parent / relative
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(ROOT / relative, destination)
                    shards.write_json(last.with_name("manifest.json"),
                                      dict(status="completed", step=2, device="cpu", config={},
                                           config_files=[{"copy": str(copy)}],
                                           options={"stage_overrides": {"batch_size": 2, "microbatch": 2,
                                                                        "validation_frames": 4}}))
                    last.with_name("history.jsonl").write_text(
                        '{"step": 1, "mapper_bce": 0.3, "chest_mse": 0.4}\n'
                        '{"step": 2, "mapper_bce": 0.2, "chest_mse": 0.1}\n')

            for tag, job in (("dev", "devset"), ("confirm", "confirmset")):
                dataset = b1.job_output(run, job)
                testset, config, _ = load_testset(ROOT / f"configs/testsets/b1_{tag}.toml")
                testset = replace(testset, frames_per_point=10)
                points = [(channel, snr) for channel in b1.CHANNELS for snr in (0, 1, 2)]
                make_testset(testset, config, dataset, "cpu", ROOT, points=points, diagnostic=True)

            labels, snr_by_id = {}, {}
            seen = []

            def build(kind, components, *, checkpoint, **kwargs):
                arm = checkpoint.parent.parent.name.rsplit("_", 1)[0].removeprefix("train_") if checkpoint else "b0"
                threshold = 1 if arm == "l2_g05" else 2
                seen.append(arm)

                def receive(batch):
                    ids = batch.frame_ids.numpy()
                    bits = np.stack([labels[frame] for frame in ids])
                    failed = np.array([snr_by_id[frame] < threshold for frame in ids])
                    bits[failed, 0, 0] ^= 1
                    return ReceiverResult(torch.from_numpy(bits), torch.from_numpy(~failed[:, None]))

                receive.checkpoint_provenance = {}
                return receive

            def read_labels(dataset):
                for entry, obs, truth in shards.dataset(dataset, with_labels=True):
                    labels.update(zip(obs["frame_ids"], truth["tb_bits"]))
                    snr_by_id.update(dict.fromkeys(obs["frame_ids"], entry["snr_db"]))

            def cli(mode, output, *args):
                argv = [str(b1.__file__), mode, "--run", str(run), "--plan", str(plan),
                        "--output", str(output), *map(str, args)]
                with patch("sys.argv", argv):
                    b1.main()

            output, confirmation = root / "analysis", root / "confirmation"
            with patch("fm_receiver.evaluation.paired.build_receiver", side_effect=build):
                dataset = b1.job_output(run, "devset")
                read_labels(dataset)
                for seed in b1.SEEDS:
                    specs = [ReceiverSpec("b0", "b0")]
                    specs.extend(ReceiverSpec(name, "b1", str(b1.checkpoint_path(run, seed, name)))
                                 for name in b1.DEV_NAMES[1:])
                    evaluate(dataset, specs, b1.job_output(run, f"eval_{seed}"), ROOT, device="cpu", per_frame=True)

                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()) as stderr:
                    cli("dev", output)
                self.assertIn("Analysis mode must match the run", stderr.getvalue())
                self.assertFalse(output.exists())
                # ...and a formal run is never analysed in smoke mode (that would bypass the one-time confirmation).
                shards.write_json(run / "state.json", {**state, "smoke": False})
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()) as stderr:
                    cli("dev", root / "smoke-on-formal", "--smoke")
                self.assertIn("Analysis mode must match the run", stderr.getvalue())
                shards.write_json(run / "state.json", state)
                # A job the controller marked failed is not accepted from its files on disk.
                shards.write_json(run / "state.json",
                                  {**state, "jobs": {**state["jobs"], "eval_43": {"status": "source_changed"}}})
                cli("dev", root / "controller-failed", "--smoke")
                rejected_by_state = shards.read_json(root / "controller-failed/selection.json")
                self.assertEqual(rejected_by_state["status"], "diagnostic_main_acceptance_failed")
                self.assertIn("Controller did not complete: eval_43='source_changed'", rejected_by_state["issues"][0])
                shards.write_json(run / "state.json", state)

                cli("dev", output, "--smoke")
                selection_path = output / "selection.json"
                selection = shards.read_json(selection_path)
                self.assertEqual(selection["locked_arm"], "l2_g05")
                self.assertEqual(selection["status"], "diagnostic_locked")
                self.assertEqual(selection["seed_best_arm"], {"42": "l2_g05", "43": "l2_g05"})
                self.assertEqual(selection["plan_sha256"], shards.sha256(plan))
                self.assertEqual(selection["dataset_sha256"], shards.sha256(dataset / "manifest.json"))
                self.assertEqual(set(selection["checkpoint_sha256"]["42"]),
                                 {"l2_g05_last", "l2_g0_last", "l4_g05_last"})
                diagnostics = selection["readout_diagnostics"]
                self.assertEqual(len(diagnostics), 8)
                self.assertTrue(all(row["step"] == 2 and row["chest_mse"] == 0.1 for row in diagnostics))
                self.assertTrue(all(row["ls_mse"] > 0 for row in diagnostics))
                with (output / "deltas.csv").open(newline="") as stream:
                    deltas = list(csv.DictReader(stream))
                self.assertEqual(len(deltas), 52)
                self.assertTrue(all(row["ci_hi"] == "" for row in deltas if row["effect"] == "best_minus_last"))

                read_labels(b1.job_output(run, "confirmset"))
                seen.clear()
                cli("confirm", confirmation, "--selection", selection_path, "--smoke", "--device", "cpu")
                self.assertEqual(seen, ["b0", "l2_g05", "l2_g0", "l4_g05"] * 2)
                decision = shards.read_json(confirmation / "decision.json")
                self.assertEqual(decision["category"], "Y")
                self.assertEqual(decision["status"], "diagnostic_adopt")
                self.assertTrue(all(cell["two_repeats_detected"] for cell in decision["comparisons"]["depth"]))

                # A modified bound checkpoint blocks confirmation before opening the confirm set.
                last = b1.checkpoint_path(run, 43, "l4_g05_last")
                last.write_bytes(last.read_bytes() + b"different")
                rejected = root / "rejected"
                seen.clear()
                with patch.object(b1, "check_dataset", side_effect=AssertionError("opened confirmation data")):
                    cli("confirm", rejected, "--selection", selection_path, "--smoke", "--device", "cpu")
                self.assertEqual(seen, [])
                decision = shards.read_json(rejected / "decision.json")
                self.assertEqual(decision["status"], "diagnostic_confirmation_check_failed")
                self.assertRegex(decision["issues"][0], "checkpoint SHA256 mismatch")
                self.assertFalse((run / "b1_confirmation_attempt.json").exists())
                last.write_bytes(last.read_bytes().removesuffix(b"different"))

                # Agreement within one evaluation is insufficient if the other seed saw different frames.
                metrics = b1.job_output(run, "eval_43") / "metrics.json"
                rows = shards.read_json(metrics)
                for row in rows:
                    if (row["channel"], row["snr_db"]) == ("awgn", 0):
                        row["observation_sha256"] = "f" * 64
                shards.write_json(metrics, rows)
                failed = root / "failed-dev"
                cli("dev", failed, "--smoke")
                selection = shards.read_json(failed / "selection.json")
                self.assertIsNone(selection["locked_arm"])
                self.assertEqual(selection["status"], "diagnostic_main_acceptance_failed")
                self.assertIn("does not match the dataset shards", selection["issues"][0])
                with patch.object(b1, "check_dataset", side_effect=AssertionError("opened confirmation data")):
                    cli("confirm", root / "withheld", "--selection", failed / "selection.json", "--smoke")
                decision = shards.read_json(root / "withheld/decision.json")
                self.assertEqual(decision["status"], "diagnostic_main_acceptance_failed")

    def test_training_gate_checks_actual_checkpoint_step(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            for seed in b1.SEEDS:
                for arm in b1.ARMS:
                    last = b1.checkpoint_path(run, seed, f"{arm}_last")
                    last.parent.mkdir(parents=True)
                    shards.write_json(last.with_name("manifest.json"), {"status": "completed", "step": 40000})
                    torch.save({"step": 40000}, last)
                    last.with_name("best.pt").write_bytes(b"best")
            hashes, _, issues = b1.check_training(run, smoke=False)
            self.assertEqual(issues, [])
            self.assertEqual(len(hashes[42]), 12)
            torch.save({"step": 39999}, last)
            _, _, issues = b1.check_training(run, smoke=False)
            self.assertEqual(len(issues), 1)
            self.assertIn("last.pt step 39999, expected 40000", issues[0])
