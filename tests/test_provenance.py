"""Source records and checkpoint compatibility on CPU."""

from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

from fm_receiver.config import ModelConfig, load_experiment, load_testset
from fm_receiver.data.datasets import make_testset
from fm_receiver.data.shards import writer_lock
from fm_receiver.evaluation import artifacts
from fm_receiver.evaluation.paired import evaluate
from fm_receiver.nrx.experiment import implementation_record, validate_source_change
from fm_receiver.provenance import changed_files, collect
from fm_receiver.runtime import prepare_cache
from fm_receiver.training.checkpoint import source_hashes
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training import trainer
from fm_receiver.training.trainer import build_training, train
from scripts import train as train_cli

ROOT = Path(__file__).resolve().parents[1]


class ProvenanceTests(unittest.TestCase):
    def test_only_exact_local_workers_file_is_excluded_from_source_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / "configs/workers.local.toml"
            nested = root / "configs/custom/workers.local.toml"
            nested.parent.mkdir(parents=True)
            local.write_text("local workers")
            nested.write_text("system configuration")
            hashes = source_hashes(root)
            self.assertEqual(set(hashes), {"configs/custom/workers.local.toml"})
            local.write_text("changed local workers")
            self.assertEqual(source_hashes(root), hashes)
            nested.write_text("changed configured system")
            self.assertNotEqual(source_hashes(root), hashes)

    def test_collect_in_repository(self):
        def git(*args):
            return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT)

        result = collect(ROOT)
        self.assertEqual(result["git_commit"], git("rev-parse", "HEAD").decode().strip())
        self.assertEqual(result["git_dirty"], bool(git("status", "--porcelain")))
        diff = git("diff", "HEAD", "--binary") + git("ls-files", "--others", "--exclude-standard", "-z")
        self.assertEqual(result["git_diff_sha256"], hashlib.sha256(diff).hexdigest())
        self.assertEqual(result["file_hashes"], source_hashes(ROOT))
        for name in ("environments/main/environment.yml", "environments/main/conda-linux-64.lock", "environments/main/requirements.lock.txt",
                     "environments/nrx/upstream.json"):
            self.assertEqual(result["environment_locks"][name], hashlib.sha256((ROOT / name).read_bytes()).hexdigest())

    def test_collect_without_repository_or_git(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            root = Path(directory)
            lock = root / "environments/nrx/nested/file.lock"
            lock.parent.mkdir(parents=True)
            lock.write_bytes(b"locked")
            result = collect(root)
            for key in ("git_commit", "git_dirty", "git_diff_sha256"):
                self.assertIsNone(result[key])
            self.assertEqual(result["file_hashes"], {})
            self.assertEqual(result["environment_locks"], {
                "environments/nrx/nested/file.lock": hashlib.sha256(b"locked").hexdigest()})
            with patch("fm_receiver.provenance.subprocess.run", side_effect=FileNotFoundError):
                self.assertEqual(collect(root), result)

    def test_changed_files_are_sorted(self):
        old = dict.fromkeys(("removed_z", "modified_z", "same", "removed_a", "modified_a"), "before")
        new = dict.fromkeys(("modified_z", "added_z", "added_a", "modified_a"), "after")
        new["same"] = "before"
        self.assertEqual(changed_files(old, new), {"added": ["added_a", "added_z"],
                                                  "removed": ["removed_a", "removed_z"],
                                                  "modified": ["modified_a", "modified_z"]})

    def test_nrx_changes_and_training_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "environments/nrx").mkdir(parents=True)
            (root / "src/new.py").write_text("# new\n")
            (root / "environments/nrx/upstream.json").write_text("{}\n")
            experiment = {"implementation": {"src/old.py": "old", "environments/nrx/upstream.json": "old"}}
            record = implementation_record(root, experiment)
            changes = record["implementation_changes"]
            self.assertEqual(record["provenance"], collect(root))
            self.assertEqual(record["implementation_hashes"],
                             record["provenance"]["file_hashes"] | record["provenance"]["environment_locks"])
        self.assertEqual(changes, {"added": ["src/new.py"], "removed": ["src/old.py"],
                                   "modified": ["environments/nrx/upstream.json"]})
        for action in ("probe", "predict"):
            with self.subTest(action=action):
                validate_source_change(action, changes)
        validate_source_change("train", changed_files({}, {}))
        with self.assertRaisesRegex(ValueError, "--allow-source-change"):
            validate_source_change("train", changes)
        validate_source_change("train", changes, allow_source_change=True)


class CheckpointProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_cache(ROOT)
        b1, _ = load_experiment(ROOT / "configs/experiments/b1.toml")
        b2, _ = load_experiment(ROOT / "configs/experiments/b2.toml")
        cls.config = replace(b1.link, runtime=replace(b1.link.runtime, device="cpu"))
        cls.b1 = replace(b1, link=cls.config)
        cls.b2 = replace(b2, link=cls.config)
        overrides = dict(steps=1, batch_size=2, microbatch=1, eval_interval=1, validation_frames=2)
        cls.options = TrainOptions.from_experiment(cls.b1, "outer", 42, **overrides)
        cls.joint_options = TrainOptions.from_experiment(cls.b2, "joint", 42, **overrides)
        model, codec, networks = build_training(cls.b2, "cpu", cls.joint_options)
        cls.old_hashes = {"src/old.py": "old", "src/kept.py": "before"}
        cls.new_hashes = {"src/new.py": "new", "src/kept.py": "after"}
        cls.changes = {"added": ["src/new.py"], "removed": ["src/old.py"], "modified": ["src/kept.py"]}
        cls.checkpoint = {"format_version": 1, "layout_id": model.components.adapter.layout_id,
                          "codec_layout_id": codec.layout_id, "source_hashes": cls.old_hashes,
                          "outer": networks.outer.state_dict(), "inner": networks.inner.state_dict()}

    def test_pretraining_loads_different_sources_and_records_both_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outer, inner = root / "outer.pt", root / "inner.pt"
            torch.save(self.checkpoint, outer)
            torch.save(self.checkpoint, inner)
            output = root / "training"
            with patch("fm_receiver.provenance.source_hashes", return_value=self.new_hashes), \
                    redirect_stdout(io.StringIO()):
                train(self.b2, "cpu", self.joint_options, output, ROOT,
                      init={"inner": inner, "outer": outer})
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertFalse(manifest["formal_training"])
            self.assertEqual(manifest["init_checkpoints"], [
                {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                 "source_hashes_match": False, "source_changes": self.changes} for path in (outer, inner)])
            for name in ("last.pt", "best.pt"):
                value = torch.load(output / name, map_location="cpu", weights_only=False)
                self.assertEqual(value["provenance"], manifest["provenance"])
                self.assertEqual(value["provenance"]["file_hashes"], self.new_hashes)
                self.assertEqual(value["format_version"], 2)
                self.assertEqual(value["model_kind"], "joint")
                self.assertEqual(set(value["model_config"]), {"outer", "inner"})
                self.assertEqual(value["signature"]["label"], "b2")
                self.assertEqual(value["signature"]["stage_config"]["init"],
                                 {"outer": "b1:outer", "inner": "decoder"})

    def test_pretraining_rejects_incompatible_checkpoints(self):
        weights = dict(self.checkpoint["outer"])
        weights.pop(next(iter(weights)))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for field, value, exception, message in (
                    ("format_version", 0, ValueError, "Unsupported checkpoint format"),
                    ("layout_id", "bad", ValueError, "layout mismatch"),
                    ("codec_layout_id", "bad", ValueError, "layout mismatch"),
                    ("outer", weights, RuntimeError, "Missing key")):
                with self.subTest(field=field):
                    checkpoint = root / f"{field}.pt"
                    torch.save({**self.checkpoint, field: value}, checkpoint)
                    with self.assertRaisesRegex(exception, message):
                        train(self.b1, "cpu", self.options, root / field, ROOT, init={"outer": checkpoint})

    def test_resume_guards_signature_and_accumulates_source_records(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            outer = root / "outer.pt"
            torch.save(self.checkpoint, outer)
            output = root / "training"
            manifest_path = output / "manifest.json"
            with patch("fm_receiver.provenance.source_hashes", return_value=self.old_hashes):
                train(self.b1, "cpu", self.options, output, ROOT, init={"outer": outer})
            original = json.loads(manifest_path.read_text())
            options = replace(self.options, steps=2)
            diagnostics = [output / name for name in ("codec_checks.json", "environment.json")]
            for path in diagnostics:
                path.write_text("unchanged")
            with patch("fm_receiver.provenance.source_hashes", return_value=self.new_hashes):
                with self.assertRaisesRegex(ValueError, "--allow-source-change"):
                    train(self.b1, "cpu", options, output, ROOT, resume=True)
                self.assertEqual(json.loads(manifest_path.read_text()), original)
                with self.assertRaisesRegex(ValueError, "identical data/optimizer configuration"):
                    train(self.b1, "cpu", replace(options, seed=43), output, ROOT,
                          resume=True, allow_source_change=True)
                with patch.object(trainer, "checkpoint_model_config", return_value=ModelConfig()):
                    with self.assertRaisesRegex(ValueError, "model configuration differs"):
                        train(self.b1, "cpu", options, output, ROOT, resume=True, allow_source_change=True)
                self.assertEqual([path.read_text() for path in diagnostics], ["unchanged", "unchanged"])
                train(self.b1, "cpu", options, output, ROOT, resume=True, allow_source_change=True)
                train(self.b1, "cpu", options, output, ROOT, resume=True)
            resumed = json.loads(manifest_path.read_text())
            self.assertEqual(resumed["step"], 2)
            self.assertEqual(resumed["init_checkpoints"], original["init_checkpoints"])
            self.assertEqual(resumed["resume_source_changes"], [{"step": 1, "source_changes": self.changes,
                                                                  "previous_provenance": original["provenance"],
                                                                  "provenance": resumed["provenance"]}])

    def test_comparison_source_record_round_trips_on_resume(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            weights = root / "weights"
            weights.mkdir()
            outer, joint = weights / "outer.pt", weights / "joint.pt"
            torch.save({**self.checkpoint, "inner": None}, outer)
            torch.save(self.checkpoint, joint)
            output = root / "comparison"
            with patch("fm_receiver.provenance.source_hashes", return_value=self.new_hashes):
                testset, _, _ = load_testset(ROOT / "configs/testsets/round1_paired.toml")
                dataset = root / "testset"
                make_testset(replace(testset, frames_per_point=1), self.config, dataset, "cpu", ROOT,
                             points=(("awgn", -4),))
                for resume in (False, True):
                    evaluate(dataset, [f"outer=b1:checkpoint={outer}", f"joint=b2:checkpoint={joint}"],
                             output, ROOT, device="cpu", resume=resume)
                    manifest = json.loads((output / "manifest.json").read_text())
                    self.assertEqual(manifest["identity"]["checkpoint_provenance"], {
                        key: {"source_hashes_match": False, "source_changes": self.changes}
                        for key in ("outer", "joint")})

    def test_best_is_committed_before_last_with_the_same_payload(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "train"
            with patch.object(trainer, "atomic_save", wraps=trainer.atomic_save) as save:
                train(self.b1, "cpu", self.options, output, ROOT)
            initial, first, second = save.call_args_list[:3]
            self.assertEqual((initial.args[0]["step"], initial.args[1].name), (0, "last.pt"))
            self.assertEqual([first.args[1].name, second.args[1].name], ["best.pt", "last.pt"])
            self.assertIs(first.args[0], second.args[0])
            original_save = trainer.atomic_save

            def fail_best(value, path):
                if path.name == "best.pt":
                    raise OSError("best write failed")
                original_save(value, path)

            failed = Path(directory) / "failed"
            with patch.object(trainer, "atomic_save", side_effect=fail_best) as save:
                with self.assertRaisesRegex(OSError, "best write failed"):
                    train(self.b1, "cpu", self.options, failed, ROOT)
            self.assertEqual([call.args[1].name for call in save.call_args_list], ["last.pt", "best.pt"])
            self.assertEqual((torch.load(failed / "last.pt", weights_only=False)["step"], (failed / "best.pt").exists()),
                             (0, False))
            self.assertEqual(train(self.b1, "cpu", self.options, failed, ROOT, resume=True)["status"], "completed")
            expected = torch.load(output / "best.pt", weights_only=False)
            recovered = torch.load(failed / "best.pt", weights_only=False)
            self.assertEqual((recovered["step"], recovered["best_score"]), (1, expected["best_score"]))
            for key in expected["outer"]:
                self.assertTrue(torch.equal(recovered["outer"][key], expected["outer"][key]), key)

    def test_training_holds_writer_lock_and_failed_restore_leaves_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "training"
            oracle = trainer.oracle_check

            def check_lock(*args):
                with self.assertRaisesRegex(ValueError, "Another writer"):
                    with writer_lock(output):
                        pass
                return oracle(*args)

            with patch.object(trainer, "oracle_check", side_effect=check_lock):
                train(self.b1, "cpu", self.options, output, ROOT)
            diagnostics = [output / name for name in ("codec_checks.json", "environment.json")]
            for path in diagnostics:
                path.write_text("prior diagnostics")
            with writer_lock(output), self.assertRaisesRegex(ValueError, "Another writer"):
                train(self.b1, "cpu", self.options, output, ROOT, resume=True)
            for target in ("torch.optim.AdamW.load_state_dict", "fm_receiver.training.trainer.restore_random"):
                with patch(target, side_effect=ValueError("invalid restore state")):
                    with self.assertRaisesRegex(ValueError, "invalid restore state"):
                        train(self.b1, "cpu", self.options, output, ROOT, resume=True)
                self.assertEqual([p.read_text() for p in diagnostics], ["prior diagnostics"] * 2)

    def test_resume_after_committed_early_stop_does_not_train_further(self):
        options = replace(self.options, steps=4, eval_interval=1, patience=1)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "training"
            first = []

            def constant(data, networks, validation_options):
                # The first validation is the best; every later one repeats it, so stale reaches patience at step 2.
                if not first:
                    first.append(trainer_validate(data, networks, validation_options))
                return dict(first[0])

            trainer_validate = trainer.validate
            with patch.object(trainer, "validate", side_effect=constant):
                self.assertEqual(train(self.b1, "cpu", options, output, ROOT)["status"], "early_stopped")
            last = torch.load(output / "last.pt", weights_only=False)
            self.assertEqual((last["step"], last["stale"]), (2, 1))
            with patch.object(trainer, "validate", side_effect=AssertionError("must not validate")), \
                    patch.object(trainer, "optimizer_step", side_effect=AssertionError("must not train")):
                result = train(self.b1, "cpu", options, output, ROOT, resume=True)
            self.assertEqual((result["status"], result["step"]), ("early_stopped", 2))

    def test_interrupted_manifest_write_keeps_the_previous_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            artifacts.write_json(path, {"step": 1})
            with patch.object(artifacts.os, "replace", side_effect=InterruptedError("interrupted publish")):
                with self.assertRaises(InterruptedError):
                    artifacts.write_json(path, {"step": 2})
            self.assertEqual(json.loads(path.read_text()), {"step": 1})

    def test_resume_before_step0_checkpoint_restarts_in_place(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            reference = Path(directory) / "reference"
            train(self.b1, "cpu", self.options, reference, ROOT)
            expected = torch.load(reference / "last.pt", weights_only=False)
            original_save = trainer.atomic_save

            def fail_step0(value, path):
                if value["step"] == 0:
                    raise InterruptedError("interrupted before step 0")
                original_save(value, path)

            def fail_first_manifest(path, value):
                if path.name == "manifest.json":
                    path.with_name(path.name + ".tmp").write_text('{"truncated')
                    raise InterruptedError("interrupted publishing the manifest")
                artifacts.write_json(path, value)

            # Interrupted at the step-0 checkpoint, during setup, and while publishing the first file.
            for name, target, effect in (("after_manifest", "atomic_save", fail_step0),
                                         ("during_setup", "oracle_check", InterruptedError("interrupted in setup")),
                                         ("before_manifest", "write_json", fail_first_manifest)):
                with self.subTest(name):
                    output = Path(directory) / name
                    with patch.object(trainer, target, side_effect=effect):
                        with self.assertRaisesRegex(InterruptedError, "interrupted"):
                            train(self.b1, "cpu", self.options, output, ROOT)
                    self.assertFalse((output / "last.pt").exists())
                    self.assertEqual((output / "manifest.json").exists(), name != "before_manifest")
                    if name == "before_manifest":
                        self.assertEqual([path.name for path in output.iterdir()], ["manifest.json.tmp"])
                    with self.assertRaises(FileExistsError):
                        train(self.b1, "cpu", self.options, output, ROOT)
                    if name == "after_manifest":
                        changed = replace(self.options, learning_rate=self.options.learning_rate * 2)
                        with self.assertRaisesRegex(ValueError, "identical"):
                            train(self.b1, "cpu", changed, output, ROOT, resume=True)
                    self.assertEqual(train(self.b1, "cpu", self.options, output, ROOT, resume=True)["status"],
                                     "completed")
                    actual = torch.load(output / "last.pt", weights_only=False)
                    self.assertEqual((actual["step"], actual["best_score"]), (expected["step"], expected["best_score"]))
                    for key in expected["outer"]:
                        self.assertTrue(torch.equal(actual["outer"][key], expected["outer"][key]), key)
            stray = Path(directory) / "stray"
            stray.mkdir()
            (stray / "notes.txt").write_text("not a training run")
            with self.assertRaisesRegex(ValueError, "notes.txt"):
                train(self.b1, "cpu", self.options, stray, ROOT, resume=True)
            self.assertEqual(sorted(path.name for path in stray.iterdir()), ["notes.txt"])

    def test_restart_before_step0_checks_the_interrupted_identity(self):
        original_save = trainer.atomic_save

        def fail_step0(value, path):
            if value["step"] == 0:
                raise InterruptedError("interrupted before step 0")
            original_save(value, path)

        def listing(output):
            return {str(path.relative_to(output)): path.read_bytes() for path in sorted(output.rglob("*"))
                    if path.is_file()}

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            outer = root / "outer.pt"
            torch.save(self.checkpoint, outer)
            output = root / "training"
            with patch("fm_receiver.provenance.source_hashes", return_value=self.old_hashes), \
                    patch.object(trainer, "atomic_save", side_effect=fail_step0):
                with self.assertRaisesRegex(InterruptedError, "step 0"):
                    train(self.b1, "cpu", self.options, output, ROOT, init={"outer": outer})
            original = json.loads((output / "manifest.json").read_text())
            before = listing(output)
            changed = {**self.checkpoint, "outer": {key: value + 1 if value.is_floating_point() else value
                                                    for key, value in self.checkpoint["outer"].items()}}
            torch.save(changed, outer)
            with patch("fm_receiver.provenance.source_hashes", return_value=self.old_hashes):
                with self.assertRaisesRegex(ValueError, "initialization checkpoints differ"):
                    train(self.b1, "cpu", self.options, output, ROOT, resume=True, init={"outer": outer})
                with self.assertRaisesRegex(ValueError, "identical"):
                    train(self.b1, "cpu", replace(self.options, seed=43), output, ROOT, resume=True,
                          init={"outer": outer})
            torch.save(self.checkpoint, outer)
            with patch("fm_receiver.provenance.source_hashes", return_value=self.new_hashes):
                with self.assertRaisesRegex(ValueError, "--allow-source-change"):
                    train(self.b1, "cpu", self.options, output, ROOT, resume=True, init={"outer": outer})
                self.assertEqual(listing(output), before)
                result = train(self.b1, "cpu", self.options, output, ROOT, resume=True, allow_source_change=True,
                               init={"outer": outer})
            self.assertEqual(result["status"], "completed")
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["init_checkpoints"][0]["sha256"], original["init_checkpoints"][0]["sha256"])
            self.assertEqual(manifest["resume_source_changes"], [{"step": 0, "source_changes": self.changes,
                                                                   "previous_provenance": original["provenance"],
                                                                   "provenance": manifest["provenance"]}])
            # Setup files without a manifest record no identity, so no run may claim them.
            orphan = root / "orphan"
            orphan.mkdir()
            (orphan / "resolved_config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "records no run identity"):
                train(self.b1, "cpu", self.options, orphan, ROOT, resume=True)
            self.assertEqual(sorted(path.name for path in orphan.iterdir()), ["resolved_config.json"])
            # A manifest written before training signatures were recorded cannot confirm the identity.
            (orphan / "manifest.json").write_text(json.dumps({k: v for k, v in original.items() if k != "signature"}))
            with self.assertRaisesRegex(ValueError, "without a training signature"):
                train(self.b1, "cpu", self.options, orphan, ROOT, resume=True)

    def test_overfit_gate_committed_before_status_completes_on_resume(self):
        b1 = replace(self.b1, model=replace(self.b1.model, outer=replace(self.b1.model.outer,
                     embed_channels=(8, 16), d_model=16)))
        trainer_validate = trainer.validate

        def passing(data, networks, validation_options):
            return trainer_validate(data, networks, validation_options) | {"block_errors": 0, "mapper_ber": 0.}

        for steps, interval in ((2, 2), (3, 1)):
            options = TrainOptions.from_experiment(b1, "outer", 42, overfit=True, steps=steps, batch_size=2,
                                                   microbatch=2, eval_interval=interval)
            options = replace(options, overfit_config=replace(options.overfit_config, frames=2))
            with self.subTest(steps=steps), tempfile.TemporaryDirectory() as directory, \
                    redirect_stdout(io.StringIO()):
                output = Path(directory) / "training"
                interrupted = []

                def interrupt_after_commit(path, value):
                    # The gate passed and last.pt is committed; the process dies before the status is written.
                    if path.name == "manifest.json" and "validation" in value and not interrupted:
                        interrupted.append(value["step"])
                        raise InterruptedError("interrupted after commit")
                    artifacts.write_json(path, value)

                with patch.object(trainer, "validate", side_effect=passing), \
                        patch.object(trainer, "write_json", side_effect=interrupt_after_commit):
                    with self.assertRaisesRegex(InterruptedError, "after commit"):
                        train(b1, "cpu", options, output, ROOT)
                last = torch.load(output / "last.pt", weights_only=False)
                self.assertEqual((last["step"], last["validation"]["step"]), (interrupted[0], interrupted[0]))
                with patch.object(trainer, "validate", side_effect=AssertionError("must not validate")), \
                        patch.object(trainer, "optimizer_step", side_effect=AssertionError("must not train")):
                    result = train(b1, "cpu", options, output, ROOT, resume=True)
                self.assertEqual((result["status"], result["overfit_passed"], result["step"]),
                                 ("completed", True, interrupted[0]))

    def test_final_validation_oom_leaves_last_and_resume_revalidates(self):
        options = replace(self.options, batch_size=4, microbatch=4, eval_interval=2)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "training"
            attempts = []

            def oom(data, networks, validation_options):
                attempts.append(validation_options.microbatch)
                raise torch.cuda.OutOfMemoryError("validation OOM")

            with patch.object(trainer, "validate", side_effect=oom):
                with self.assertRaisesRegex(torch.cuda.OutOfMemoryError, "validation OOM"):
                    train(self.b1, "cpu", options, output, ROOT)
            self.assertEqual(attempts, [4, 2, 1])
            self.assertEqual(torch.load(output / "last.pt", weights_only=False)["step"], 0)
            self.assertFalse((output / "best.pt").exists())
            with patch.object(trainer, "validate", wraps=trainer.validate) as validation:
                result = train(self.b1, "cpu", options, output, ROOT, resume=True)
            validation.assert_called_once()
            self.assertEqual(result["status"], "completed")
            self.assertEqual(torch.load(output / "best.pt", weights_only=False)["step"], options.steps)

    def test_overfit_dropout_resume_replays_cached_groups_bit_for_bit(self):
        b1 = replace(self.b1, model=replace(self.b1.model, outer=replace(self.b1.model.outer,
                     embed_channels=(8, 16), d_model=16, dropout=.3)))
        options = TrainOptions.from_experiment(b1, "outer", 42, overfit=True, steps=2, batch_size=2,
                                               microbatch=2, eval_interval=2)
        options = replace(options, overfit_config=replace(options.overfit_config, frames=2))
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            original, resumed = Path(directory) / "original", Path(directory) / "resumed"
            train(b1, "cpu", options, original, ROOT)
            update = trainer.optimizer_step

            def interrupt_after_update(*args):
                micro = update(*args)
                signal.raise_signal(signal.SIGTERM)
                return micro

            with patch.object(trainer, "optimizer_step", side_effect=interrupt_after_update):
                interrupted = train(b1, "cpu", options, resumed, ROOT)
            self.assertEqual((interrupted["step"], interrupted["status"]), (1, "interrupted"))
            self.assertEqual(train(b1, "cpu", options, resumed, ROOT, resume=True)["step"], 2)
            expected, actual = [torch.load(path / "last.pt", weights_only=False) for path in (original, resumed)]
            self.assertEqual(actual["best_score"], expected["best_score"])
            for name in expected["outer"]:
                self.assertTrue(torch.equal(actual["outer"][name], expected["outer"][name]), name)

    def test_checkpoint_digest_and_weights_come_from_the_same_bytes(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            artifact_root = root / "inputs"
            registry = artifact_root / "configs/artifacts/round1.toml"
            registry.parent.mkdir(parents=True)
            checkpoint = artifact_root / "outer.pt"
            torch.save(self.checkpoint, checkpoint)
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            registry.write_text(f'[outer]\npath = "outer.pt"\nsha256 = "{digest}"\n')
            replacement = {**self.checkpoint, "outer": {key: value + 1 if value.is_floating_point() else value
                                                        for key, value in self.checkpoint["outer"].items()}}
            resolve = artifacts.resolve_artifact

            def replaced_after_verification(*args, **kwargs):
                # An upstream job atomically replaces the file between verification and loading.
                result = resolve(*args, **kwargs)
                torch.save(replacement, checkpoint)
                return result

            with patch.object(trainer, "resolve_artifact", side_effect=replaced_after_verification):
                with self.assertRaisesRegex(ValueError, "changed after it was verified"):
                    train(self.b1, "cpu", self.options, root / "train", ROOT, init={"outer": "@round1/outer"},
                          artifact_root=artifact_root)
            torch.save(self.checkpoint, checkpoint)
            testset, _, _ = load_testset(ROOT / "configs/testsets/round1_paired.toml")
            dataset = root / "testset"
            make_testset(replace(testset, frames_per_point=1), self.config, dataset, "cpu", ROOT,
                         points=(("awgn", -4),))
            with patch("fm_receiver.evaluation.paired.resolve_artifact", side_effect=replaced_after_verification):
                with self.assertRaisesRegex(ValueError, "changed after it was verified"):
                    evaluate(dataset, [f"outer=b1:checkpoint={checkpoint}"], root / "evaluation", ROOT, device="cpu")

    def test_train_cli_resolves_and_verifies_registered_initialization(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            artifact_root = root / "job/inputs"
            registry = artifact_root / "configs/artifacts/round1.toml"
            registry.parent.mkdir(parents=True)
            checkpoint = artifact_root / "outer.pt"
            torch.save(self.checkpoint, checkpoint)
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            registry.write_text(f'[train_outer_42]\npath = "outer.pt"\nsha256 = "{digest}"\n')
            output = root / "train"
            argv = ["train.py", "--experiment", str(ROOT / "configs/experiments/b1.toml"), "--seed", "42",
                    "--stage", "outer", "--device", "cpu", "--output", str(output), "--steps", "1",
                    "--batch-size", "2", "--microbatch", "1", "--validation-frames", "2",
                    "--init", "outer=@round1/train_outer_42", "--artifact-root", str(artifact_root)]
            self.assertFalse((root / "configs/artifacts/round1.toml").exists())
            with patch.object(train_cli, "__file__", str(root / "scripts/train.py")), \
                 patch.object(train_cli, "prepare_cache"), patch("sys.argv", argv):
                self.assertEqual(train_cli.main(), 0)
                record, = json.loads((output / "manifest.json").read_text())["init_checkpoints"]
                self.assertEqual((record["reference"], record["path"], record["sha256"]),
                                 ("@round1/train_outer_42", str(checkpoint), digest))
                checkpoint.write_bytes(b"changed")
                argv[argv.index(str(output))] = str(root / "bad")
                with self.assertRaisesRegex(ValueError, "Artifact SHA256 mismatch"):
                    train_cli.main()
