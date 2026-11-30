"""Native NRX configuration, identities and process boundaries."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch

from fm_receiver.config import load_experiment
from fm_receiver.data.schema import ObservationBatch
from fm_receiver.data.shards import Reader, read_json, write_json, writer_lock
from fm_receiver.nrx import native
from fm_receiver.nrx.experiment import experiment_fingerprint, resolve_native_experiment
from fm_receiver.receivers.nrx import NrxReplayReceiver
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
NRX = ROOT / "configs/experiments/nrx_matched.toml"
HISTORICAL = ROOT / "results/nrx/20261125T091237/experiment.json"
SUMMARY = ROOT / "reports/nrx-20261125T091237/training_summary.json"
prepare_cache(ROOT)


class NrxExperimentTests(unittest.TestCase):
    def read_historical(self):
        if not HISTORICAL.exists():
            self.skipTest(f"Missing historical experiment: {HISTORICAL}")
        return read_json(HISTORICAL)

    def test_load_nrx_config_and_verify_source_lock(self):
        experiment, files = load_experiment(NRX)
        lock = read_json(ROOT / "environments/nrx/upstream.json")
        self.assertEqual(asdict(experiment.source), {key: lock[key] for key in ("repository", "commit")})
        self.assertEqual((experiment.label, experiment.receiver.kind), ("nrx_matched", "nrx"))
        self.assertEqual(set(experiment.training.stages), {"nrx"})
        self.assertEqual(experiment.model.nrx.aggregate_units, ((64,), (64,)))
        self.assertEqual(experiment.model.nrx.state_units, ((128, 128), (128, 128)))
        self.assertEqual(experiment.data.shard_frames, 1024)
        self.assertEqual(experiment.evaluation.testset, "../testsets/nrx_matched_test.toml")
        self.assertEqual(files, (NRX, ROOT / "configs/system/pusch_4prb_mcs9.toml"))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "configs/experiment.toml"
            path.parent.mkdir()
            system = path.with_name("system.toml")
            system.write_text(files[1].read_text())
            content = NRX.read_text().replace("../system/pusch_4prb_mcs9.toml", system.name)
            for old, new, error in (
                (lock["commit"], "0" * 40, "upstream repository or commit"),
                (lock["repository"], "https://example.org/neural_rx.git", "upstream repository or commit"),
                ('"ls-nearest"', '"none"', "initial_channel_estimate"),
                ("channel_auxiliary_loss = false", "channel_auxiliary_loss = true", "channel_auxiliary_loss"),
                ("[[64], [64]]", "[64, 64]", "must be an array"),
                ("[training.stages.nrx", "[training.stages.outer", "Unknown training.stages"),
            ):
                with self.subTest(new=new):
                    path.write_text(content.replace(old, new))
                    with self.assertRaisesRegex(ValueError, error):
                        load_experiment(path)

    def test_resolve_preserves_historical_model_and_training(self):
        historical = self.read_historical()
        experiment, _ = load_experiment(NRX)
        resolved = resolve_native_experiment(experiment, ROOT, historical["sources"])
        self.assertEqual(resolved["format"], 2)
        self.assertEqual(resolved["model"], historical["model"])
        self.assertEqual(resolved["training"], historical["training"])
        self.assertEqual(resolved["data"]["overfit"]["mapper_ber_max"], 1e-3)
        self.assertEqual(resolved["system_config"]["system"]["mcs_index"], 9)
        self.assertEqual(set(resolved["sources"]), {"upstream", "upstream_lock"})
        self.assertEqual(resolved["source"], historical["source"])

    def test_historical_fingerprint_matches_both_checkpoint_identities(self):
        historical = self.read_historical()
        if not SUMMARY.exists():
            self.skipTest(f"Missing historical training summary: {SUMMARY}")
        summary = read_json(SUMMARY)
        for seed in ("42", "43"):
            with self.subTest(seed=seed):
                self.assertEqual(experiment_fingerprint(historical), summary[seed]["identity"]["experiment"])

    def test_format_2_fingerprint_uses_only_identity_fields(self):
        experiment, _ = load_experiment(NRX)
        lock = read_json(ROOT / "environments/nrx/upstream.json")
        resolved = resolve_native_experiment(experiment, ROOT, {"upstream": "/source", "upstream_lock": lock})
        fields = ("format", "label", "model", "training", "data", "source")
        system_fields = ("system", "dmrs")
        canonical = {key: resolved[key] for key in fields} | {"upstream_lock": lock,
            "system_config": {key: resolved["system_config"][key] for key in system_fields}}
        expected = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(experiment_fingerprint(resolved), expected)
        moved = deepcopy(resolved)
        moved["sources"]["upstream"] = "/other/source"
        moved["implementation"] = {"src/changed.py": "changed"}
        moved["system_config"]["runtime"]["device"] = "cpu"
        self.assertEqual(experiment_fingerprint(moved), expected)
        for key in (*fields[1:], "upstream_lock"):
            with self.subTest(key=key):
                changed = deepcopy(resolved)
                (changed["sources"] if key == "upstream_lock" else changed)[key] = "changed"
                self.assertNotEqual(experiment_fingerprint(changed), expected)
        for key in system_fields:
            with self.subTest(key=key):
                changed = deepcopy(resolved)
                changed["system_config"][key] = {"changed": True}
                self.assertNotEqual(experiment_fingerprint(changed), expected)


class NativeCheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.args = SimpleNamespace(output=self.root / "run", dataset=self.root / "train", seed=42, overfit=False,
                                    validation=self.root / "validation", resume=False, allow_source_change=False,
                                    steps=None, max_hours=1)
        for path in (self.args.dataset, self.args.validation):
            write_json(path / "manifest.json", {})
        self.experiment = {"format": 2, "label": "test", "model": {}, "data": {}, "source": {},
                           "system_config": {"system": {}, "dmrs": {}},
                           "sources": {"upstream": "/source", "upstream_lock": {}},
                           "training": {"learning_rate": .001, "weight_decay": 0., "microbatch": 7,
                                        "batch_size": 14, "steps": 1, "eval_interval": 1,
                                        "validation_frames": 14, "patience": 8},
                           "implementation": {"src/native.py": "descriptor"}}
        self.frontend = Mock(layout_id="test", training=Mock(trainable_variables=[]))
        self.frontend.training.count_params.return_value = 0
        self.frontend.predict.side_effect = np.zeros_like
        self.reader = Mock(manifest={"layout_id": "test", "frames": 14, "shards": [{"frames": 14}],
                                     "identity": {"kind": "train"}}, fetch=Mock(side_effect=self.batch))
        self.validation = Mock(manifest=deepcopy(self.reader.manifest))
        self.validation.manifest["identity"]["kind"] = "validation"
        self.validation.fetch.side_effect = self.batch
        self.tf = MagicMock()
        self.tf.constant.side_effect = lambda value, dtype=None: np.asarray(value)
        self.tf.reduce_sum.side_effect = np.sum
        self.tf.not_equal.side_effect = np.not_equal
        self.tf.cast.side_effect = lambda value, dtype: np.asarray(value, dtype=np.int64)
        self.tf.nn.sigmoid_cross_entropy_with_logits.side_effect = lambda labels, logits: np.ones_like(labels)
        self.step = self.tf.Variable.return_value
        self.tf.Variable.side_effect = self.set_step
        self.step.assign_add.side_effect = lambda size: self.set_step(self.step.numpy() + size)
        restore = self.tf.train.Checkpoint.return_value.restore.return_value
        restore.assert_existing_objects_matched = Mock(return_value=restore)
        self.tf.train.Checkpoint.return_value.restore.side_effect = self.restore
        self.prefix = self.args.output / "last/ckpt-1"
        self.managers = {name: Mock() for name in ("last", "best")}
        for name, manager in self.managers.items():
            manager.save.side_effect = self.save_checkpoint(name)
        self.tf.train.CheckpointManager.side_effect = lambda _, directory, **kw: self.managers[Path(directory).name]
        for name, kwargs in (("Reader", {"return_value": self.validation}), ("environment", {"return_value": {}})):
            patcher = patch.object(native, name, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)
        for module, name in ((native.signal, "signal"), (native.random, "setstate"), (np.random, "set_state")):
            patcher = patch.object(module, name)
            patcher.start()
            self.addCleanup(patcher.stop)

    def set_step(self, value, **kwargs):
        self.step.numpy.return_value = value
        return self.step

    def restore(self, path):
        self.set_step(int(Path(path).name.split("-")[-1]))
        return self.tf.train.Checkpoint.return_value.restore.return_value

    def save_checkpoint(self, name):
        def save(checkpoint_number):
            prefix = self.args.output / name / f"ckpt-{checkpoint_number}"
            return self.checkpoint_files(prefix, self.managers[name].save.call_count)
        return save

    @staticmethod
    def batch(start, size):
        return {"y": np.zeros((size, 1, 2), np.float32)}, {"mapper_bits": np.zeros((size, 1, 2), np.uint8)}

    @staticmethod
    def checkpoint_files(prefix, sequence=1):
        prefix.parent.mkdir(parents=True, exist_ok=True)
        for extension in (".index", ".data-00000-of-00001"):
            prefix.with_suffix(extension).write_text(f"{extension} #{sequence}")
        return str(prefix)

    def run_training(self, hashes):
        return native.train(self.args, self.root, self.experiment, self.frontend, self.reader, self.tf,
                            {"implementation_hashes": hashes, "provenance": {"file_hashes": hashes}})

    def test_resume_compares_recorded_source_and_records_override(self):
        descriptor = self.experiment["implementation"]
        recorded = {"src/native.py": "actual", "environments/nrx/upstream.json": "old-lock"}
        self.args.allow_source_change = True
        self.assertEqual(self.run_training(recorded), 0)
        manifest = self.args.output / "manifest.json"
        initial = read_json(manifest)
        self.assertEqual(initial["implementation_hashes"], recorded)
        self.args.resume, self.args.allow_source_change = True, False
        with self.assertRaisesRegex(ValueError, "--allow-source-change"):
            self.run_training(descriptor)
        self.assertEqual(read_json(manifest), initial)
        self.assertEqual(self.run_training(recorded), 0)
        changed = recorded | {"environments/nrx/upstream.json": "new-lock"}
        with self.assertRaisesRegex(ValueError, "--allow-source-change"):
            self.run_training(changed)
        self.args.allow_source_change = True
        self.args.steps = 2
        self.assertEqual(self.run_training(changed), 0)
        history = read_json(manifest)["resume_source_changes"]
        self.assertEqual(history, [{"step": 1, "source_changes": {"added": [], "removed": [],
            "modified": ["environments/nrx/upstream.json"]}, "previous_provenance": initial["provenance"],
            "provenance": {"file_hashes": changed}}])
        self.args.allow_source_change = False
        self.assertEqual(self.run_training(changed), 0)
        self.assertEqual(read_json(manifest)["resume_source_changes"], history)
        pointer_path = self.args.output / "resume.json"
        pointer = read_json(pointer_path)
        self.assertEqual(pointer.pop("implementation_hashes"), changed)
        write_json(pointer_path, pointer)
        self.assertEqual(self.run_training(changed), 0)
        write_json(pointer_path, pointer)
        write_json(manifest, {key: value for key, value in initial.items() if key != "implementation_hashes"})
        with self.assertRaisesRegex(ValueError, "--allow-source-change"):
            self.run_training(recorded)
        self.assertEqual(self.run_training(descriptor), 0)

    def test_interrupted_source_override_needs_permission_until_pointer_commits(self):
        original = self.experiment["implementation"]
        changed = {"src/native.py": "new"}
        pointer_path = self.args.output / "resume.json"
        manifest_path = self.args.output / "manifest.json"
        for legacy_pointer in (False, True):
            with self.subTest(legacy_pointer=legacy_pointer):
                pointer_path.unlink(missing_ok=True)
                manifest_path.unlink(missing_ok=True)
                self.args.resume = self.args.allow_source_change = False
                self.args.steps = None
                self.assertEqual(self.run_training(original), 0)
                pointer = read_json(pointer_path)
                self.assertEqual(pointer["implementation_hashes"], original)
                if legacy_pointer:
                    pointer.pop("implementation_hashes")
                    write_json(pointer_path, pointer)

                def interrupt_before_publish(path, value):
                    if path == pointer_path:
                        raise InterruptedError("interrupted before publishing pointer")
                    write_json(path, value)

                self.args.resume = self.args.allow_source_change = True
                self.args.steps = 2
                with patch.object(native, "write_json", side_effect=interrupt_before_publish):
                    with self.assertRaisesRegex(InterruptedError, "publishing pointer"):
                        self.run_training(changed)
                self.assertEqual(read_json(pointer_path), pointer)
                self.assertEqual(read_json(manifest_path)["implementation_hashes"], original)
                if not legacy_pointer:
                    # The manifest may describe a different implementation than the committed pointer.
                    write_json(manifest_path, read_json(manifest_path) | {"implementation_hashes": changed})
                self.args.allow_source_change = False
                with self.assertRaisesRegex(ValueError, "--allow-source-change"):
                    self.run_training(changed)
                self.args.allow_source_change = True
                self.assertEqual(self.run_training(changed), 0)
                self.assertEqual(read_json(pointer_path)["implementation_hashes"], changed)
                self.args.allow_source_change = False
                self.assertEqual(self.run_training(changed), 0)

    def test_checks_all_training_and_validation_shards_before_fetch(self):
        for role, reader in (("training", self.reader), ("validation", self.validation)):
            with self.subTest(role=role), patch.dict(reader.manifest, {"shards": [{"frames": 7}, {"frames": 14}]}):
                with self.assertRaisesRegex(ValueError, f"NRX {role} shard.*batch_size=14"):
                    self.run_training(self.experiment["implementation"])
                self.reader.fetch.assert_not_called()
        with patch.dict(self.reader.manifest, {"frames": 21, "shards": [{"frames": 14}, {"frames": 7}]}):
            with self.assertRaisesRegex(ValueError, "training total frames.*batch_size=14"):
                self.run_training(self.experiment["implementation"])

    def test_validation_reads_short_final_shard_after_microbatch_fallback(self):
        self.experiment["training"].update(batch_size=20, microbatch=5, validation_frames=45)
        self.reader.manifest.update(frames=20, shards=[{"frames": 20}])
        shards = [{"frames": frames} for frames in (20, 20, 5)]
        write_json(self.args.validation / "manifest.json", self.validation.manifest | {
            "schema_version": 1, "status": "completed", "frames": 45, "shards": shards,
            "layout": dict.fromkeys(("num_ofdm_symbols", "fft_size", "tb_size", "num_coded_bits"), 1)})
        reader = Reader(self.args.validation)

        class OutOfMemory(Exception):
            pass

        self.tf.errors.ResourceExhaustedError = OutOfMemory

        def read_shard(directory, manifest, shard, with_labels):
            return self.batch(0, shard["frames"])

        for oom_count, micro in ((1, 2), (2, 1)):
            with self.subTest(microbatch=micro):
                self.args.output = self.root / f"validation-{micro}"
                self.tf.function.return_value.side_effect = [OutOfMemory] * oom_count + [None]
                with patch.object(native, "Reader", return_value=reader), \
                     patch("fm_receiver.data.shards.read_shard", side_effect=read_shard), \
                     patch.object(reader, "fetch", wraps=reader.fetch) as fetch:
                    self.assertEqual(self.run_training(self.experiment["implementation"]), 0)
                self.assertEqual([call.args for call in fetch.call_args_list],
                                 [(i, min(micro, 45 - i)) for i in range(0, 45, micro)])
                manifest = read_json(self.args.output / "manifest.json")
                self.assertEqual((manifest["microbatch"], manifest["validation"]["mapper_bce"]), (micro, 1.0))

    def test_last_validation_commits_checkpoint_once_and_resume_at_limit_keeps_it(self):
        hashes = self.experiment["implementation"]
        self.assertEqual(self.run_training(hashes), 0)
        path = self.args.output / "resume.json"
        pointer = read_json(path)
        self.assertEqual(pointer["step"], 1)
        self.managers["last"].save.assert_called_once_with(checkpoint_number=1)
        self.managers["best"].save.assert_called_once_with(checkpoint_number=1)
        self.assertEqual(native.checkpoint_hashes(self.prefix, self.args.output), pointer["checkpoint_hashes"])
        contents = {name: (self.args.output / name).read_bytes() for name in pointer["checkpoint_hashes"]}
        self.assertTrue(all(value.endswith(b"#1") for value in contents.values()))
        self.args.resume = True
        self.assertEqual(self.run_training(hashes), 0)
        self.managers["last"].save.assert_called_once_with(checkpoint_number=1)
        self.assertEqual(read_json(path), pointer)
        self.assertEqual({name: (self.args.output / name).read_bytes() for name in contents}, contents)
        self.assertEqual(read_json(self.args.output / "manifest.json")["best_checkpoint"], pointer["best_checkpoint"])

    def test_training_refuses_a_second_writer(self):
        self.args.output.mkdir(parents=True)
        with writer_lock(self.args.output), self.assertRaisesRegex(ValueError, "Another writer"):
            self.run_training(self.experiment["implementation"])
        self.assertFalse((self.args.output / "manifest.json").exists())
        self.assertEqual(self.run_training(self.experiment["implementation"]), 0)

    def test_resume_before_first_pointer_restarts_in_place(self):
        hashes = self.experiment["implementation"]
        pointer_path = self.args.output / "resume.json"

        def interrupt_pointer(path, value):
            if path == pointer_path:
                raise InterruptedError("interrupted before the first pointer")
            write_json(path, value)

        with patch.object(native, "write_json", side_effect=interrupt_pointer):
            with self.assertRaisesRegex(InterruptedError, "first pointer"):
                self.run_training(hashes)
        self.assertTrue((self.args.output / "manifest.json").exists())
        self.assertFalse(pointer_path.exists())
        with self.assertRaisesRegex(ValueError, "use resume"):
            self.run_training(hashes)
        interrupted = read_json(self.args.output / "manifest.json")
        self.args.resume = True
        changed = {"src/native.py": "changed"}
        with self.assertRaisesRegex(ValueError, "--allow-source-change"):
            self.run_training(changed)
        self.assertEqual(read_json(self.args.output / "manifest.json"), interrupted)
        self.args.allow_source_change = True
        self.assertEqual(self.run_training(changed), 0)
        self.tf.train.Checkpoint.return_value.restore.assert_not_called()
        manifest = read_json(self.args.output / "manifest.json")
        self.assertEqual((manifest["status"], manifest["step"], manifest["implementation_hashes"]),
                         ("completed", 1, changed))
        self.assertEqual(manifest["resume_source_changes"], [{
            "step": 0, "source_changes": {"added": [], "removed": [], "modified": ["src/native.py"]},
            "previous_provenance": interrupted["provenance"], "provenance": {"file_hashes": changed}}])
        self.assertEqual(read_json(pointer_path)["step"], 1)

    def test_overfit_gate_committed_before_status_completes_on_resume(self):
        hashes = self.experiment["implementation"]
        self.args.overfit = True
        counts = {"bit_errors": 0, "block_errors": 0, "crc_failures": 0, "total_blocks": 64}
        update = self.tf.function.return_value
        for limit in (1, 3):
            with self.subTest(limit=limit), patch.object(native, "predict_dataset"), \
                    patch.object(native, "gate_counts", return_value=counts):
                self.args.output = self.root / f"overfit-{limit}"
                self.args.resume = False
                self.experiment["training"].update(overfit_steps=limit, overfit_eval_interval=1)
                state_path = self.args.output / "manifest.json"
                interrupted = []

                def interrupt_after_commit(path, value):
                    # resume.json is committed with a passing gate; the process dies before the status is written.
                    if path == state_path and "validation" in value and not interrupted:
                        interrupted.append(value["step"])
                        raise InterruptedError("interrupted after commit")
                    write_json(path, value)

                with patch.object(native, "write_json", side_effect=interrupt_after_commit):
                    with self.assertRaisesRegex(InterruptedError, "after commit"):
                        self.run_training(hashes)
                pointer = read_json(self.args.output / "resume.json")
                self.assertEqual((pointer["step"], pointer["validation"]["block_errors"]), (1, 0))
                updates, saves = update.call_count, self.managers["last"].save.call_count
                self.args.resume = True
                self.assertEqual(self.run_training(hashes), 0)
                self.assertEqual((update.call_count, self.managers["last"].save.call_count), (updates, saves))
                manifest = read_json(state_path)
                self.assertEqual((manifest["status"], manifest["overfit_passed"], manifest["step"]),
                                 ("completed", True, 1))

    def test_diagnostic_training_or_validation_data_disqualifies_formal_training(self):
        path = self.args.output / "manifest.json"
        for training, validation, roles in ((False, False, []), (True, False, ["training"]),
                                            (False, True, ["validation"]), (True, True, ["training", "validation"])):
            with self.subTest(roles=roles):
                path.unlink(missing_ok=True)
                self.reader.manifest["diagnostic"], self.validation.manifest["diagnostic"] = training, validation
                self.assertEqual(self.run_training(self.experiment["implementation"]), 0)
                result = read_json(path)
                self.assertEqual((result["formal_training"], result["diagnostic_datasets"]), (not roles, roles))

    def test_formal_inputs_require_matching_kind_and_frame_counts(self):
        for role, reader, kind in (("training", self.reader, "train"), ("validation", self.validation, "validation")):
            for field, changes, actual, expected in (("kind", {"identity": {"kind": "overfit"}}, "overfit", kind),
                    ("frames", {"frames": 28, "shards": [{"frames": 14}, {"frames": 14}]}, 28, 14)):
                with self.subTest(role=role, field=field), patch.dict(reader.manifest, changes):
                    self.args.output = self.root / f"{role}-{field}"
                    self.assertEqual(self.run_training(self.experiment["implementation"]), 0)
                    result = read_json(self.args.output / "manifest.json")
                    self.assertFalse(result["formal_training"])
                    self.assertEqual(result["dataset_mismatches"], {role: {field: {"expected": expected, "actual": actual}}})

    def test_pruning_keeps_prefixes_named_by_committed_records(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for folder in ("last", "best"):
                (output / folder).mkdir()
                (output / folder / "checkpoint").write_text("state")
                for step in (1, 2, 3):
                    for suffix in ("index", "data-00000-of-00001"):
                        (output / folder / f"ckpt-{step}.{suffix}").write_text(str(step))
            # resume.json names last/ckpt-3; the pointer's best is best/ckpt-3 and the manifest still records best/ckpt-2.
            native.prune_checkpoints(output, {"last/ckpt-3", "best/ckpt-3", "best/ckpt-2", None})
            names = {str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()}
            self.assertEqual(names, {"last/checkpoint", "best/checkpoint",
                                     "last/ckpt-3.index", "last/ckpt-3.data-00000-of-00001",
                                     "best/ckpt-2.index", "best/ckpt-2.data-00000-of-00001",
                                     "best/ckpt-3.index", "best/ckpt-3.data-00000-of-00001"})

    def test_restore_requires_exact_files_for_the_selected_prefix(self):
        hashes = self.experiment["implementation"]
        self.assertEqual(self.run_training(hashes), 0)
        self.args.resume = True
        pointer_path = self.args.output / "resume.json"
        pointer = read_json(pointer_path)
        expected = pointer["checkpoint_hashes"]
        other = self.prefix.with_name("ckpt-2")
        self.checkpoint_files(other)
        for changes, message in (({"checkpoint_hashes": {}}, "files or digests differ"),
                                 ({"checkpoint_hashes": expected | {"extra": "x"}}, "files or digests differ"),
                                 ({"checkpoint_hashes": dict.fromkeys(expected, "wrong")}, "files or digests differ"),
                                 ({"checkpoint": "last/ckpt-2"}, "files or digests differ"),
                                 ({"checkpoint": "../outside"}, "outside the checkpoint directory")):
            with self.subTest(changes=changes):
                write_json(pointer_path, pointer | changes)
                with self.assertRaisesRegex(ValueError, message):
                    self.run_training(hashes)
                self.tf.train.Checkpoint.return_value.restore.assert_not_called()
        outside = self.root / "outside"
        self.checkpoint_files(outside / "ckpt-1")
        (self.args.output / "link").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "prefix is outside"):
            native.verified_checkpoint(self.args.output, "link/ckpt-1", expected)
        write_json(pointer_path, pointer)
        self.assertEqual(self.run_training(hashes), 0)
        self.tf.train.Checkpoint.return_value.restore.assert_called_once_with(str(self.prefix))

    def test_prediction_rechecks_exact_best_checkpoint_files_before_restore(self):
        experiment = self.root / "experiment.json"
        write_json(experiment, self.experiment)
        base = self.args.output
        prefix = base / "best/ckpt-1"
        self.checkpoint_files(prefix)
        identity = {"experiment": experiment_fingerprint(self.experiment)}
        hashes = native.checkpoint_hashes(prefix, base)
        manifest = {"identity": identity, "best_checkpoint": "best/ckpt-1", "best_checkpoint_hashes": hashes}
        argv = ["nrx_worker.py", "predict", "--experiment", str(experiment), "--dataset", str(self.args.dataset),
                "--output", str(self.root / "predictions"), "--checkpoint", str(base), "--device", "cpu"]
        frontend = Mock()
        with patch("sys.argv", argv), patch.object(native, "configure", return_value=self.tf), \
             patch.object(native, "Frontend", return_value=frontend), patch.object(native, "implementation_record"), \
             patch.object(native, "read_manifest", return_value={"layout_file": "layout.npz", "layout_sha256": "x"}), \
             patch.object(native, "verify_file"), patch.object(native, "load_npz"), \
             patch.object(native, "dataset", return_value=iter([(None, {"y": [0]}, None)])), \
             patch.object(native, "predict_dataset") as predict:
            write_json(base / "manifest.json", manifest | {"best_checkpoint_hashes": {}})
            with self.assertRaisesRegex(ValueError, "files or digests differ"):
                native.main(self.root)
            restore = self.tf.train.Checkpoint.return_value.restore
            restore.assert_not_called()
            predict.assert_not_called()

    def test_oom_falls_back_to_divisor_and_resume_rejects_bad_microbatch(self):
        class OutOfMemory(Exception):
            pass

        self.tf.errors.ResourceExhaustedError = OutOfMemory
        self.tf.function.return_value.side_effect = OutOfMemory
        hashes = self.experiment["implementation"]
        with patch.object(native.time, "monotonic", side_effect=[0, 0, 3601, 3601, 3601]):
            self.assertEqual(self.run_training(hashes), 2)
        self.assertEqual(self.tf.function.call_count, 2)
        pointer_path = self.args.output / "resume.json"
        pointer = read_json(pointer_path)
        self.assertEqual(pointer["microbatch"], 2)
        self.args.resume = True
        write_json(pointer_path, pointer | {"microbatch": 3})
        with self.assertRaisesRegex(ValueError, "Restored microbatch must divide"):
            self.run_training(hashes)
        self.tf.train.Checkpoint.return_value.restore.assert_not_called()


class NrxBoundaryTests(unittest.TestCase):
    def arrays(self):
        ids = np.arange(2, dtype=np.int64)
        return {"frame_ids": ids, "layout_id": np.asarray("layout"),
                "y": np.ones((2, 1, 1, 14, 48), np.complex64), "no": np.ones(2, np.float32)}

    def test_native_prediction_uses_observation_basename(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, output = root / "dataset", root / "output"
            write_json(dataset / "manifest.json", {})
            shard = {"observations": "nested/000001.obs.npz"}
            other = {"observations": "another/000001.obs.npz"}
            obs = self.arrays()
            frontend = Mock(layout_id="layout", num_coded_bits=4)
            frontend.predict.return_value.numpy.return_value = np.ones((2, 1, 4), np.float32)
            with patch.object(native, "dataset", return_value=[(shard, obs, None),
                    (other, obs | {"frame_ids": obs["frame_ids"] + 2}, None)]):
                native.predict_dataset(frontend, dataset, output, "checkpoint", {})
                native.predict_dataset(frontend, dataset, output, "next-gate", {})
            records = read_json(output / "manifest.json")["shards"]
            self.assertEqual([(record["observations"], record["predictions"]) for record in records],
                             [(shard["observations"], "000001.llr.npz"), (other["observations"], "000001-1.llr.npz")])
            self.assertTrue(all((output / record["predictions"]).is_file() for record in records))

    def test_replay_receiver_rejects_changed_y_and_uses_common_decoder(self):
        calls = []

        def decode(llr):
            calls.append(llr.clone())
            return torch.zeros((len(llr), 1, 848)), torch.ones((len(llr), 1), dtype=torch.bool)

        components = SimpleNamespace(adapter=SimpleNamespace(layout_id="layout", encoder=SimpleNamespace(n=1248)),
                                     receiver=SimpleNamespace(decoder=decode))
        obs = self.arrays()
        receiver = NrxReplayReceiver(components, obs["frame_ids"], obs["y"],
                                     np.ones((2, 1, 1248), np.float32), "layout")
        batch = ObservationBatch(torch.from_numpy(obs["frame_ids"]), torch.from_numpy(obs["y"]),
                                  torch.from_numpy(obs["no"]), "layout")
        result = receiver(batch)
        self.assertEqual(len(calls), 1)
        self.assertTrue(bool(result.tb_crc.all()))
        batch.y = batch.y + 1
        with self.assertRaisesRegex(ValueError, "different observations"):
            receiver(batch)

    def test_native_import_loads_neither_framework(self):
        code = (f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); import fm_receiver.nrx.native; "
                "assert not any(k.split('.')[0] in ('torch', 'tensorflow') for k in sys.modules)")
        subprocess.run([sys.executable, "-I", "-c", code], check=True)
