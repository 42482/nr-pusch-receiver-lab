"""Output isolation at the command-line entry points."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fm_receiver.nrx import native
from fm_receiver.paths import output_path
from scripts import check_dataset, evaluate, make_dataset, nrx_prepare, report

ROOT = Path(__file__).resolve().parents[1]


class OutputPathTests(unittest.TestCase):
    def test_cli_protects_existing_outputs(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            directory = Path(temporary)
            output = directory / "previous"
            output.mkdir()
            sentinel = output / "manifest.json"
            sentinel.write_text("previous result")
            for main, args, target, message in (
                    (report.main, [str(directory / "evaluation")], output, "must be absent or empty"),
                    (check_dataset.main, ["--dataset", str(directory / "dataset")], output, "must be absent or empty"),
                    (lambda: native.main(ROOT), ["probe", "--experiment", "exp", "--dataset", "data"], output,
                     "must be absent or empty"),
                    (lambda: native.main(ROOT), ["predict", "--experiment", "exp", "--dataset", "data"], output,
                     "must be absent or empty"),
                    (nrx_prepare.main, ["--experiment", "exp"], sentinel, "already exists")):
                argv = ["script", *args, "--output", str(target)]
                with self.subTest(argv=argv), patch("sys.argv", argv), redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit):
                        main()
                    self.assertIn(message, stderr.getvalue())
                self.assertEqual(sentinel.read_text(), "previous result")
                self.assertEqual(list(output.iterdir()), [sentinel])

    def test_nrx_prepare_does_not_replace_a_concurrently_created_file(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            output = Path(temporary) / "experiment.json"
            experiment = SimpleNamespace(receiver=SimpleNamespace(kind="nrx"), source={})

            def resolve(*args):
                output.write_text("already committed")
                return {"other": "descriptor"}

            with patch("sys.argv", ["nrx_prepare.py", "--experiment", "exp", "--output", str(output)]), \
                 patch.object(nrx_prepare, "load_experiment", return_value=(experiment, ())), \
                 patch.object(subprocess, "run"), patch.object(nrx_prepare, "prepare_sources", return_value={}), \
                 patch.object(nrx_prepare, "resolve_native_experiment", side_effect=resolve), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                nrx_prepare.main()
            self.assertEqual(output.read_text(), "already committed")
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_commands_reject_outputs_outside_data_root(self):
        entries = [(evaluate.main, ["--dataset", "dataset", "--receiver", "b0=b0"]),
                   (make_dataset.main, ["--testset", "testset.toml"]),
                   (report.main, ["evaluation"]),
                   (check_dataset.main, ["--dataset", "dataset"]),
                   (nrx_prepare.main, ["--experiment", "experiment.toml"])]
        entries += [(lambda: native.main(ROOT), [action, "--experiment", "experiment.json", "--dataset", "data"])
                    for action in ("probe", "train", "predict")]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            outside = directory / "outside"
            with patch("fm_receiver.paths.DATA_ROOT", directory / "allowed"):
                for main, args in entries:
                    stderr = io.StringIO()
                    argv = ["script", *args, "--output", str(outside)]
                    with self.subTest(argv=argv), patch("sys.argv", argv), redirect_stderr(stderr):
                        with self.assertRaises(SystemExit):
                            main()
                        self.assertIn("Generated files must be under", stderr.getvalue())
                self.assertFalse(outside.exists())

    def test_native_and_dataset_check_reject_overlap_before_reading_inputs(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            dataset, validation, checkpoint = (Path(temporary) / name for name in ("data", "validation", "checkpoint"))
            for main, args, protected in (
                    (check_dataset.main, ["--dataset", str(dataset)], dataset),
                    (lambda: native.main(ROOT), ["probe", "--experiment", "exp", "--dataset", str(dataset)], dataset),
                    (lambda: native.main(ROOT), ["train", "--experiment", "exp", "--dataset", str(dataset),
                                                 "--validation", str(validation)], validation),
                    (lambda: native.main(ROOT), ["predict", "--experiment", "exp", "--dataset", str(dataset),
                                                 "--checkpoint", str(checkpoint)], checkpoint)):
                for output in (protected, protected / "nested"):
                    stderr = io.StringIO()
                    argv = ["script", *args, "--output", str(output)]
                    with self.subTest(argv=argv), patch("sys.argv", argv), redirect_stderr(stderr):
                        with self.assertRaises(SystemExit):
                            main()
                        self.assertIn("overlaps input directory", stderr.getvalue())
            alias = Path(temporary) / "alias"
            alias.symlink_to(dataset, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "overlaps input directory"):
                output_path(alias / "nested", dataset)
