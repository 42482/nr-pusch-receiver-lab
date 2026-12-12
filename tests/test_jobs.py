"""Task graph validation and mocked detached scheduling regressions."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, call, patch

from fm_receiver.evaluation.artifacts import resolve_artifact
from fm_receiver.jobs import implementation_hashes
from fm_receiver.jobs import controller as jobs
from fm_receiver.jobs.graph import load_pipeline, output_path
from fm_receiver.jobs.transport import DEPLOY_SCOPE, Transport, Worker, build_deploy_snapshot
from fm_receiver.jobs.worker import atomic_json, read_json, run_job
from fm_receiver.paths import data_path
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
prepare_cache(ROOT)
ROUND1 = ROOT / "configs/pipelines/round1.toml"
NRX = ROOT / "configs/pipelines/nrx_matched.toml"
HEADER = """
name = "example"
max_hours = 3
job_max_hours = 2

[environments.main]
python = ".conda/main/bin/python"
"""


def dispatch_state(graph, name, entry, root=ROOT):
    return {"pipeline": {"sha256": graph.sha256}, "jobs": {name: entry},
            "deadline_epoch": time.time() + 3600, "smoke": False, "source_hashes": implementation_hashes(root)}


class GraphTests(unittest.TestCase):
    def load(self, text, header=HEADER):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "example.toml"
            path.write_text(header + text)
            return load_pipeline(path)

    def test_toml_command_args_resolve_under_checkout_configs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            configs = root / "configs"
            configs.mkdir()
            external = root / "outside.toml"
            external.touch()
            (configs / "link.toml").symlink_to(external)
            path = root / "graph.toml"
            for argument, valid in (("{root}/configs/link_checks/test.toml", True),
                                    ("--config=configs/test.toml", True), ("{root}/outside.toml", False),
                                    ("{run}/generated.toml", False), ("configs/../outside.toml", False),
                                    ("--config={root}/configs/link.toml", False), (str(external), False)):
                with self.subTest(argument=argument):
                    argv = json.dumps(["echo", argument])
                    path.write_text(HEADER + f'\n[[jobs]]\nname = "b0"\ncommand = {argv}\n')
                    if valid:
                        self.assertIn("b0", load_pipeline(path, root=root).jobs)
                    else:
                        with self.assertRaisesRegex(ValueError, "TOML command arguments must be under"):
                            load_pipeline(path, root=root)

    def test_matrix_transitive_job_templates_and_node_environment(self):
        graph = self.load("""
[matrix]
seed = [42, 43]
fold = ["a", "b"]
[environments.nrx]
python = "{root}/nrx/bin/python"
path_prepend = ["nrx/bin", "{root}/tools/{seed}"]
variables = { XLA_FLAGS = "--cuda={root}/nrx", EXAMPLE = "{job:data_{seed}}" }

[[jobs]]
name = "data_{seed}"
command = ["echo", "{output}"]

[[jobs]]
name = "check_{seed}"
deps = ["data_{seed}"]
command = ["echo", "{job:data_{seed}}"]

[[jobs]]
name = "train_{seed}_{fold}"
deps = ["check_{seed}"]
environment = "nrx"
command = ["scripts/train.py", "{job:data_{seed}}/manifest.json", "{seed}", "{fold}", "{job_hours}", "{run}"]
""")
        self.assertEqual(set(graph.jobs), {
            "data_42", "data_43", "check_42", "check_43",
            "train_42_a", "train_42_b", "train_43_a", "train_43_b",
        })
        self.assertEqual(graph.jobs["train_43_b"].deps, ("check_43",))
        self.assertEqual(graph.references["train_43_b"], {"data_43"})
        argv, variables, prepend = graph.render("train_43_b", "/node", "/node/run")
        self.assertEqual(argv, ["/node/nrx/bin/python", "-I", "/node/scripts/train.py",
                               "/node/run/jobs/data_43/output/manifest.json", "43", "b", "2.0", "/node/run"])
        self.assertEqual(variables, {"XLA_FLAGS": "--cuda=/node/nrx", "EXAMPLE": "/node/run/jobs/data_43/output"})
        self.assertEqual(prepend, ["/node/nrx/bin", "/node/tools/43"])
        self.assertEqual(graph.render("data_42", "/node", "/tmp/run")[0],
                         ["echo", "/tmp/run/jobs/data_42/output"])
        self.assertEqual((graph.max_hours, graph.job_max_hours), (3, 2))

    def test_rejects_invalid_graphs(self):
        first = '\n[[jobs]]\nname = "first"\ncommand = ["echo"]\n'
        cases = {
            "duplicate": (first + first, "Duplicate job name"),
            "unknown dependency": (first + 'deps = ["missing"]\n', "Unknown dependency"),
            "cycle": (first + 'deps = ["second"]\n' +
                      '[[jobs]]\nname = "second"\ndeps = ["first"]\ncommand = ["echo"]\n', "cycle"),
            "self": (first + 'deps = ["first"]\n', "cycle"),
            "unknown variable": (first.replace('["echo"]', '["echo", "{missing}"]'), "Unknown template"),
            "unbound matrix": (first.replace('"first"', '"first_{seed}"'), "Unknown matrix"),
            "unrelated job": (first + '[[jobs]]\nname = "second"\ncommand = ["echo", "{job:first}"]\n',
                              "must reference a dependency"),
            "unknown job": (first.replace('["echo"]', '["echo", "{job:missing}"]'), "must reference a dependency"),
            "unknown environment": (first + 'environment = "other"\n', "Undefined environment"),
            "unknown required environment": (first + 'requires = ["other"]\n', "Undefined environment"),
            "invalid smoke template": (first + 'smoke_args = ["{typo}"]\n', "Unknown template"),
            "invalid resume marker": (first + 'resume_when = "../manifest.json"\n', "relative"),
        }
        for label, (text, error) in cases.items():
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, error):
                self.load(text)

    def test_round1_tasks_dependencies_and_commands(self):
        graph = load_pipeline(ROUND1)
        dependencies = {"offline": (), "tdl": (), "testset": (), "report": ("compare_42", "compare_43")}
        for seed in (42, 43):
            for stage in ("outer", "decoder"):
                dependencies[f"overfit_{stage}_{seed}"] = ("tdl",)
                dependencies[f"train_{stage}_{seed}"] = (f"overfit_{stage}_{seed}",)
            dependencies[f"joint_{seed}"] = (f"train_outer_{seed}", f"train_decoder_{seed}")
            dependencies[f"compare_{seed}"] = (f"joint_{seed}", "testset")
        self.assertEqual({name: job.deps for name, job in graph.jobs.items()}, dependencies)
        self.assertEqual({name for name, job in graph.jobs.items() if not job.gpu}, {"offline", "report"})
        self.assertEqual({name for name, job in graph.jobs.items() if job.prefer == "remote"},
                         {name for name in dependencies if name.startswith(("train_", "overfit_", "joint_"))})
        run = ROOT / "results/runs/round1/test"

        def argv(name, **options):
            return graph.render(name, ROOT, run, **options)[0]

        dataset, compare = argv("testset"), argv("compare_42")
        self.assertIn(str(ROOT / "scripts/make_dataset.py"), dataset)
        self.assertIn(str(ROOT / "configs/testsets/round1_paired.toml"), dataset)
        self.assertIn(str(ROOT / "scripts/evaluate.py"), compare)
        self.assertEqual(compare[compare.index("--dataset") + 1], dataset[dataset.index("--output") + 1])
        self.assertIn(f"b1=b1:checkpoint={output_path(run, 'train_outer_42')}/best.pt", compare)
        self.assertIn(f"b2=b2:checkpoint={output_path(run, 'joint_42')}/best.pt", compare)
        self.assertIn("training_seed=42", compare)
        joint = argv("joint_42")
        self.assertIn(f"outer={output_path(run, 'train_outer_42')}/best.pt", joint)
        self.assertIn(f"inner={output_path(run, 'train_decoder_42')}/best.pt", joint)
        self.assertIn(str(ROOT / "configs/experiments/b2.toml"), joint)
        self.assertEqual(joint[joint.index("--max-hours") + 1], str(graph.job_max_hours))
        overfit = argv("overfit_outer_42")
        self.assertIn(str(ROOT / "configs/experiments/b1.toml"), overfit)
        self.assertIn("--overfit", overfit)
        self.assertNotIn("--steps", overfit)
        self.assertNotIn("--eval-interval", overfit)
        self.assertNotIn("--overfit", argv("overfit_outer_42", smoke=True))
        self.assertIn("--steps", argv("overfit_outer_42", smoke=True))
        self.assertIn("--diagnostic", argv("tdl", smoke=True))
        self.assertEqual(argv("report")[-2:], [str(output_path(run, f"compare_{seed}")) for seed in (42, 43)])

    def test_nrx_tasks_dependencies_and_diagnostics(self):
        graph = load_pipeline(NRX)
        dependencies = {"prepare": (), "data_overfit": ("prepare",), "data_validation": ("prepare",),
                        "oracle": ("data_overfit",), "probe": ("oracle",), "testset": ("train_42", "train_43"),
                        "report": ("compare_42", "compare_43")}
        for seed in (42, 43):
            dependencies[f"overfit_{seed}"] = ("probe",)
            dependencies[f"data_train_{seed}"] = ("overfit_42", "overfit_43")
            dependencies[f"train_{seed}"] = (f"data_train_{seed}", "data_validation")
            dependencies[f"predict_{seed}"] = ("testset", f"train_{seed}")
            dependencies[f"compare_{seed}"] = (f"predict_{seed}", "testset")
        self.assertEqual({name: job.deps for name, job in graph.jobs.items()}, dependencies)
        self.assertFalse(graph.jobs["prepare"].gpu)
        self.assertEqual(graph.jobs["prepare"].requires, ("nrx",))
        run = Path("/node/results/runs/nrx_matched/test")
        train, variables, prepend = graph.render("train_43", "/node", run, resume=True, smoke=True)
        self.assertEqual(train[:3], ["/node/.conda/nrx-reference/bin/python", "-I", "/node/scripts/nrx_worker.py"])
        self.assertEqual(train[train.index("--max-hours") + 1], str(graph.job_max_hours))
        self.assertIn(str(output_path(run, "data_train_43")), train)
        self.assertIn(str(output_path(run, "data_validation")), train)
        self.assertIn(str(output_path(run, "prepare") / "experiment.json"), train)
        self.assertEqual(train[-3:], ["--steps", "1", "--resume"])
        self.assertTrue(variables["XLA_FLAGS"].startswith("--xla_gpu_cuda_data_dir=/node/"))
        self.assertTrue(prepend[0].endswith("site-packages/nvidia/cuda_nvcc/bin"))
        export = graph.render("data_train_42", "/node", run)[0]
        self.assertNotIn("--frames", export)
        self.assertEqual(graph.render("data_train_42", "/node", run, smoke=True)[0][-2:], ["--frames", "16"])
        self.assertIn("--overfit", graph.render("overfit_42", "/node", run)[0])
        self.assertNotIn("--overfit", graph.render("overfit_42", "/node", run, smoke=True)[0])
        self.assertIn("--frames-per-point", graph.render("testset", "/node", run, smoke=True)[0])
        compare = graph.render("compare_43", "/node", run)[0]
        self.assertIn("b1=b1:checkpoint=@round1/train_outer_43", compare)
        self.assertIn("b2=b2:checkpoint=@round1/joint_43", compare)
        self.assertIn(f"nrx=nrx:predictions={output_path(run, 'predict_43')}", compare)
        self.assertIn("training_seed=43", compare)


class DeployTests(unittest.TestCase):
    required = (
        "pyproject.toml", "src/fm_receiver/__init__.py", "configs/screenrc",
        "scripts/run_jobs.sh", "scripts/jobs.py", "scripts/setup_env.sh", "scripts/setup_nrx_env.sh",
        "environments/main/environment.yml", "environments/main/requirements.lock.txt",
        "environments/main/conda-linux-64.lock", "environments/nrx/conda-linux-64.lock",
        "environments/nrx/requirements.lock.txt", "environments/nrx/upstream.json",
    )

    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp")))
        self.root = self.base / "checkout"
        self.root.mkdir()
        self.remote = self.base / "worker's directory"
        self.log = self.base / "setup.log"
        self.parent = self.root / ".cache/deploy"
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        env.update({
            "HOME": str(self.base), "XDG_CONFIG_HOME": str(self.base), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CEILING_DIRECTORIES": str(self.base),
        })
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.real_run = subprocess.run
        self.git("init", "-q")
        self.assertEqual(Path(self.git("rev-parse", "--absolute-git-dir")), self.root / ".git")
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test")
        self.write(".gitignore", b"/.cache/\n.pytest_cache/\n.env\n/configs/workers.local.toml\n"
                                 b"__pycache__/\n*.egg-info/\n*.pyc\n__pycache__old/\n*.egg-info.old/\n")
        self.write("docs/x.md")
        for name in self.required:
            self.write(name)
        (self.root / "scripts/run_jobs.sh").chmod(0o755)
        self.sha = self.revision(".gitignore", "docs/x.md", *self.required)

        # Only the target checks run in Bash, against a directory inside this fixture.
        self.transport = Transport(self.root, Worker("worker", str(self.remote), host=""))
        self.transport.shell = Mock(side_effect=lambda script: self.real_run(
            ["bash", "-c", script], capture_output=True, text=True, check=True))
        self.transport.copy = Mock()
        self.install = Mock(return_value=subprocess.CompletedProcess([], 0))
        self.git_run = Mock(wraps=self.real_run)
        self.enterContext(patch.object(subprocess, "run", self.offline_run))

    def offline_run(self, argv, **kwargs):
        if argv[0] == "git":
            return self.git_run(argv, **kwargs)
        if argv[0] == "ssh":
            return self.install(argv, **kwargs)
        self.assertEqual(argv[0], "rsync")
        self.assertNotIn("-e", argv)
        return self.real_run(argv, **kwargs)

    def git(self, *args):
        return self.real_run(["git", "-C", str(self.root), *args], capture_output=True,
                             text=True, check=True).stdout.strip()

    def revision(self, *paths):
        if paths:
            self.git("update-index", "--add", "--remove", "--", *paths)
        sha = self.git("commit-tree", self.git("write-tree"), "-m", "fixture")
        self.git("update-ref", "HEAD", sha)
        return sha

    def write(self, name, content=b"data\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def assert_rejected(self, message):
        with self.assertRaisesRegex(RuntimeError, re.escape(message)) as error:
            self.transport.deploy(self.log)
        self.transport.shell.assert_not_called()
        self.transport.copy.assert_not_called()
        self.install.assert_not_called()
        self.assertFalse(any((self.transport.root / ".cache/deploy").glob("*")))
        report = {}
        jobs._failure(report, error.exception, "deployment")
        self.assertIsInstance(error.exception.args[0], str)
        serialized = json.dumps(report)
        self.assertEqual(json.loads(serialized)["error"], str(error.exception))
        return serialized

    def test_fixture_isolates_inherited_git_environment(self):
        # Give the outer fixture a distinct HEAD, index and identity.
        self.git("config", "user.name", "outer")
        self.write("notes.md")
        self.revision("notes.md")
        outer = self.root / ".git"

        def outer_state():
            return (self.git("rev-parse", "HEAD"), (outer / "HEAD").read_bytes(),
                    (outer / "index").read_bytes(), (outer / "config").read_bytes())

        before = outer_state()
        inherited = {"GIT_DIR": str(outer), "GIT_INDEX_FILE": str(outer / "index"),
                     "GIT_WORK_TREE": str(self.root)}
        with patch.dict(os.environ, inherited), patch.object(subprocess, "run", self.real_run):
            inner = DeployTests()
            try:
                inner.setUp()
                self.assertTrue(inherited.keys().isdisjoint(os.environ))
                inner.transport.deploy(inner.log)
                inner.install.assert_called_once()
            finally:
                inner.doCleanups()
        self.assertEqual(outer_state(), before)

    def test_snapshot_matches_commit_and_hashes(self):
        names = ("configs/空 格.toml", "configs/#name", "configs/;name", "configs/a\tb\nc")
        for name in names:
            self.write(name, b"\x00\n\xff\n")
        self.write(".gitattributes", b"configs/screenrc export-ignore\n")
        sha = self.revision(".gitattributes", *names)
        for name in ("notes.md", "private/secret.txt", ".env", ".pytest_cache/x",
                     "src/sub/__pycache__/x.pyc", "src/sub/project.egg-info/info", "src/x.pyc",
                     "configs/workers.local.toml"):
            self.write(name)
        self.git("config", "core.autocrlf", "true")
        self.git("config", "tar.umask", "0077")
        snapshot = self.base / "snapshot"
        self.assertEqual(build_deploy_snapshot(self.root, snapshot), sha)
        files = {str(p.relative_to(snapshot)) for p in snapshot.rglob("*") if p.is_file()}
        self.assertEqual(files, set(self.required) | set(names))
        self.assertEqual(implementation_hashes(snapshot), implementation_hashes(self.root))
        for name in files:
            self.assertEqual((snapshot / name).read_bytes(), (self.root / name).read_bytes())
            self.assertEqual((snapshot / name).stat().st_mode & 0o777, 0o755 if name == "scripts/run_jobs.sh" else 0o644)
        commands = [item.args[0][3:] for item in self.git_run.call_args_list]
        self.assertIn(["diff", "--quiet", sha, "--", *DEPLOY_SCOPE], commands)
        self.assertIn(["diff", "--cached", "--quiet", sha, "--", *DEPLOY_SCOPE], commands)
        self.assertIn(["ls-tree", "-r", "-z", "--full-tree", sha, "--", *DEPLOY_SCOPE], commands)
        self.assertIn(["status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all",
                       "--ignored=matching", "--", *DEPLOY_SCOPE], commands)
        self.assertEqual(commands.count(["cat-file", "--batch"]), 1)

    def test_rejects_untracked_and_disallowed_ignored_files(self):
        untracked = ("src/private/secret.txt", "configs/private/n.txt", "configs/sub/workers.local.toml")
        ignored = ("scripts/.env", "src/__pycache__old/x", "src/pkg.egg-info.old/x")
        for name in (*untracked, *ignored):
            with self.subTest(name=name):
                path = self.write(name)
                self.assert_rejected("Unexpected working tree entry" if name in untracked else "Unexpected ignored entry")
                path.unlink()
                if name.startswith("src/"):
                    path.parent.rmdir()

    def test_rejects_modified_and_staged_files(self):
        path = self.write("scripts/jobs.py", b"modified")
        self.assert_rejected("Uncommitted changes")
        self.git("update-index", "scripts/jobs.py")
        path.write_bytes(b"data\n")
        # The work tree matches HEAD again, but the index does not.
        self.assert_rejected("Uncommitted changes")
        self.git("update-index", "scripts/jobs.py")
        self.write("configs/new.toml")
        self.git("update-index", "--add", "configs/new.toml")
        self.assert_rejected("Uncommitted changes")

    def test_rejects_symlink_and_gitlink(self):
        link = self.root / "configs/link"
        link.symlink_to("screenrc")
        self.revision("configs/link")
        self.assert_rejected("regular files")
        link.unlink()
        (self.root / "configs/module").mkdir()
        self.git("update-index", "--add", "--cacheinfo", f"160000,{self.sha},configs/module")
        self.revision("configs/link")
        self.assert_rejected("regular files")

    def test_rejects_tracked_exclusions(self):
        for name in ("configs/file.tmp", "configs/example.tmp/settings.toml", "configs/sub/workers.local.toml",
                     "src/workers.local.toml/example.py", "configs/__pycache__/file", "configs/pkg.egg-info/file"):
            with self.subTest(name=name):
                path = self.write(name)
                self.revision(name)
                self.assert_rejected("deployment exclusions")
                path.unlink()
                self.git("update-index", "--remove", name)

    def test_rejects_missing_required_files(self):
        for name in self.required:
            with self.subTest(name=name):
                (self.root / name).unlink()
                self.revision(name)
                self.assertEqual(self.git("status", "--porcelain"), "")
                self.assert_rejected("Missing required deployment files: " + name)
                self.write(name)
                self.git("update-index", "--add", name)

    def test_rejects_unhashed_file_and_hash_mismatches(self):
        extra = self.write("src/data.json")
        self.revision("src/data.json")
        self.assert_rejected("hashed file sets differ")
        extra.unlink()
        self.revision("src/data.json")
        cache = self.write("configs/__pycache__/x.pyc")
        self.assert_rejected("working tree hashes differ")
        cache.unlink()
        self.git("config", "core.autocrlf", "true")
        script = self.root / "scripts/jobs.py"
        script.unlink()
        self.git("checkout-index", "-u", "--", "scripts/jobs.py")
        self.assertEqual(script.read_bytes(), b"data\r\n")
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assert_rejected("working tree hashes differ")

    def test_rejects_wrong_git_root_and_missing_git(self):
        self.transport.root = self.base / "non-git"
        self.assert_rejected("git rev-parse failed")
        self.transport.root = self.root / "subdir"
        self.assert_rejected("Git top-level")
        self.transport.root = self.root
        with tempfile.TemporaryDirectory(dir=self.base) as empty, patch.dict(os.environ, PATH=empty):
            self.assert_rejected("Cannot build deployment snapshot")

    def test_rejects_git_timeout_and_diff_errors(self):
        root = "/fixture/checkout"
        argv = ["git", "-C", root, "rev-parse", "--show-toplevel"]
        self.git_run.side_effect = subprocess.TimeoutExpired(argv, 60, output=b"partial-output", stderr=b"git-stderr")
        message = "git rev-parse timed out after 60s"
        serialized = self.assert_rejected(message)
        self.assertEqual(json.loads(serialized)["error"], message)
        for value in (root, "partial-output", "git-stderr"):
            self.assertNotIn(value, serialized)

        def fail_diff(argv, **kwargs):
            if "diff" in argv and ("--cached" in argv) == cached:
                return subprocess.CompletedProcess(argv, 128, stderr=b"failed")
            return self.real_run(argv, **kwargs)

        self.git_run.side_effect = fail_diff
        for cached in (False, True):
            with self.subTest(cached=cached):
                self.assert_rejected("git diff failed with exit code 128")

    def change_git_output(self, argument, change):
        def run(argv, **kwargs):
            result = self.real_run(argv, **kwargs)
            if argument in argv:
                result.stdout = change(result.stdout)
            return result

        self.git_run.side_effect = run

    def test_rejects_invalid_sha_status_and_tree_paths(self):
        self.change_git_output("HEAD^{commit}", lambda _: b"a" * 64 + b"\n")
        self.assert_rejected("SHA-1 repository")
        for status, message in ((b"?? src/file.pyc\0", "working tree entry"),
                                (b"!!xsrc/file.pyc\0", "working tree entry"),
                                (b"!! src/file.pyc", "Truncated")):
            with self.subTest(status=status):
                self.change_git_output("status", lambda _: status)
                self.assert_rejected(message)
        self.change_git_output("ls-tree", lambda output: output.replace(b" blob ", b" tree ", 1))
        self.assert_rejected("regular files")
        for path in (b"/src/x", b"src//x", b"src/./x", b"configs/../x", b"docs/x.md"):
            with self.subTest(path=path):
                self.change_git_output("ls-tree", lambda output: output.replace(b"configs/screenrc", path))
                self.assert_rejected("Invalid path")

    def test_rejects_corrupt_blob_batch(self):
        def signed_size(output, sign):
            header, body = output.split(b"\n", 1)
            prefix, size = header.rsplit(b" ", 1)
            return prefix + b" " + sign + size + b"\n" + body

        def flip_content_bit(output):
            header, body = output.split(b"\n", 1)
            self.assertGreater(int(header.rsplit(b" ", 1)[1]), 0)
            return header + b"\n" + bytes([body[0] ^ 1]) + body[1:]

        changes = {
            "missing": lambda out: out[:40] + b" missing\n",
            "oid": lambda out: b"0" * 40 + out[40:],
            "type": lambda out: out.replace(b" blob ", b" tree ", 1),
            "negative": lambda out: signed_size(out, b"-"),
            "nondecimal": lambda out: signed_size(out, b"+"),
            "truncated": lambda out: out[:-2],
            "terminator": lambda out: out[:-1] + b"x",
            "trailing": lambda out: out + b"x",
            "checksum": flip_content_bit,
        }
        for case, change in changes.items():
            with self.subTest(case=case):
                self.change_git_output("cat-file", change)
                self.assert_rejected("checksum mismatch" if case == "checksum" else "git cat-file")

    def test_snapshot_storage_is_confined_and_exclusive(self):
        with patch("fm_receiver.paths.DATA_ROOT", self.remote):
            self.assert_rejected("Cannot create deployment snapshot")
        self.assertFalse(self.parent.exists())
        snapshot = self.base / "snapshot"
        snapshot.mkdir()
        (snapshot / "configs").symlink_to(self.base)
        with self.assertRaisesRegex(RuntimeError, "escapes snapshot"):
            build_deploy_snapshot(self.root, snapshot)
        self.assertFalse((self.base / "screenrc").exists())
        (snapshot / "configs").unlink()
        (snapshot / "configs").mkdir()
        existing = snapshot / "configs/screenrc"
        existing.write_bytes(b"original")
        with self.assertRaises(RuntimeError):
            build_deploy_snapshot(self.root, snapshot)
        self.assertEqual(existing.read_bytes(), b"original")
        existing.unlink()
        (snapshot / "notes.md").touch()
        with self.assertRaisesRegex(RuntimeError, "Snapshot file set differs"):
            build_deploy_snapshot(self.root, snapshot)

    def test_first_deploy_checks_modes_and_copy_arguments(self):
        self.assertFalse(self.parent.exists())

        def inspect(source, destination, **kwargs):
            path = Path(source)
            self.assertTrue((self.remote / ".fmrx-worker").is_file())
            self.assertTrue(path.exists())
            if path.name == "scripts":
                self.assertEqual((path / "run_jobs.sh").stat().st_mode & 0o777, 0o755)
                self.assertEqual((path / "jobs.py").stat().st_mode & 0o777, 0o644)

        self.transport.copy.side_effect = inspect
        previous = os.umask(0o077)
        try:
            self.transport.deploy(self.log)
        finally:
            os.umask(previous)
        self.transport.shell.assert_called_once()
        calls = self.transport.copy.call_args_list
        snapshot = Path(calls[0].args[0]).parent
        self.assertEqual(snapshot.parent, self.parent)
        expected = [call(str(snapshot / name) + "/", str(self.remote / name) + "/",
                         excludes=("__pycache__/", "*.egg-info/", "/workers.local.toml"),
                         delete=True, checksum=True) for name in ("src", "scripts", "configs", "environments")]
        expected.append(call(snapshot / "pyproject.toml", self.remote / "pyproject.toml", checksum=True))
        self.assertEqual(calls, expected)
        self.install.assert_called_once()
        self.assertIn("bash scripts/setup_env.sh", self.install.call_args.args[0][-1])
        self.assertFalse(snapshot.exists())

    def assert_target_rejected(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.transport.deploy(self.log)
        self.assertEqual(error.exception.returncode, 2)
        self.transport.copy.assert_not_called()
        self.install.assert_not_called()
        self.assertFalse(any(self.parent.iterdir()))

    def test_rejects_symlinked_worker_root(self):
        managed = self.base / "managed"
        self.remote.symlink_to(managed)
        with self.subTest(target="dangling"):
            self.assert_target_rejected()
        managed.mkdir()
        (managed / ".fmrx-worker").touch()
        with self.subTest(target="managed"):
            self.assert_target_rejected()

    def test_rejects_unsafe_worker_targets_before_copy(self):
        for name in ("src", "scripts", "configs", "environments", "pyproject.toml", ".fmrx-worker"):
            directory = name not in ("pyproject.toml", ".fmrx-worker")
            for kind in ("link", "dangling", "wrong type", "missing marker"):
                if kind == "missing marker" and name != ".fmrx-worker":
                    continue
                with self.subTest(name=name, kind=kind), tempfile.TemporaryDirectory(dir=self.base) as tmp:
                    root = Path(tmp)
                    self.transport.worker.root = tmp
                    if name != ".fmrx-worker":
                        (root / ".fmrx-worker").touch()
                    path = root / name
                    if kind == "link":
                        path.symlink_to(self.root if directory else self.root / "pyproject.toml")
                    elif kind == "dangling":
                        path.symlink_to("missing")
                    elif kind == "wrong type":
                        if directory:
                            path.touch()
                        else:
                            path.mkdir()
                    self.assert_target_rejected()

    def test_cleans_snapshot_on_copy_and_install_failures(self):
        self.transport.copy.side_effect = OSError("copy failed")
        with self.assertRaisesRegex(OSError, "copy failed"):
            self.transport.deploy(self.log)
        self.install.assert_not_called()
        self.assertFalse(any(self.parent.iterdir()))
        self.transport.copy.side_effect = None
        self.install.return_value.returncode = 1
        with self.assertRaisesRegex(RuntimeError, "environment setup failed"):
            self.transport.deploy(self.log)
        self.assertFalse(any(self.parent.iterdir()))

    def test_local_rsync_mirrors_snapshot_with_checksum(self):
        local = Transport(self.root, Worker("local", str(self.remote)))
        keep = ("src/__pycache__/x.pyc", "src/pkg.egg-info/info", "src/cache.tmp",
                "configs/workers.local.toml", "docs/old.md")
        remove = ("src/old.py", "scripts/old", "configs/sub/workers.local.toml", "environments/nrx/old.lock")
        for name in (*keep, *remove, ".fmrx-worker", "pyproject.toml"):
            path = self.remote / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

        def mirror(source, destination, **kwargs):
            if Path(source).name == "scripts":
                original = Path(source) / "run_jobs.sh"
                stale = Path(destination) / "run_jobs.sh"
                stale.write_bytes(b"stale")
                self.assertEqual(stale.stat().st_size, original.stat().st_size)
                os.utime(stale, ns=(original.stat().st_atime_ns, original.stat().st_mtime_ns))
            local.copy(source, destination, **kwargs)

        self.transport.copy.side_effect = mirror
        self.transport.deploy(self.log)
        for name in keep:
            self.assertTrue((self.remote / name).is_file(), name)
        for name in remove:
            self.assertFalse((self.remote / name).exists(), name)
        script = self.remote / "scripts/run_jobs.sh"
        self.assertEqual(script.read_bytes(), b"data\n")
        self.assertEqual(script.stat().st_mode & 0o777, 0o755)
        self.assertEqual(implementation_hashes(self.remote), implementation_hashes(self.root))

    def test_ordinary_copy_omits_checksum(self):
        local = Transport(self.root, Worker("local", str(self.remote)))
        with patch.object(subprocess, "run") as run:
            local.copy(self.root / "docs/x.md", self.base / "x.md")
        self.assertNotIn("--checksum", run.call_args.args[0])


class ExecutionTests(unittest.TestCase):
    def test_dispatch_is_persisted_before_launch_and_budget_uses_state_limit(self):
        graph = load_pipeline(NRX)
        name = "train_42"
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            run = Path(temporary)
            entry = {"status": "pending", "attempt": 1}
            output = output_path(run, name)
            output.mkdir(parents=True)
            atomic_json(output / "resume.json", {"elapsed_seconds": 8 * 3600})
            state = dispatch_state(graph, name, entry)
            now = time.time()
            state.update(deadline_epoch=now + 4 * 3600, job_max_hours=12)
            transport = Mock(worker=Worker("local", str(ROOT)))
            persisted = []

            def command(argv):
                if "screen" in argv:
                    self.assertEqual(persisted, [entry])
                    self.assertEqual(entry["status"], "dispatching")
                    self.assertIn(entry["session"], argv)
                    self.assertTrue(entry["dispatch"])
                return Mock()

            transport.command.side_effect = command
            with patch.object(jobs.time, "time", return_value=now):
                jobs.start_job(transport, run, graph, name, "GPU-test", state, lambda: persisted.append(dict(entry)))
            self.assertEqual([job["status"] for job in persisted], ["dispatching", "running"])
            spec = read_json(jobs._spec_path(run, name, entry["dispatch"]))
            self.assertEqual(spec["max_hours"], 4)
            self.assertIn("--resume", spec["argv"])
            self.assertEqual(spec["argv"][spec["argv"].index("--max-hours") + 1], "12.0")

    def test_poll_recovers_dispatch_without_session_or_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            remote = Worker("remote", "/remote", host="example.invalid")
            transport = Mock(worker=remote)
            run = root / "run"
            spec = jobs._spec_path(Path(remote.root) / "run", "trainer", "current")
            status_command = ["test", "-e", str(spec.with_suffix(".status.json"))]
            missing = subprocess.CalledProcessError(1, "cat", stderr="No such file or directory")
            no_session = subprocess.CalledProcessError(1, "screen", output="No screen session found.\n")
            unavailable = subprocess.CalledProcessError(255, "ssh")
            finished = Mock(stdout='{"dispatch":"current","status":"completed"}')
            for before, screen, status, retry, after in (
                    ("dispatching", no_session, missing, [], "pending"),
                    ("running", no_session, missing, [], "pending"),
                    ("unknown", no_session, missing, [], "pending"),
                    ("dispatching", Mock(), missing, [], "running"),
                    ("dispatching", no_session, Mock(), [finished], "completed"),
                    ("dispatching", unavailable, None, [], "unknown")):
                with self.subTest(before=before, after=after, screen=screen):
                    entry = {"status": before, "dispatch": "current", "session": "fmrx-job-current", "attempt": 2,
                             "started_epoch": time.time() - 120}
                    transport.reset_mock()
                    transport.command.side_effect = [missing, screen] + ([status] if status is not None else []) + retry
                    with patch.object(jobs, "ROOT", root), patch.object(jobs, "_pull_job"):
                        jobs._poll_job(transport, run, "trainer", entry)
                    self.assertEqual(entry["status"], after)
                    self.assertIn("fmrx-job-current", transport.command.call_args_list[1].args[0])
                    if status is not None:
                        self.assertEqual(transport.command.call_args_list[2].args[0], status_command)
                    if after == "pending":
                        self.assertEqual(entry, {"status": "pending", "attempt": 3, "previous_dispatch": "current",
                                                 "reset_reason": "dispatch_without_session_or_status"})
                    else:
                        self.assertEqual(entry["attempt"], 2)

    def test_worker_exit_contract_and_diagnostic_manifest(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as directory:
            directory = Path(directory)
            spec = {"name": "test", "root": str(ROOT), "output": str(directory / "job"),
                    "gpu_uuid": None, "max_hours": .01, "smoke": True,
                    "variables": {"JOB_VALUE": "worker-ok"}, "path_prepend": ["/job/bin"],
                    "argv": [sys.executable, "-I", "-c",
                             "import os; print(os.environ['JOB_VALUE'], os.environ['PATH'].split(':')[0])"]}
            spec_path = directory / "spec.json"
            atomic_json(spec_path, spec)
            self.assertEqual(run_job(spec_path), 0)
            self.assertEqual(read_json(directory / "job/job_status.json")["status"], "completed")
            self.assertIn("worker-ok /job/bin", (directory / "job/job.log").read_text())
            self.assertEqual(read_json(directory / "job/output/manifest.json"),
                             {"status": "completed", "diagnostic": True, "formal": False})
            spec.update(argv=[sys.executable, "-I", "-c", "raise SystemExit(7)"], smoke=False)
            atomic_json(spec_path, spec)
            self.assertEqual(run_job(spec_path), 2)
            self.assertEqual(read_json(directory / "job/job_status.json")["exit_code"], 7)
        with self.assertRaises(ValueError):
            data_path("/home/someone/forbidden-output")

    def test_nrx_gpu_probe_does_not_import_torch(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as directory:
            directory = Path(directory)
            spec = {"name": "test", "root": str(ROOT), "output": str(directory / "job"),
                    "gpu_uuid": "GPU-test", "max_hours": .01, "environment": "nrx",
                    "variables": {"XLA_FLAGS": "ready"}, "path_prepend": ["/job/bin"],
                    "argv": [sys.executable, "-I", "-c", "print('job-ok')"]}
            spec_path = directory / "spec.json"
            atomic_json(spec_path, spec)
            with patch("fm_receiver.jobs.worker.subprocess.run") as probe:
                self.assertEqual(run_job(spec_path), 0)
            self.assertEqual(probe.call_args.args[0],
                             ["nvidia-smi", "-i", "GPU-test", "--query-gpu=uuid", "--format=csv,noheader"])
            env = probe.call_args.kwargs["env"]
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-test")
            self.assertEqual(env["XLA_FLAGS"], "ready")

    def test_gpu_lock_survives_worker_sigkill_until_task_exits(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            directory = Path(temporary)
            started, release = directory / "started", directory / "release"
            task = ("from pathlib import Path\nimport sys, time\n"
                    "Path(sys.argv[1]).touch()\n"
                    "deadline = time.monotonic() + 10\n"
                    "while not Path(sys.argv[2]).exists() and time.monotonic() < deadline:\n    time.sleep(.02)\n")
            spec = directory / "spec.json"
            atomic_json(spec, {"name": "test", "root": str(directory), "output": str(directory / "job"),
                               "gpu_uuid": "GPU-lock-test", "max_hours": 1,
                               "argv": [sys.executable, "-I", "-c", task, str(started), str(release)]})
            worker = ("import sys; sys.path.insert(0, sys.argv[1]); from fm_receiver.jobs import worker; "
                      "worker._gpu_probe = lambda *args: None; raise SystemExit(worker.run_job(sys.argv[2]))")
            process = subprocess.Popen([sys.executable, "-I", "-B", "-c", worker, str(ROOT / "src"), str(spec)])
            try:
                deadline = time.monotonic() + 5
                while not started.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue(started.exists())
                process.kill()
                process.wait(timeout=5)
                with (directory / ".cache/locks/GPU-lock-test.lock").open("a") as lock:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    release.touch()
                    deadline = time.monotonic() + 5
                    while True:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() >= deadline:
                                self.fail("GPU lock remained held after the task exited")
                            time.sleep(.02)
            finally:
                release.touch(exist_ok=True)
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)

    def test_preflight_reports_capacity_and_driver_failures_without_crashing(self):
        graph = load_pipeline(ROUND1)
        transport = Mock(worker=Worker("worker", str(ROOT), expected_gpus=3))
        transport.command.side_effect = [
            Mock(stdout="worker-host\n"), Mock(stdout="GPU-one, 0, 22000, RTX 3090\n"),
        ]
        result = jobs.preflight(transport, graph, check_python=False)
        self.assertFalse(result["ready"])
        self.assertEqual(result["failed_stage"], "gpu_capacity")
        transport.command.side_effect = [
            Mock(stdout="worker-host\n"), subprocess.CalledProcessError(9, [], output="Driver unavailable", stderr=""),
        ]
        result = jobs.preflight(transport, graph, check_python=False)
        self.assertFalse(result["ready"])
        self.assertEqual(result["failed_stage"], "gpu_inventory")
        self.assertIn("Driver unavailable", result["detail"])

    def test_preflight_capabilities_and_dispatch_preference(self):
        graph = load_pipeline(NRX)
        local = Mock(worker=Worker("local", str(ROOT)))
        remote = Mock(worker=Worker("remote", "/remote/root", host="example.invalid"))
        local.command.side_effect = [Mock(stdout="node"), Mock(stdout="GPU-one, 0, 20000, GPU"),
                                     Mock(stdout='{"torch":"2.11.0+cu128"}'), Mock(stdout='{"prefix":"test"}')]
        remote.command.side_effect = [Mock(stdout="remote"), Mock(stdout="GPU-two, 0, 20000, GPU"),
                                      Mock(stdout='{"torch":"2.11.0+cu128"}'), FileNotFoundError("NRX missing")]
        transports = {"local": local, "remote": remote}
        reports = {name: jobs.preflight(node, graph) for name, node in transports.items()}
        self.assertTrue(reports["local"]["environments"]["nrx"]["ready"])
        self.assertTrue(reports["remote"]["ready"])
        self.assertIn("NRX missing", reports["remote"]["environments"]["nrx"]["error"])
        self.assertIn("nrx/environment.py", local.command.call_args.args[0][2])
        self.assertEqual(jobs._candidates(graph.jobs["train_42"], transports, reports, set()),
                         [(local, "GPU-one")])
        self.assertEqual(jobs._candidates(graph.jobs["train_42"], transports, reports, {"GPU-one"}), [])
        self.assertEqual(jobs._candidates(graph.jobs["prepare"], transports, reports, set()), [(local, None)])
        outer = load_pipeline(ROUND1).jobs["train_outer_42"]
        self.assertEqual(jobs._candidates(outer, transports, reports, set()),
                         [(remote, "GPU-two"), (local, "GPU-one")])

    def test_prepare_gate_does_not_launch_jobs(self):
        worker = Worker("controller", str(ROOT))
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as directory:
            output = Path(directory) / "prepare"
            result = Mock(stdout=json.dumps(implementation_hashes(ROOT)))
            report = {"ready": True, "environments": {"main": {"ready": True}}}
            with patch.object(jobs, "Transport") as transport, patch.object(jobs, "preflight", return_value=report), \
                 redirect_stdout(io.StringIO()):
                transport.return_value.command.return_value = result
                self.assertEqual(jobs.prepare_workers([worker], output, load_pipeline(ROUND1)), 0)
                transport.return_value.deploy.assert_not_called()
                for command in transport.return_value.command.call_args_list:
                    self.assertNotIn("screen", command.args[0])
            state = read_json(output / "state.json")
            self.assertEqual(state["status"], "ready")
            self.assertFalse(state["training_started"])

    def test_connect_reuses_an_authenticated_master(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = Transport(Path(directory), Worker("remote", "/remote/root", host="example.invalid"))
            with patch("fm_receiver.jobs.transport.subprocess.run",
                       return_value=subprocess.CompletedProcess([], 0)) as run:
                transport.connect()
                self.assertEqual(run.call_count, 1)
                self.assertIn("check", run.call_args.args[0])

    def test_remote_comparison_syncs_testset_and_transitive_checkpoints(self):
        graph = load_pipeline(ROUND1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, remote = root / "run", root / "remote"
            for dependency in ("testset", "joint_42", "train_outer_42"):
                output_path(run, dependency).mkdir(parents=True)
            transport = Mock(worker=Worker("remote", str(remote), host="example.invalid"))
            entry = {"status": "pending", "attempt": 0}
            state = dispatch_state(graph, "compare_42", entry, root)
            with patch.object(jobs, "ROOT", root):
                jobs.start_job(transport, run, graph, "compare_42", "GPU-test", state, Mock())
            for dep in ("testset", "joint_42", "train_outer_42"):
                self.assertIn(call(str(output_path(run, dep)) + "/", str(output_path(remote / "run", dep)) + "/"),
                              transport.copy.call_args_list)
            spec = read_json(jobs._spec_path(run, "compare_42", entry["dispatch"]))
            self.assertIn(str(output_path(remote / "run", "testset")), spec["argv"])
            self.assertIn("screen", transport.command.call_args.args[0])

    def test_registered_artifacts_stage_inside_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "results/pipelines/old/model.pt"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"model")
            registry = root / "configs/artifacts/history.toml"
            registry.parent.mkdir(parents=True)
            digest = hashlib.sha256(b"model").hexdigest()
            registry.write_text(f'[model]\npath = "{source.relative_to(root)}"\nsha256 = "{digest}"\n')
            directory = root / "run/jobs/compare"
            remote = Path("/remote/run/jobs/compare")
            transport = Mock(worker=Worker("remote", "/remote", host="example.invalid"))
            with patch.object(jobs, "ROOT", root):
                jobs._stage_artifacts(transport, ["@history/model"], directory, remote)
            destination = directory / "inputs" / source.relative_to(root)
            self.assertEqual(destination.read_bytes(), source.read_bytes())
            self.assertIn(call(destination, remote / "inputs" / source.relative_to(root)),
                          transport.copy.call_args_list)

    def test_stages_prediction_directory_and_keeps_manifest_verifiable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "predictions"
            (source / "nested").mkdir(parents=True)
            (source / "nested/0001.llr.npz").write_bytes(b"predictions")
            manifest = source / "manifest.json"
            manifest.write_text("{}\n")
            registry = root / "configs/artifacts/history.toml"
            registry.parent.mkdir(parents=True)
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            registry.write_text(f'[prediction]\npath = "predictions"\nsha256 = "{digest}"\n')
            local = root / "run/jobs/compare"
            remote = Path("/remote/run/jobs/compare")
            transport = Mock(worker=Worker("remote", "/remote", host="example.invalid"))
            with patch.object(jobs, "ROOT", root):
                jobs._stage_artifacts(transport, ["@history/prediction"], local, remote)
            path, actual = resolve_artifact("@history/prediction", local / "inputs", predictions=True)
            self.assertEqual((path, actual), (local / "inputs/predictions", digest))
            self.assertEqual((path / "nested/0001.llr.npz").read_bytes(), b"predictions")
            self.assertIn(call(str(path) + "/", str(remote / "inputs/predictions") + "/", delete=True),
                          transport.copy.call_args_list)
            (path / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Artifact SHA256 mismatch"):
                resolve_artifact("@history/prediction", local / "inputs", predictions=True)

    def test_start_rejects_external_run_before_connecting_remote_workers(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            run = directory / "outside"
            remote = Worker("remote", "/remote", host="example.invalid")
            with patch("fm_receiver.paths.DATA_ROOT", directory), patch.object(jobs, "ROOT", directory / "checkout"), \
                 patch.object(jobs, "prepare_cache"), patch.object(jobs, "workers_from_file", return_value=[remote]), \
                 patch.object(jobs, "_connect") as connect, redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit):
                    jobs.main(["start", "--pipeline", str(ROUND1), "--run", str(run)])
            self.assertIn("inside the checkout", stderr.getvalue())
            connect.assert_not_called()
            self.assertFalse(run.exists())

    def test_remote_completion_pulls_results_before_unblocking_dependents(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, remote = root / "run", Path("/remote")
            output = output_path(run, "trainer")
            output.mkdir(parents=True)
            (output / "obsolete.pt").touch()
            transport = Mock(worker=Worker("remote", str(remote), host="example.invalid"))
            transport.command.return_value.stdout = '{"dispatch":"current","status":"completed","exit_code":0}'
            entry = {"status": "running", "attempt": 0, "dispatch": "current",
                     "started_epoch": time.time() - 90}

            def transfer(source, destination, *, pull, excludes):
                self.assertTrue(pull)
                self.assertEqual(source, str(output_path(remote / "run", "trainer").parent) + "/")
                staged = Path(destination) / "output"
                staged.mkdir()
                (staged / "best.pt").touch()

            with patch.object(jobs, "ROOT", root):
                transport.copy.side_effect = OSError("transfer failed")
                jobs._poll_job(transport, run, "trainer", entry)
                self.assertEqual(entry["status"], "unknown")
                self.assertTrue((output / "obsolete.pt").exists())
                transport.copy.side_effect = transfer
                jobs._poll_job(transport, run, "trainer", entry)
            self.assertEqual(entry["status"], "completed")
            self.assertEqual({path.name for path in output.iterdir()}, {"best.pt"})

    def test_nrx_training_without_resume_pointer_restarts_cleanly(self):
        # Native training writes manifest.json before its first checkpoint; only resume.json can resume.
        graph = load_pipeline(NRX)
        for name in ("overfit_42", "train_42"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                destination = output_path(run, name)
                destination.mkdir(parents=True)
                (destination / "manifest.json").touch()
                transport = Mock(worker=Worker("local", str(ROOT)))
                entry = {"status": "pending", "attempt": 1}
                jobs.start_job(transport, run, graph, name, "GPU-test", dispatch_state(graph, name, entry), Mock())
                spec = read_json(jobs._spec_path(run, name, entry["dispatch"]))
                self.assertNotIn("--resume", spec["argv"])
                self.assertTrue(spec["archive_output"])

    def test_resume_only_appends_args_for_existing_marker_on_retry(self):
        for config, name, marker in ((ROUND1, "train_outer_42", "last.pt"), (NRX, "train_42", "resume.json")):
            graph = load_pipeline(config)
            for retry, checkpoint in ((False, True), (True, False), (True, True)):
                with self.subTest(name=name, retry=retry, checkpoint=checkpoint), tempfile.TemporaryDirectory() as tmp:
                    run = Path(tmp)
                    destination = output_path(run, name)
                    destination.mkdir(parents=True)
                    if checkpoint:
                        (destination / marker).touch()
                    transport = Mock(worker=Worker("local", str(ROOT)))
                    entry = {"status": "pending", "attempt": 1 if retry else 0}
                    jobs.start_job(transport, run, graph, name, "GPU-test",
                                   dispatch_state(graph, name, entry), Mock())
                    spec = read_json(jobs._spec_path(run, name, entry["dispatch"]))
                    self.assertEqual("--resume" in spec["argv"], retry and checkpoint)
                    self.assertEqual(spec["archive_output"], not (retry and checkpoint))

    def test_failure_blocks_downstream_and_smoke_uses_diagnostic_status(self):
        graph = load_pipeline(ROUND1)
        entries = {name: {"status": "completed", "attempt": 0} for name in graph.jobs}
        state = {"jobs": entries, "preflight": {}, "deadline_epoch": time.time() + 10, "smoke": True}
        with patch.object(jobs, "_check_source"), patch.object(jobs, "start_job") as launch:
            self.assertEqual(jobs._schedule(Path("/run"), graph, state, {}, Mock()), "diagnostic_completed")
            entries["overfit_outer_42"]["status"] = "overfit_failed"
            for name in ("train_outer_42", "joint_42", "compare_42", "report"):
                entries[name]["status"] = "pending"
            self.assertEqual(jobs._schedule(Path("/run"), graph, state, {}, Mock()), "failed")
            self.assertEqual({name for name, entry in entries.items() if entry["status"] == "blocked_dependency"},
                             {"train_outer_42", "joint_42", "compare_42", "report"})
            launch.assert_not_called()

    def test_expired_run_stops_workers_before_any_dispatch(self):
        graph = load_pipeline(ROUND1)
        worker = Worker("local", str(ROOT))
        transport = Mock(worker=worker)
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary, redirect_stdout(io.StringIO()):
            run = Path(temporary)
            entries = {name: {"status": "pending", "attempt": 0} for name in graph.jobs}
            entries["tdl"].update(status="running", dispatch="current", worker=worker.name,
                                  started_epoch=time.time(), gpu_uuid="GPU-test")
            state = {"jobs": entries, "status": "starting", "launch_id": "launch", "deadline_epoch": time.time() - 1,
                     "smoke": False, "workers": [asdict(worker)], "source_hashes": {},
                     "pipeline": {"sha256": graph.sha256}}
            atomic_json(run / "state.json", state)
            transport.command.return_value = Mock(stdout=json.dumps(
                {"status": "running", "dispatch": "current", "heartbeat_epoch": time.time()}))
            with patch.object(jobs, "_check_source"), patch.object(jobs, "_preflight_workers", return_value={}), \
                 patch.object(jobs, "Transport", return_value=transport), patch.object(jobs, "start_job") as launch:
                self.assertEqual(jobs.controller(run, graph, "launch"), 2)
                launch.assert_not_called()
            result = read_json(run / "state.json")
            self.assertEqual(result["status"], "budget_exhausted")
            self.assertEqual(result["jobs"]["tdl"]["cancel_requested"], "budget_exhausted")
            self.assertIn("budget_exhausted", transport.command.call_args.args[0])

    def test_worker_budget_and_source_change_block_child_launch(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            directory = Path(temporary)
            spec_path = directory / "spec.json"
            spec = {"name": "test", "root": str(ROOT), "output": str(directory / "job"),
                    "max_hours": .01, "source_hashes": implementation_hashes(ROOT),
                    "argv": [sys.executable, "-I", "-c", "print('unexpected')"]}
            for reason in ("budget_exhausted", "source_changed"):
                with self.subTest(reason=reason):
                    if reason == "budget_exhausted":
                        spec_path.with_suffix(".cancel").write_text(reason)
                    else:
                        spec_path.with_suffix(".cancel").unlink()
                        spec["source_hashes"] = {}
                    atomic_json(spec_path, spec)
                    with patch("fm_receiver.jobs.worker.subprocess.Popen") as launch:
                        self.assertEqual(run_job(spec_path), 2)
                    launch.assert_not_called()
                    self.assertEqual(read_json(directory / "job/job_status.json")["status"], reason)
