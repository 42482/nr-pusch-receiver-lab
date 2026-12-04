"""Task graph validation and mocked detached scheduling regressions."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import fcntl
import hashlib
import io
import json
from pathlib import Path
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
from fm_receiver.jobs.transport import Transport, Worker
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
