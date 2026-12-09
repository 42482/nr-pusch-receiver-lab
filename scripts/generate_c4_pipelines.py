#!/usr/bin/env python3
"""Generate the C4 main graph and its three independently authorized fallback graphs."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c4_common as c4  # noqa: E402

MAIN_RUN = "{root}/results/runs/c4_formal"
PIPELINES = ROOT / "configs/pipelines"


def ref(path):
    return "{root}/" + str(path.relative_to(ROOT))


def job_ref(name):
    return "{job:" + name + "}"


def main_ref(name):
    return f"{MAIN_RUN}/jobs/{name}/output"


def prefix(group, slot):
    points = ",".join(f"{channel}:{snr:g}" for channel, snr in c4.smoke_points(group, slot))
    return ["--frames-per-point", str(c4.SMOKE_FRAMES), "--points", points]


def job(name, command, *, deps=(), gpu=True, local_only=True, environment=None, smoke=(), resume=None):
    result = {"name": name, "gpu": gpu, "local_only": local_only, "deps": list(deps), "command": list(command),
              "smoke_args": list(smoke)}
    if environment:
        result["environment"] = environment
    if resume:
        result.update(resume_when=resume, resume_args=["--resume"])
    return result


def training_jobs(*, arms=c4.NEW_ARMS, experiment_path=c4.experiment_path):
    for arm in arms:
        label = ref(experiment_path(arm))
        for seed in c4.SEEDS:
            gate, train, check = (f"{arm}_{stage}_{seed}" for stage in ("gate", "train", "check"))
            command = ["scripts/train.py", "--experiment", label, "--stage", "outer", "--seed", str(seed),
                       "--device", "cuda:0", "--output", "{output}"]
            yield job(gate, command + ["--overfit"], local_only=False, resume="last.pt",
                      smoke=["--gate-smoke", "--steps", "2", "--eval-interval", "1", "--batch-size", "4",
                             "--microbatch", "4"])
            yield job(train, command + ["--record-instability"], deps=[gate], local_only=False, resume="last.pt",
                      smoke=["--steps", "1", "--validation-frames", "4"])
            yield job(check, ["scripts/check_training.py", "--experiment", label, "--b1", job_ref(train),
                              "--steps", "40000", "--seed", str(seed), "--output", "{output}",
                              "--stage-artifacts", "--allow-instability"], deps=[train], gpu=False,
                      local_only=False, smoke=["--smoke", "--steps", "1"])


def dataset_job(group, *, independent=False):
    name = c4.TARGET_CONFIG[group]
    if independent:
        name = name.removesuffix("_test") + "_indep_test"
    entry = job(f"testset_slot7_{group}", ["scripts/make_dataset.py", "--testset",
               f"{{root}}/configs/testsets/{name}.toml", "--device", "cuda:0", "--output", "{output}"],
               deps=["check_fallback"] if independent else [], local_only=independent,
               smoke=[] if independent else ["--preserve-point-coordinates", *prefix(group, 7)])
    return entry | {"resume_when": "manifest.json"}


def predictions(group, seed, *, independent=False):
    dataset = (ref(c4.archive("c3_formal", "testset_pilot")) if group == "u2r4"
               else job_ref(f"testset_slot7_{group}"))
    deps = [f"check_independence_{group}"] if independent else [f"import_frozen_{group}_{seed}"]
    if group != "u2r4":
        deps.append(f"testset_slot7_{group}")
    for arm in c4.NRX_ARMS[group]:
        paths = c4.nrx_paths(group, seed, arm)
        selection = arm.removeprefix("nrx-")
        yield job(f"predict_slot7_{group}_{selection}_{seed}", [
            "scripts/nrx_worker.py", "predict", "--device", "cuda", "--dataset", dataset,
            "--experiment", ref(paths["descriptor"]), "--checkpoint-dir", ref(paths["checkpoint"]),
            "--checkpoint", selection, "--seed", str(seed), "--output", "{output}",
            "--pilot-override-source", ref(c4.source_dataset(group)),
        ], deps=deps, environment="nrx", smoke=[] if independent else ["--diagnostic-prefix", *prefix(group, 7)])


def evaluation(group, slot, seed, *, independent=False):
    binding = f"import_frozen_{group}_{seed}"
    dataset = (ref(c4.source_dataset(group)) if slot == 0 else
               ref(c4.archive("c3_formal", "testset_pilot")) if group == "u2r4" else job_ref(f"testset_slot7_{group}"))
    deps = [] if independent else [binding]
    reuse = main_ref if independent else job_ref
    command = ["scripts/evaluate_c4.py", "--group", group, "--slot", str(slot), "--seed", str(seed),
               "--dataset", dataset, "--binding", reuse(binding), "--device", "cuda:0",
               "--stop", "fixed", "--per-frame", "--output", "{output}"]
    if group == "mcs22":
        for arm in c4.NEW_ARMS:
            check = f"{arm}_check_{seed}"
            command.extend(("--training", f"{arm}={reuse(check)}"))
            if not independent:
                deps.append(check)
    if slot == 7:
        if group != "u2r4":
            deps.append(f"{'check_independence' if independent else 'check_pairing'}_{group}")
        for arm in c4.NRX_ARMS[group]:
            prediction = f"predict_slot7_{group}_{arm.removeprefix('nrx-')}_{seed}"
            deps.append(prediction)
            command.extend(("--predictions", f"{arm}={job_ref(prediction)}"))
    return job(f"eval_slot{slot}_{group}_{seed}", command, deps=deps, resume="manifest.json",
               smoke=[] if independent else ["--smoke", *prefix(group, slot)])


def analysis_and_report(selected):
    independent = bool(selected)
    command = ["scripts/analyze_c4.py", "--output", "{output}"]
    deps, report_inputs = [], []
    if independent:
        deps.append("check_fallback")
        command += ["--main-run", MAIN_RUN, "--qualification", job_ref("check_fallback") + "/manifest.json"]
    for group in c4.GROUPS:
        if group in selected:
            command += ["--independent", group]
        if group != "u2r4":
            testset = f"testset_slot7_{group}"
            record = f"{'check_independence' if group in selected else 'check_pairing'}_{group}"
            lookup = job_ref if not independent or group in selected else main_ref
            for name in (testset, record):
                command += ["--artifact", f"{name}={lookup(name)}"]
                if lookup is job_ref:
                    deps.append(name)
        for seed in c4.SEEDS:
            for name in [f"import_frozen_{group}_{seed}", *(
                    f"{arm}_check_{seed}" for arm in c4.NEW_ARMS if group == "mcs22")]:
                command += ["--artifact", f"{name}={(main_ref if independent else job_ref)(name)}"]
                if not independent:
                    deps.append(name)
            for slot in (0, 7) if group != "u1r4" else (7,):
                name = f"eval_slot{slot}_{group}_{seed}"
                lookup = job_ref if not independent or (slot == 7 and group in selected) else main_ref
                path = lookup(name)
                command += ["--artifact", f"{name}={path}"]
                report_inputs.append(path)
                if lookup is job_ref:
                    deps.append(name)
    yield job("analyze_c4", command, deps=deps, gpu=False, smoke=[] if independent else ["--smoke"])
    yield job("report", ["scripts/report.py", "--wide", "--output", "{output}",
                         "--analysis", job_ref("analyze_c4"), *report_inputs], deps=["analyze_c4"], gpu=False)


def main_graph():
    for group in c4.GROUPS:
        for seed in c4.SEEDS:
            yield job(f"import_frozen_{group}_{seed}", ["scripts/verify_c4_inputs.py", "--group", group, "--seed",
                                                       str(seed), "--output", "{output}"], gpu=False)
    yield from training_jobs()
    for group in c4.NEW_GROUPS:
        yield dataset_job(group)
        testset = f"testset_slot7_{group}"
        yield job(f"check_pairing_{group}", ["scripts/check_c3_pairing.py", "--c4", "--source",
                  ref(c4.source_dataset(group)), "--target", job_ref(testset), "--output", "{output}"],
                  deps=[testset], gpu=False, smoke=["--smoke"])
    for group in c4.GROUPS:
        for seed in c4.SEEDS:
            yield from predictions(group, seed)
            if group != "u1r4":
                yield evaluation(group, 0, seed)
            yield evaluation(group, 7, seed)
    yield from analysis_and_report(())


def fallback_graph(selected):
    check = ["scripts/check_c4_fallback.py", "--main-run", MAIN_RUN, "--output", "{output}"]
    for group in c4.NEW_GROUPS:
        check += ["--pair", group, f"check_pairing_{group}", ref(c4.source_dataset(group)),
                  main_ref(f"testset_slot7_{group}")]
    for group in selected:
        check += ["--select", group]
    yield job("check_fallback", check, gpu=False)
    for group in selected:
        yield dataset_job(group, independent=True)
        dataset = f"testset_slot7_{group}"
        yield job(f"check_independence_{group}", ["scripts/check_c4_independence.py", "--group", group,
                  "--qualification", job_ref("check_fallback") + "/manifest.json", "--source",
                  ref(c4.source_dataset(group)), "--target", job_ref(dataset), "--output", "{output}"],
                  deps=[dataset], gpu=False)
        for seed in c4.SEEDS:
            yield from predictions(group, seed, independent=True)
            yield evaluation(group, 7, seed, independent=True)
    yield from analysis_and_report(selected)


def render(name, jobs, *, generator="scripts/generate_c4_pipelines.py", nrx=True):
    lines = [
        f"# Generated by {generator}.",
        f'name = "{name}"', "max_hours = 96.0", "job_max_hours = 12.0", "",
        "[environments.main]", 'python = ".conda/fm-receiver/bin/python"', "",
    ]
    if nrx:
        lines.extend([
            "[environments.nrx]", 'python = ".conda/nrx-reference/bin/python"',
            'path_prepend = [".conda/nrx-reference/lib/python3.10/site-packages/nvidia/cuda_nvcc/bin"]',
            'variables = { XLA_FLAGS = "--xla_gpu_cuda_data_dir={root}/.conda/nrx-reference/lib/python3.10/site-packages/nvidia/cuda_nvcc" }',
        ])
    for entry in jobs:
        lines.extend(("", "[[jobs]]"))
        for key, value in entry.items():
            if key == "command":
                lines.append("command = [")
                lines.extend(f"    {json.dumps(arg)}," for arg in value)
                lines.append("]")
            else:
                lines.append(f"{key} = {json.dumps(value)}")
    return "\n".join(lines) + "\n"


def configurations():
    yield "c4_pilot", main_graph()
    for label, selection in (("u1r4", ("u1r4",)), ("mcs22", ("mcs22",)), ("both", c4.NEW_GROUPS)):
        yield f"c4_pilot_indep_{label}", fallback_graph(selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check that the checked-in TOMLs match the generator")
    args = parser.parse_args()
    for name, jobs in configurations():
        path = PIPELINES / f"{name}.toml"
        rendered = render(name, jobs)
        if args.check:
            if path.read_bytes() != rendered.encode("utf-8"):
                parser.error(f"Out-of-date generated pipeline {path}")
        else:
            path.write_text(rendered)


if __name__ == "__main__":
    main()
