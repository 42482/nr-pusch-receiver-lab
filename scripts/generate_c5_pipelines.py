#!/usr/bin/env python3
"""Generate the C5 main graph and the CPU gate-failure fallback."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c5_common as c5  # noqa: E402
from scripts.generate_c4_pipelines import PIPELINES, job, job_ref, ref, render, training_jobs  # noqa: E402


def reporting_jobs(main_run, *, deps, fallback=False):
    qualification = (["--qualification", f"{job_ref(c5.QUALIFICATION_JOB)}/manifest.json"] if fallback else [])
    yield job(c5.ANALYSIS_JOB, ["scripts/analyze_c5.py", "--main-run", main_run, "--output", "{output}",
                               *qualification], deps=deps, gpu=False, smoke=[] if fallback else ["--smoke"])
    report_deps = [c5.ANALYSIS_JOB, *deps] if fallback else [c5.ANALYSIS_JOB]
    yield job(c5.REPORT_JOB, ["scripts/report_c5.py", "--main-run", main_run, "--output", "{output}",
                            "--analysis", job_ref(c5.ANALYSIS_JOB), *qualification], deps=report_deps, gpu=False)


def main_graph():
    bindings = [c5.binding_name(seed) for seed in c5.SEEDS]
    for seed, name in zip(c5.SEEDS, bindings, strict=True):
        yield job(name, ["scripts/verify_c5_inputs.py", "--seed", str(seed), "--output", "{output}"], gpu=False)
    features = ["scripts/check_c5_features.py", "--output", "{output}"]
    for name in bindings:
        features.extend(("--binding", job_ref(name)))
    yield job(c5.FEATURE_JOB, features, deps=bindings, gpu=False)
    yield from training_jobs(arms=c5.ARMS, experiment_path=c5.experiment_path)
    eval_names = []
    for arm, seed in c5.TRAININGS:
        training, binding = c5.training_name(arm, seed), c5.binding_name(seed)
        for slot, dataset in c5.datasets().items():
            name = c5.evaluation_name(arm, seed, slot)
            eval_names.append(name)
            points = ",".join(f"{channel}:{snr:g}" for channel, snr in c5.SMOKE_POINTS[slot])
            yield job(name, ["scripts/evaluate_c5.py", "--arm", arm, "--seed", str(seed), "--slot", str(slot),
                             "--dataset", ref(dataset), "--binding", job_ref(binding), "--feature-check",
                             job_ref(c5.FEATURE_JOB), "--training", job_ref(training), "--device", "cuda:0",
                             "--stop", "fixed", "--per-frame", "--output", "{output}"],
                      deps=[training, binding, c5.FEATURE_JOB], resume="manifest.json",
                      smoke=["--smoke", "--frames-per-point", str(c5.SMOKE_FRAMES), "--points", points])
    checks = [c5.training_name(arm, seed) for arm, seed in c5.TRAININGS]
    yield from reporting_jobs("{run}", deps=[*bindings, c5.FEATURE_JOB, *checks, *eval_names])


def fallback_graph():
    main_run = ref(ROOT / c5.MAIN_RUN)
    yield job(c5.QUALIFICATION_JOB, ["scripts/check_c5_gate_failure.py", "--main-run", main_run,
                                     "--output", "{output}"], gpu=False)
    yield from reporting_jobs(main_run, deps=[c5.QUALIFICATION_JOB], fallback=True)


def configurations():
    yield c5.MAIN_PIPELINE, main_graph()
    yield c5.FALLBACK_PIPELINE, fallback_graph()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the checked-in TOMLs with the generator")
    args = parser.parse_args()
    for name, jobs in configurations():
        path = PIPELINES / f"{name}.toml"
        rendered = render(name, jobs, generator="scripts/generate_c5_pipelines.py", nrx=False)
        if args.check:
            if not path.is_file() or path.read_bytes() != rendered.encode("utf-8"):
                parser.error(f"Out-of-date generated pipeline {path}")
        else:
            path.write_text(rendered)


if __name__ == "__main__":
    main()
