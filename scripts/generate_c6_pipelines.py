#!/usr/bin/env python3
"""Generate the C6 main pipeline and its gate-only failure fallback."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c6_common as c6  # noqa: E402
from scripts.generate_c4_pipelines import PIPELINES, job, job_ref, ref, render, training_jobs  # noqa: E402


def reporting_jobs(main_run, *, deps, fallback=False, study=c6):
    label = study.MAIN_PIPELINE.split("_", 1)[0]
    qualification = (["--qualification", f"{job_ref(study.QUALIFICATION_JOB)}/manifest.json"] if fallback else [])
    yield job(study.ANALYSIS_JOB, [f"scripts/analyze_{label}.py", "--main-run", main_run, "--output", "{output}",
                               *qualification], deps=deps, gpu=False, smoke=[] if fallback else ["--smoke"])
    yield job(study.REPORT_JOB, [f"scripts/report_{label}.py", "--main-run", main_run, "--output", "{output}",
                               "--analysis", job_ref(study.ANALYSIS_JOB), *qualification],
              deps=[study.ANALYSIS_JOB, *deps] if fallback else [study.ANALYSIS_JOB], gpu=False)


def main_graph(*, study=c6, arms=("g2", "g0", "g1"), local_arms=("g2",)):
    label = study.MAIN_PIPELINE.split("_", 1)[0]
    for entry in training_jobs(arms=arms, experiment_path=study.experiment_path):
        local = entry["name"].startswith(tuple(f"{arm}_" for arm in local_arms))
        yield entry | {"local_only": local, "prefer": "local" if local else "remote"}
    bindings = [study.binding_name(seed) for seed in study.SEEDS]
    for seed, name in zip(study.SEEDS, bindings, strict=True):
        yield job(name, [f"scripts/verify_{label}_inputs.py", "--seed", str(seed), "--output", "{output}"], gpu=False)
    features = [f"scripts/{study.FEATURE_JOB}.py", "--output", "{output}"]
    for name in bindings:
        features.extend(("--binding", job_ref(name)))
    yield job(study.FEATURE_JOB, features, deps=bindings, gpu=False)
    evaluations = []
    for arm, seed in study.TRAININGS:
        training, binding = study.training_name(arm, seed), study.binding_name(seed)
        for role, dataset in study.datasets().items():
            name = study.evaluation_name(arm, seed, role)
            evaluations.append(name)
            points = ",".join(f"{channel}:{snr:g}" for channel, snr in study.SMOKE_POINTS[role])
            yield job(name, [f"scripts/evaluate_{label}.py", "--arm", arm, "--seed", str(seed), "--role", role,
                             "--dataset", ref(dataset), "--binding", job_ref(binding), "--feature-check",
                             job_ref(study.FEATURE_JOB), "--training", job_ref(training), "--device", "cuda:0",
                             "--stop", "fixed", "--per-frame", "--output", "{output}"],
                      deps=[training, binding, study.FEATURE_JOB], resume="manifest.json",
                      smoke=["--smoke", "--frames-per-point", str(study.SMOKE_FRAMES), "--points", points])
    checks = [study.training_name(arm, seed) for arm, seed in study.TRAININGS]
    yield from reporting_jobs("{run}", deps=[*bindings, study.FEATURE_JOB, *checks, *evaluations], study=study)


def fallback_graph(*, study=c6):
    main_run = ref(ROOT / study.MAIN_RUN)
    yield job(study.QUALIFICATION_JOB, [f"scripts/{study.QUALIFICATION_JOB}.py", "--main-run", main_run,
                                        "--output", "{output}"], gpu=False)
    yield from reporting_jobs(main_run, deps=[study.QUALIFICATION_JOB], fallback=True, study=study)


def generate(study, build_main, build_fallback, *, generator, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--check", action="store_true", help="Compare the TOMLs with the generator")
    args = parser.parse_args()
    for name, jobs in ((study.MAIN_PIPELINE, build_main()), (study.FALLBACK_PIPELINE, build_fallback())):
        path = PIPELINES / f"{name}.toml"
        rendered = render(name, jobs, generator=generator, nrx=False)
        if args.check:
            if not path.is_file() or path.read_bytes() != rendered.encode("utf-8"):
                parser.error(f"Out-of-date generated pipeline {path}")
        else:
            path.write_bytes(rendered.encode("utf-8"))


def main():
    generate(c6, main_graph, fallback_graph, generator="scripts/generate_c6_pipelines.py", description=__doc__)


if __name__ == "__main__":
    main()
