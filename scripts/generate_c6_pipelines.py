#!/usr/bin/env python3
"""Generate the C6 main pipeline and its gate-only failure fallback."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c6_common as c6  # noqa: E402
from scripts.generate_c4_pipelines import PIPELINES, job, job_ref, ref, render, training_jobs  # noqa: E402


def reporting_jobs(main_run, *, deps, fallback=False):
    qualification = (["--qualification", f"{job_ref(c6.QUALIFICATION_JOB)}/manifest.json"] if fallback else [])
    yield job(c6.ANALYSIS_JOB, ["scripts/analyze_c6.py", "--main-run", main_run, "--output", "{output}",
                               *qualification], deps=deps, gpu=False, smoke=[] if fallback else ["--smoke"])
    yield job(c6.REPORT_JOB, ["scripts/report_c6.py", "--main-run", main_run, "--output", "{output}",
                            "--analysis", job_ref(c6.ANALYSIS_JOB), *qualification],
              deps=[c6.ANALYSIS_JOB, *deps] if fallback else [c6.ANALYSIS_JOB], gpu=False)


def main_graph():
    for entry in training_jobs(arms=("g2", "g0", "g1"), experiment_path=c6.experiment_path):
        local = entry["name"].startswith("g2_")
        yield entry | {"local_only": local, "prefer": "local" if local else "remote"}
    bindings = [c6.binding_name(seed) for seed in c6.SEEDS]
    for seed, name in zip(c6.SEEDS, bindings, strict=True):
        yield job(name, ["scripts/verify_c6_inputs.py", "--seed", str(seed), "--output", "{output}"], gpu=False)
    features = ["scripts/check_c6_features.py", "--output", "{output}"]
    for name in bindings:
        features.extend(("--binding", job_ref(name)))
    yield job(c6.FEATURE_JOB, features, deps=bindings, gpu=False)
    evaluations = []
    for arm, seed in c6.TRAININGS:
        training, binding = c6.training_name(arm, seed), c6.binding_name(seed)
        for role, dataset in c6.datasets().items():
            name = c6.evaluation_name(arm, seed, role)
            evaluations.append(name)
            points = ",".join(f"{channel}:{snr:g}" for channel, snr in c6.SMOKE_POINTS[role])
            yield job(name, ["scripts/evaluate_c6.py", "--arm", arm, "--seed", str(seed), "--role", role,
                             "--dataset", ref(dataset), "--binding", job_ref(binding), "--feature-check",
                             job_ref(c6.FEATURE_JOB), "--training", job_ref(training), "--device", "cuda:0",
                             "--stop", "fixed", "--per-frame", "--output", "{output}"],
                      deps=[training, binding, c6.FEATURE_JOB], resume="manifest.json",
                      smoke=["--smoke", "--frames-per-point", str(c6.SMOKE_FRAMES), "--points", points])
    checks = [c6.training_name(arm, seed) for arm, seed in c6.TRAININGS]
    yield from reporting_jobs("{run}", deps=[*bindings, c6.FEATURE_JOB, *checks, *evaluations])


def fallback_graph():
    main_run = ref(ROOT / c6.MAIN_RUN)
    yield job(c6.QUALIFICATION_JOB, ["scripts/check_c6_gate_failure.py", "--main-run", main_run,
                                     "--output", "{output}"], gpu=False)
    yield from reporting_jobs(main_run, deps=[c6.QUALIFICATION_JOB], fallback=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the TOMLs with the generator")
    args = parser.parse_args()
    for name, jobs in ((c6.MAIN_PIPELINE, main_graph()), (c6.FALLBACK_PIPELINE, fallback_graph())):
        path = PIPELINES / f"{name}.toml"
        rendered = render(name, jobs, generator="scripts/generate_c6_pipelines.py", nrx=False)
        if args.check:
            if not path.is_file() or path.read_text() != rendered:
                parser.error(f"Out-of-date generated pipeline {path}")
        else:
            path.write_text(rendered)


if __name__ == "__main__":
    main()
