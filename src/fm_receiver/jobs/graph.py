"""Load a TOML job graph and render commands for their execution nodes."""

from dataclasses import dataclass
from itertools import product
import hashlib
import math
from os.path import abspath
from pathlib import Path
import re
import tomllib

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MATRIX_FIELD = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_TEMPLATE_FIELD = re.compile(r"\{([^{}]+)\}")
_BUILTINS = {"root", "run", "output", "job_hours"}
ROOT = Path(__file__).resolve().parents[3]


def positive_hours(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _table(value, allowed, label):
    if not isinstance(value, dict) or value.keys() - allowed:
        raise ValueError(f"Invalid {label} fields")
    return value


def _strings(values, label):
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError(f"{label} must be an array of strings")
    return tuple(values)


def _name(value, label):
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def _expand_matrix(value, variables):
    return _MATRIX_FIELD.sub(lambda match: str(variables.get(match[1], match[0])), value)


def _render(value, matrix, values, dependencies, references):
    def replace(match):
        field = match[1]
        if field.startswith("job:"):
            name = field[4:]
            if name not in dependencies:
                raise ValueError(f"{{job:{name}}} must reference a dependency")
            references.add(name)
            return str(output_path(values["run"], name))
        if field not in values:
            raise ValueError(f"Unknown template variable {{{field}}}")
        return str(values[field])

    rendered = _TEMPLATE_FIELD.sub(replace, _expand_matrix(value, matrix))
    if "{" in rendered or "}" in rendered:
        raise ValueError(f"Invalid template: {value!r}")
    return rendered


def output_path(run, name):
    return Path(run) / "jobs" / name / "output"


@dataclass(frozen=True)
class Environment:
    python: str
    path_prepend: tuple[str, ...]
    variables: dict[str, str]

    def executable(self, root):
        return Path(root) / _render(self.python, {}, {"root": root}, (), set())


@dataclass(frozen=True)
class Job:
    name: str
    deps: tuple[str, ...]
    environment: str
    requires: tuple[str, ...]
    gpu: bool
    prefer: str
    local_only: bool
    command: tuple[str, ...]
    matrix: dict
    resume_when: str | None
    resume_args: tuple[str, ...]
    smoke_args: tuple[str, ...]
    smoke_omit: tuple[str, ...]
    artifacts: tuple[str, ...]


@dataclass(frozen=True)
class Pipeline:
    name: str
    max_hours: float
    job_max_hours: float
    environments: dict[str, Environment]
    jobs: dict[str, Job]
    dependencies: dict[str, frozenset[str]]
    references: dict[str, frozenset[str]]
    path: Path
    sha256: str

    def render(self, name, root, run, *, resume=False, smoke=False, job_max_hours=None):
        job = self.jobs[name]
        argv, variables, prepend, _ = self._render(job, Path(root), Path(run),
                                                     resume=resume, smoke=smoke, job_max_hours=job_max_hours)
        return argv, variables, prepend

    def _render(self, job, root, run, *, resume, smoke, validate=False, job_max_hours=None):
        limit = self.job_max_hours if job_max_hours is None else job_max_hours
        values = {"root": root, "run": run, "output": output_path(run, job.name),
                  "job_hours": float(limit)}
        references = set()

        def render(value):
            return _render(value, job.matrix, values, self.dependencies[job.name], references)

        environment = self.environments[job.environment]
        argv = [render(arg) for arg in job.command if validate or not smoke or arg not in job.smoke_omit]
        if not argv[0]:
            raise ValueError("The rendered command is empty")
        entry = Path(argv[0])
        if not entry.is_absolute() and entry.suffix == ".py":
            argv = [str(environment.executable(root)), "-I", str(root / entry), *argv[1:]]
        if smoke or validate:
            argv.extend(render(arg) for arg in job.smoke_args)
        if resume or validate:
            argv.extend(render(arg) for arg in job.resume_args)
        variables = {key: render(value) for key, value in environment.variables.items()}
        prepend = [str(root / render(value)) for value in environment.path_prepend]
        return argv, variables, prepend, references


def _environments(raw):
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Define at least one environment")
    environments = {}
    for name, entry in raw.items():
        _name(name, "environment name")
        _table(entry, {"python", "path_prepend", "variables"}, f"environment {name}")
        python = entry.get("python")
        variables = entry.get("variables", {})
        if not isinstance(python, str) or not python or not isinstance(variables, dict) or any(
                not _FIELD.fullmatch(key) or not isinstance(value, str) for key, value in variables.items()):
            raise ValueError(f"Invalid environment {name}")
        environment = Environment(python, _strings(entry.get("path_prepend", []), "path_prepend"), variables)
        environment.executable(Path("/project"))
        environments[name] = environment
    return environments


def _jobs(raw, matrix, environments):
    if not isinstance(raw, list) or not raw:
        raise ValueError("Define at least one job")
    jobs = {}
    allowed = {"name", "deps", "environment", "requires", "gpu", "prefer", "local_only", "command",
               "resume_when", "resume_args", "smoke_args", "smoke_omit", "artifacts"}
    for entry in raw:
        _table(entry, allowed, "job")
        template = entry.get("name")
        if not isinstance(template, str):
            raise ValueError("Each job needs a name")
        fields = list(dict.fromkeys(_MATRIX_FIELD.findall(template)))
        if set(fields) - matrix.keys():
            raise ValueError(f"Unknown matrix variable in {template!r}")
        environment = _name(entry.get("environment", "main"), "environment")
        requires = _strings(entry.get("requires", []), "requires")
        if {environment, *requires} - environments.keys():
            raise ValueError(f"Undefined environment for {template!r}")
        gpu, prefer = entry.get("gpu", True), entry.get("prefer", "local")
        local_only = entry.get("local_only", False)
        command = _strings(entry.get("command"), "command")
        if (type(gpu) is not bool or type(local_only) is not bool or prefer not in ("local", "remote")
                or (local_only and prefer == "remote") or not command or not command[0]):
            raise ValueError(f"Invalid command or scheduling options for {template!r}")
        resume_args = _strings(entry.get("resume_args", []), "resume_args")
        smoke_args = _strings(entry.get("smoke_args", []), "smoke_args")
        smoke_omit = _strings(entry.get("smoke_omit", []), "smoke_omit")
        if entry.get("resume_when") is None and resume_args:
            raise ValueError(f"resume_args needs resume_when for {template!r}")
        if any(arg not in command[1:] or arg == command[0] for arg in smoke_omit):
            raise ValueError(f"smoke_omit must name arguments in the command for {template!r}")

        for row in product(*(matrix[field] for field in fields)):
            bindings = dict(zip(fields, row))
            name = _name(_expand_matrix(template, bindings), "job name")
            if name in jobs:
                raise ValueError(f"Duplicate job name: {name}")
            deps = tuple(_name(_expand_matrix(dep, bindings), "dependency") for dep in
                         _strings(entry.get("deps", []), "deps"))
            if len(set(deps)) != len(deps):
                raise ValueError(f"Duplicate dependency for {name}")
            marker = entry.get("resume_when")
            if marker is not None:
                if not isinstance(marker, str):
                    raise ValueError(f"Invalid resume_when for {name}")
                marker = _render(marker, bindings, {}, (), set())
                path = Path(marker)
                if path.is_absolute() or ".." in path.parts or not path.parts:
                    raise ValueError(f"resume_when must be a file relative to the job output for {name}")
            artifacts = tuple(_expand_matrix(arg, bindings) for arg in
                              _strings(entry.get("artifacts", []), "artifacts"))
            if any(not re.fullmatch(r"@[\w-]+/[\w.-]+", arg) for arg in artifacts):
                raise ValueError(f"Artifacts must use @registry/name for {name}")
            jobs[name] = Job(name, deps, environment, requires, gpu, prefer, local_only, command, bindings,
                             marker, resume_args, smoke_args, smoke_omit, artifacts)
    return jobs


def _dependencies(jobs):
    dependencies, visiting = {}, set()

    def visit(name):
        if name in visiting:
            raise ValueError(f"Dependency cycle at {name}")
        if name in dependencies:
            return dependencies[name]
        visiting.add(name)
        inputs = set()
        for dep in jobs[name].deps:
            if dep not in jobs:
                raise ValueError(f"Unknown dependency {dep!r} for {name}")
            inputs.add(dep)
            inputs.update(visit(dep))
        visiting.remove(name)
        dependencies[name] = frozenset(inputs)
        return dependencies[name]

    for name in jobs:
        visit(name)
    return dependencies


def _validate_config_args(argv, root):
    configs = root / "configs"
    for argument in argv:
        value = argument.partition("=")[2] if argument.startswith("-") and "=" in argument else argument
        path = root / value
        if path.suffix == ".toml" and (not Path(abspath(path)).is_relative_to(configs)
                                       or not path.resolve().is_relative_to(configs)):
            raise ValueError(f"TOML command arguments must be under {{root}}/configs/: {value}")


def load_pipeline(path, *, root=ROOT):
    path = Path(path).resolve()
    content = path.read_bytes()
    raw = _table(tomllib.loads(content.decode()), {"name", "max_hours", "job_max_hours", "matrix",
                                                   "environments", "jobs"}, "pipeline")
    matrix = raw.get("matrix", {})
    if not isinstance(matrix, dict) or any(
            not _FIELD.fullmatch(key) or key in _BUILTINS or not isinstance(values, list) or not values
            or any(type(value) not in (int, float, str, bool) or "{" in str(value) or "}" in str(value)
                   or (type(value) is float and not math.isfinite(value)) for value in values)
            or len({str(value) for value in values}) != len(values) for key, values in matrix.items()):
        raise ValueError("Invalid matrix variables or values")
    environments = _environments(raw.get("environments"))
    jobs = _jobs(raw.get("jobs"), matrix, environments)
    dependencies = _dependencies(jobs)
    pipeline = Pipeline(_name(raw.get("name"), "pipeline name"),
                        positive_hours(raw.get("max_hours", 24), "max_hours"),
                        positive_hours(raw.get("job_max_hours", 8), "job_max_hours"),
                        environments, jobs, dependencies, {}, path, hashlib.sha256(content).hexdigest())
    root = Path(root).resolve()
    run = root / "run"
    for job in jobs.values():
        try:
            argv, _, _, references = pipeline._render(job, root, run, resume=True, smoke=True, validate=True)
            _validate_config_args(argv, root)
            pipeline.references[job.name] = frozenset(references)
        except ValueError as exc:
            raise ValueError(f"{job.name}: {exc}") from exc
    used = {job.environment for job in jobs.values()}
    for name in environments.keys() - used:
        environment = environments[name]
        values = {"root": root, "run": run, "output": run / "output", "job_hours": pipeline.job_max_hours}
        for value in (*environment.path_prepend, *environment.variables.values()):
            _render(value, {}, values, (), set())
    return pipeline
