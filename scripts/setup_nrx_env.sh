#!/usr/bin/env bash
# Separate TensorFlow environment; never install the main PyTorch package here.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_prefix="$task_root/.conda/nrx-reference"
task_bootstrap=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) task_prefix="$(realpath -m "$2")"; shift 2 ;;
        --bootstrap) task_bootstrap=true; shift ;;
        *) printf 'Usage: bash scripts/setup_nrx_env.sh [--prefix PATH] [--bootstrap]\n' >&2; exit 2 ;;
    esac
done
[[ "$task_prefix" == "$task_root/.conda/"* ]] || {
    printf 'NRX prefixes must be under the project .conda directory.\n' >&2; exit 2;
}
[[ "$(uname -s)/$(uname -m)" == Linux/x86_64 ]] || exit 2
task_def="$task_root/environments/nrx"
mkdir -p "$task_root/.cache"/{tmp,pip,xdg,conda/pkgs} "$task_root/.conda"
export TMPDIR="$task_root/.cache/tmp" PIP_CACHE_DIR="$task_root/.cache/pip"
export XDG_CACHE_HOME="$task_root/.cache/xdg" CONDA_PKGS_DIRS="$task_root/.cache/conda/pkgs"
export CONDA_ENVS_PATH="$task_root/.conda" CONDA_REGISTER_ENVS=false CONDA_REPORT_ERRORS=false
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
task_conda="$(command -v conda || true)"
if [[ -z "$task_conda" ]]; then
    for task_candidate in "$task_root/../anaconda3/bin/conda" "$task_root/../miniconda3/bin/conda"; do
        if [[ -x "$task_candidate" ]]; then task_conda="$task_candidate"; break; fi
    done
fi
[[ -x "$task_conda" ]] || { printf 'Conda manager is required.\n' >&2; exit 2; }
if ! $task_bootstrap; then
    [[ -s "$task_def/conda-linux-64.lock" && -s "$task_def/requirements.lock.txt" ]] || {
        printf 'Missing resolved NRX locks; maintainer must bootstrap and validate them first.\n' >&2; exit 2;
    }
fi
if [[ -e "$task_prefix" ]]; then
    [[ -f "$task_prefix/.nrx-reference-environment" && -f "$task_prefix/conda-meta/history" ]] || {
        printf 'Refusing unmanaged environment: %s\n' "$task_prefix" >&2; exit 2;
    }
    if ! $task_bootstrap && [[ -f "$task_prefix/.nrx-reference-locks" ]]; then
        task_digest="$(cat "$task_def/conda-linux-64.lock" "$task_def/requirements.lock.txt" | sha256sum)"
        [[ "$task_digest" == "$(cat "$task_prefix/.nrx-reference-locks")" ]] || {
            printf 'Environment locks changed; use a fresh --prefix or explicitly bootstrap.\n' >&2; exit 2;
        }
    fi
else
    if $task_bootstrap; then
        "$task_conda" create -p "$task_prefix" --copy --no-default-packages -y \
            --override-channels -c "${NRX_CONDA_CHANNEL:-https://repo.anaconda.com/pkgs/main}" python=3.10 pip
    else
        "$task_conda" create -p "$task_prefix" --copy --no-default-packages -y \
            --file "$task_def/conda-linux-64.lock"
    fi
    printf 'managed\n' > "$task_prefix/.nrx-reference-environment"
fi
task_python="$task_prefix/bin/python"
if $task_bootstrap; then task_requirements="$task_def/requirements.in"; else task_requirements="$task_def/requirements.lock.txt"; fi
task_pip_flags=()
if [[ -n "${NRX_WHEELHOUSE:-}" ]]; then task_pip_flags+=(--find-links "$NRX_WHEELHOUSE"); fi
if [[ "${NRX_PIP_OFFLINE:-false}" == true ]]; then task_pip_flags+=(--no-index); fi
"$task_python" -I -m pip install --disable-pip-version-check --retries 3 --timeout 30 \
    --index-url "${NRX_PIP_INDEX:-https://pypi.org/simple}" "${task_pip_flags[@]}" -r "$task_requirements"
"$task_python" -I -m pip check
"$task_python" -I - "$task_prefix" <<'PY'
import importlib.metadata as m
from pathlib import Path
import sys
p = Path(sys.argv[1]).resolve()
assert Path(sys.prefix).resolve() == Path(sys.base_prefix).resolve() == p
assert sys.version_info[:2] == (3, 10)
for name, version in [('tensorflow', '2.15.1'), ('sionna', '0.18.0'), ('numpy', '1.26.4')]:
    assert m.version(name) == version, (name, m.version(name))
assert not list(m.distributions(name='torch'))
print('Independent NRX environment:', p)
PY
if $task_bootstrap; then
    "$task_conda" list -p "$task_prefix" --explicit --sha256 > "$task_def/conda-linux-64.lock"
    "$task_python" -I -m pip freeze > "$task_def/requirements.lock.txt"
fi
cat "$task_def/conda-linux-64.lock" "$task_def/requirements.lock.txt" | sha256sum > "$task_prefix/.nrx-reference-locks"
"$task_python" -I "$task_root/src/fm_receiver/nrx/environment.py" "$task_root"
