"""Initialize project-local caches before importing PHY-dependent test modules."""
from pathlib import Path
import sys
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
prepare_cache(ROOT)


def isolated_script_command(script, *args):
    """Bind isolated Python to this checkout even when the environment is editable elsewhere."""
    launch = ("import runpy, sys; sys.path.insert(0, sys.argv[1]); sys.argv = sys.argv[2:]; "
              "runpy.run_path(sys.argv[0], run_name='__main__')")
    return [sys.executable, "-I", "-B", "-c", launch, str(ROOT / "src"), str(script), *map(str, args)]
