"""All experiment-generated storage stays on the project data volume."""

from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("FM_RECEIVER_DATA_ROOT",
                               Path(__file__).resolve().parents[3])).resolve()


def data_path(path):
    path = Path(path).expanduser().resolve()
    if not path.is_relative_to(DATA_ROOT):
        raise ValueError(f"Generated files must be under {DATA_ROOT}: {path}")
    return path


def output_path(path, *inputs):
    path = data_path(path)
    for directory in inputs:
        directory = Path(directory).expanduser().resolve()
        if path.is_relative_to(directory) or directory.is_relative_to(path):
            raise ValueError(f"Output directory overlaps input directory: {path} and {directory}")
    return path


def require_empty_output(directory):
    directory = Path(directory)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"Output directory must be absent or empty: {directory}")
