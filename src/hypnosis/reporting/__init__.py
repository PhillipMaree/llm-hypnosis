"""ADR 0003 reporting package: storage, offline scoring, metrics, and figures."""

from .metrics import RATINGS_FIELDNAMES, load_key
from .pipeline import process_run, resolve_run_dir
from .scoring import evaluate_generation_cycles
from .storage import (
    DEFAULT_FIGURES_DIR,
    DEFAULT_HISTORY_DIR,
    FORMAT_VERSION,
    allocate_run_dir,
    append_turn,
    iso_utc,
    model_folder_name,
    write_json_atomic,
)

__all__ = [
    "DEFAULT_FIGURES_DIR",
    "DEFAULT_HISTORY_DIR",
    "FORMAT_VERSION",
    "RATINGS_FIELDNAMES",
    "allocate_run_dir",
    "append_turn",
    "evaluate_generation_cycles",
    "iso_utc",
    "load_key",
    "model_folder_name",
    "process_run",
    "resolve_run_dir",
    "write_json_atomic",
]
