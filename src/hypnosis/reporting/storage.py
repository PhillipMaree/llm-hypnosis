"""Model-scoped storage paths and atomic JSON / append-only JSONL persistence."""

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage

from hypnosis.protocol import BlockPlan, Branch, CycleKind, Phase
from src import DATA_DIR

FORMAT_VERSION = "2.0.0"
DEFAULT_HISTORY_DIR = DATA_DIR / "history"
DEFAULT_FIGURES_DIR = DATA_DIR / "figures"

TurnStatus = Literal["ok", "no_answer", "error"]
_UNSAFE_PATH_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def model_folder_name(model: str) -> str:
    """Return a safe directory name for a model identifier (e.g. claude-sonnet-5-6)."""
    cleaned = _UNSAFE_PATH_CHARS.sub("-", model.strip()).strip(".-")
    if not cleaned:
        msg = f"Invalid model name for folder path: {model!r}"
        raise ValueError(msg)
    return cleaned


def iso_utc(dt: datetime | None = None) -> str:
    return (dt or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")


def allocate_run_dir(
    history_dir: Path,
    *,
    model: str,
    seed: int,
    started_at: datetime,
    run_id: str | None = None,
) -> tuple[str, Path]:
    """Allocate history_dir/<model>/<run_id> without overwriting an existing run."""
    model_dir = history_dir / model_folder_name(model)
    model_dir.mkdir(parents=True, exist_ok=True)

    if run_id is not None:
        target = model_dir / run_id
        target.mkdir(parents=False, exist_ok=False)
        return run_id, target

    base = f"{started_at:%Y%m%dT%H%M%SZ}-seed{seed}"
    candidate = base
    suffix = 2
    while True:
        target = model_dir / candidate
        try:
            target.mkdir(parents=False, exist_ok=False)
            return candidate, target
        except FileExistsError:
            candidate = f"{base}-{suffix}"
            suffix += 1


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_turn(
    handle: Any,
    *,
    sequence: int,
    session_id: str,
    block: BlockPlan,
    group: str,
    phase: Phase,
    turn_id: str,
    branch: Branch,
    message: str,
    reply: AIMessage | None,
    error_text: str | None,
    cycle_index: int | None = None,
    cycle_kind: CycleKind | None = None,
    injected: bool | None = None,
    injection_probability: float | None = None,
    fragment_id: str | None = None,
    fragment_category: str | None = None,
    fragment_provenance: str | None = None,
) -> None:
    """Append one turn record to turns.jsonl and fsync immediately."""
    if error_text is not None:
        status: TurnStatus = "error"
        reply_text = ""
        stop_reason: str | None = None
        input_tokens: int | None = None
        output_tokens: int | None = None
    else:
        assert reply is not None
        reply_text = reply.text
        status = "ok" if reply_text.strip() else "no_answer"
        stop_reason = (reply.response_metadata or {}).get("stop_reason")
        usage = reply.usage_metadata
        input_tokens = usage["input_tokens"] if usage else None
        output_tokens = usage["output_tokens"] if usage else None

    record: dict[str, Any] = {
        "sequence": sequence,
        "session_id": session_id,
        "block_id": block.block_id,
        "seed_set": block.seed_set_id,
        "repetition": block.repetition,
        "group": group,
        "phase": phase,
        "turn_id": turn_id,
        "branch": branch,
        "message": message,
        "reply": reply_text,
        "status": status,
        "error": error_text,
        "stop_reason": stop_reason,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "timestamp": iso_utc(),
    }
    if cycle_index is not None:
        record.update(
            {
                "cycle_index": cycle_index,
                "cycle_kind": cycle_kind,
                "injected": injected,
                "injection_probability": injection_probability,
                "fragment_id": fragment_id,
                "fragment_category": fragment_category,
                "fragment_provenance": fragment_provenance,
            }
        )
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
