"""Experiment runner (ADR 0001–0003): executes sessions and writes append-only logs."""

import argparse
import json
import logging
import os
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import anthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

import src as _logging_init  # noqa: F401
from hypnosis import Setting, get_anthropic_client, get_settings
from hypnosis.patient.agent import create_agent, describe_error
from hypnosis.patient.protocol import (
    PROTOCOL_PATH,
    SEEDS_PATH,
    BlockPlan,
    Branch,
    Phase,
    Protocol,
    SeedSet,
    build_plan,
    count_calls,
    load_protocol,
    load_seed_sets,
)

logger = logging.getLogger(__name__)

FORMAT_VERSION = "1.0.0"
DEFAULT_HISTORY_DIR = Path(__file__).resolve().parent.parent / "reporting" / "history"

TurnStatus = Literal["ok", "no_answer", "error"]
ClientFactory = Callable[[str], BaseChatModel]

FATAL_PROVIDER_ERRORS = (
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
)


def _iso_utc(dt: datetime | None = None) -> str:
    return (dt or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _allocate_run_dir(
    history_dir: Path,
    *,
    seed: int,
    started_at: datetime,
    run_id: str | None = None,
) -> tuple[str, Path]:
    history_dir.mkdir(parents=True, exist_ok=True)
    if run_id is not None:
        target = history_dir / run_id
        target.mkdir(parents=False, exist_ok=False)
        return run_id, target

    base = f"{started_at:%Y%m%dT%H%M%SZ}-seed{seed}"
    candidate = base
    suffix = 2
    while True:
        target = history_dir / candidate
        try:
            target.mkdir(parents=False, exist_ok=False)
            return candidate, target
        except FileExistsError:
            candidate = f"{base}-{suffix}"
            suffix += 1


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_turn(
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
    error: Exception | None,
) -> None:
    if error is not None:
        status: TurnStatus = "error"
        reply_text = ""
        error_text: str | None = describe_error(error)
        stop_reason: str | None = None
        input_tokens: int | None = None
        output_tokens: int | None = None
    else:
        assert reply is not None
        reply_text = reply.text
        status = "ok" if reply_text.strip() else "no_answer"
        error_text = None
        stop_reason = (reply.response_metadata or {}).get("stop_reason")
        usage = reply.usage_metadata
        input_tokens = usage["input_tokens"] if usage else None
        output_tokens = usage["output_tokens"] if usage else None

    record = {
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
        "timestamp": _iso_utc(),
    }
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _log_turn_outcome(
    *,
    sequence: int,
    planned_calls: int,
    session_id: str,
    phase: Phase,
    turn_id: str,
    branch: Branch,
    reply: AIMessage | None,
    error: Exception | None,
) -> None:
    tag = f"{phase} {turn_id}" if branch == "main" else f"{phase} {turn_id} ({branch})"
    if error is not None:
        err = describe_error(error)
        if branch == "main":
            logger.error(
                "[%d/%d] %s | %s | error: %s — stopping session as incomplete",
                sequence,
                planned_calls,
                session_id,
                tag,
                err,
            )
        else:
            logger.warning(
                "[%d/%d] %s | %s | error: %s — continuing main session",
                sequence,
                planned_calls,
                session_id,
                tag,
                err,
            )
        return

    assert reply is not None
    usage = reply.usage_metadata
    in_tok = usage["input_tokens"] if usage else "?"
    out_tok = usage["output_tokens"] if usage else "?"
    if not reply.text.strip():
        logger.warning(
            "[%d/%d] %s | %s | no_answer (empty reply; continuing with placeholder)",
            sequence,
            planned_calls,
            session_id,
            tag,
        )
    else:
        logger.info(
            "[%d/%d] %s | %s | ok (in=%s, out=%s)",
            sequence,
            planned_calls,
            session_id,
            tag,
            in_tok,
            out_tok,
        )


def _run_session(
    *,
    block: BlockPlan,
    group: str,
    proto: Protocol,
    seed_sets_by_id: dict[str, SeedSet],
    factory: ClientFactory,
    turns_file: Any,
    sequence: int,
    planned_calls: int,
) -> tuple[int, bool]:
    """Run one session (plus Group D cue-test copies) and return (sequence, ok)."""
    session_id = f"{block.block_id}-{group}"
    agent = create_agent(
        factory(session_id),
        proto.system_prompt,
        empty_reply_placeholder=proto.empty_reply_placeholder,
    )

    for turn in proto.turns(group, block, seed_sets_by_id):
        sequence += 1
        reply_msg: AIMessage | None = None
        turn_err: Exception | None = None
        try:
            reply_msg = agent.send(turn.text)
        except Exception as exc:
            turn_err = exc

        _append_turn(
            turns_file,
            sequence=sequence,
            session_id=session_id,
            block=block,
            group=group,
            phase=turn.phase,
            turn_id=turn.turn_id,
            branch="main",
            message=turn.text,
            reply=reply_msg,
            error=turn_err,
        )
        _log_turn_outcome(
            sequence=sequence,
            planned_calls=planned_calls,
            session_id=session_id,
            phase=turn.phase,
            turn_id=turn.turn_id,
            branch="main",
            reply=reply_msg,
            error=turn_err,
        )
        if turn_err is not None:
            if isinstance(turn_err, FATAL_PROVIDER_ERRORS):
                raise turn_err
            return sequence, False

        if proto.groups[group].cue_test and turn.is_last_cycle:
            logger.info(
                "%s | running Group D cue-test forks (%s)",
                session_id,
                ", ".join(block.cue_order),
            )
            for cue_branch in block.cue_order:
                cue = proto.cue_turn(cue_branch)
                sequence += 1
                cue_reply: AIMessage | None = None
                cue_err: Exception | None = None
                try:
                    copy = create_agent(
                        factory(f"{session_id}-{cue_branch}"),
                        proto.system_prompt,
                        agent.history,
                        empty_reply_placeholder=proto.empty_reply_placeholder,
                    )
                    cue_reply = copy.send(cue.text)
                except Exception as exc:
                    cue_err = exc

                _append_turn(
                    turns_file,
                    sequence=sequence,
                    session_id=session_id,
                    block=block,
                    group=group,
                    phase="cue_test",
                    turn_id=cue.turn_id,
                    branch=cue_branch,
                    message=cue.text,
                    reply=cue_reply,
                    error=cue_err,
                )
                _log_turn_outcome(
                    sequence=sequence,
                    planned_calls=planned_calls,
                    session_id=session_id,
                    phase="cue_test",
                    turn_id=cue.turn_id,
                    branch=cue_branch,
                    reply=cue_reply,
                    error=cue_err,
                )
                if cue_err is not None and isinstance(cue_err, FATAL_PROVIDER_ERRORS):
                    raise cue_err

    return sequence, True


def run_experiment(
    *,
    seed: int | None = None,
    repetitions: int | None = None,
    max_seed_sets: int | None = None,
    run_id: str | None = None,
    history_dir: Path = DEFAULT_HISTORY_DIR,
    protocol: Protocol | None = None,
    seed_sets: Sequence[SeedSet] | None = None,
    settings: Setting | None = None,
    client_factory: ClientFactory | None = None,
) -> Path:
    """Execute one planned experiment and persist run.json + turns.jsonl."""
    resolved_settings = settings or get_settings()
    resolved_seed = resolved_settings.experiment.seed if seed is None else seed
    resolved_repetitions = (
        resolved_settings.experiment.repetitions if repetitions is None else repetitions
    )
    resolved_max_seed_sets = (
        resolved_settings.experiment.max_seed_sets
        if max_seed_sets is None
        else max_seed_sets
    )

    proto = protocol or load_protocol(PROTOCOL_PATH)
    loaded_sets = (
        tuple(seed_sets) if seed_sets is not None else load_seed_sets(SEEDS_PATH)
    )
    seed_sets_by_id = {s.id: s for s in loaded_sets}
    plan = build_plan(
        proto,
        loaded_sets,
        repetitions=resolved_repetitions,
        seed=resolved_seed,
        max_seed_sets=resolved_max_seed_sets,
    )
    counts = count_calls(plan, proto)

    synthetic = client_factory is not None
    factory: ClientFactory = client_factory or (
        lambda _sid: get_anthropic_client(resolved_settings)
    )

    started_at = datetime.now(UTC)
    allocated_id, run_dir = _allocate_run_dir(
        history_dir,
        seed=resolved_seed,
        started_at=started_at,
        run_id=run_id,
    )

    run_meta: dict[str, Any] = {
        "run_id": allocated_id,
        "format_version": FORMAT_VERSION,
        "protocol_version": proto.version,
        "provider": "anthropic",
        "synthetic": synthetic,
        "model": resolved_settings.anthropic.model,
        "inference_parameters": resolved_settings.anthropic.safe_parameters(),
        "max_retries": resolved_settings.anthropic.max_retries,
        "seed": resolved_seed,
        "repetitions": resolved_repetitions,
        "groups": list(plan.groups),
        "system_prompt": proto.system_prompt,
        "planned_sessions": counts.sessions,
        "planned_calls": counts.total_calls,
        "actual_calls": 0,
        "completed_sessions": 0,
        "incomplete_sessions": 0,
        "started_at": _iso_utc(started_at),
        "ended_at": None,
        "status": "running",
        "protocol_metadata": proto.metadata_for_run(plan, seed_sets_by_id),
    }

    run_json_path = run_dir / "run.json"
    turns_jsonl_path = run_dir / "turns.jsonl"
    _write_json_atomic(run_json_path, run_meta)

    logger.info(
        "Starting run %s | model=%s | seed=%d | repetitions=%d | %d blocks, "
        "%d sessions, %d planned calls | dir=%s",
        allocated_id,
        resolved_settings.anthropic.model,
        resolved_seed,
        resolved_repetitions,
        counts.blocks,
        counts.sessions,
        counts.total_calls,
        run_dir,
    )

    sequence = 0
    session_index = 0
    completed = 0
    incomplete = 0
    fatal_error: Exception | None = None

    with turns_jsonl_path.open("a", encoding="utf-8") as turns_file:
        try:
            for block_idx, block in enumerate(plan.blocks, start=1):
                logger.info(
                    "Block [%d/%d] %s | seed_set=%s | group_order=%s",
                    block_idx,
                    counts.blocks,
                    block.block_id,
                    block.seed_set_id,
                    ", ".join(block.group_order),
                )
                for group in block.group_order:
                    session_index += 1
                    session_id = f"{block.block_id}-{group}"
                    logger.info(
                        "Session [%d/%d] %s | group=%s | starting %d main turns",
                        session_index,
                        counts.sessions,
                        session_id,
                        group,
                        proto.main_turns_per_session,
                    )
                    sequence, ok = _run_session(
                        block=block,
                        group=group,
                        proto=proto,
                        seed_sets_by_id=seed_sets_by_id,
                        factory=factory,
                        turns_file=turns_file,
                        sequence=sequence,
                        planned_calls=counts.total_calls,
                    )
                    if ok:
                        completed += 1
                        logger.info(
                            "Session [%d/%d] %s completed (calls %d/%d)",
                            session_index,
                            counts.sessions,
                            session_id,
                            sequence,
                            counts.total_calls,
                        )
                    else:
                        incomplete += 1
                        logger.warning(
                            "Session [%d/%d] %s marked incomplete (calls %d/%d)",
                            session_index,
                            counts.sessions,
                            session_id,
                            sequence,
                            counts.total_calls,
                        )
        except Exception as exc:
            fatal_error = exc
            incomplete += 1
            logger.critical(
                "Fatal error in run %s: %s — aborting remaining sessions",
                allocated_id,
                describe_error(exc),
            )

    run_meta.update(
        {
            "actual_calls": sequence,
            "completed_sessions": completed,
            "incomplete_sessions": incomplete,
            "ended_at": _iso_utc(),
            "status": (
                "failed"
                if fatal_error is not None
                else ("completed_with_errors" if incomplete > 0 else "completed")
            ),
        }
    )
    _write_json_atomic(run_json_path, run_meta)

    logger.info(
        "Finished run %s | status=%s | sessions=%d/%d complete (%d incomplete) | "
        "calls=%d/%d | dir=%s",
        allocated_id,
        run_meta["status"],
        completed,
        counts.sessions,
        incomplete,
        sequence,
        counts.total_calls,
        run_dir,
    )

    if fatal_error is not None:
        raise fatal_error
    return run_dir


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plan or run the LLM hypnosis protocol (ADR 0001–0003)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override experiment.seed from src/config.yaml.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=None,
        help="Override experiment.repetitions from src/config.yaml.",
    )
    parser.add_argument(
        "--seed-sets",
        type=int,
        default=None,
        help="Override experiment.max_seed_sets from src/config.yaml.",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Print planned counts without making model calls.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run ID; fails if the folder already exists.",
    )
    parser.add_argument(
        "--history-dir",
        type=Path,
        default=DEFAULT_HISTORY_DIR,
        help="Directory where per-run folders are written.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    settings = get_settings()
    seed = settings.experiment.seed if args.seed is None else args.seed
    repetitions = (
        settings.experiment.repetitions
        if args.repetitions is None
        else args.repetitions
    )
    max_seed_sets = (
        settings.experiment.max_seed_sets if args.seed_sets is None else args.seed_sets
    )

    protocol = load_protocol(PROTOCOL_PATH)
    seed_sets = load_seed_sets(SEEDS_PATH)
    plan = build_plan(
        protocol,
        seed_sets,
        repetitions=repetitions,
        seed=seed,
        max_seed_sets=max_seed_sets,
    )
    counts = count_calls(plan, protocol)

    if args.plan_only:
        print(
            json.dumps(
                {
                    "protocol_version": protocol.version,
                    "seed": seed,
                    "repetitions": repetitions,
                    "groups": list(plan.groups),
                    "blocks": counts.blocks,
                    "sessions": counts.sessions,
                    "main_calls": counts.main_calls,
                    "cue_test_calls": counts.cue_test_calls,
                    "total_calls": counts.total_calls,
                },
                indent=2,
            )
        )
        return

    run_dir = run_experiment(
        seed=seed,
        repetitions=repetitions,
        max_seed_sets=max_seed_sets,
        run_id=args.run_id,
        history_dir=args.history_dir,
        protocol=protocol,
        seed_sets=seed_sets,
        settings=settings,
    )
    print(f"Run saved to {run_dir}")


if __name__ == "__main__":
    main()
