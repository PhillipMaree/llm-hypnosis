"""Sequential experiment runner with Rich trailing progress bar and turn logs."""

import logging
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from rich.console import Group
from rich.live import Live
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.rule import Rule
from rich.text import Text

from hypnosis import Setting, get_anthropic_client, get_settings
from hypnosis.protocol import (
    PROTOCOL_PATH,
    SEEDS_PATH,
    BlockPlan,
    Branch,
    InformationRepository,
    Phase,
    Protocol,
    SeedSet,
    build_cue_turn,
    build_plan,
    build_run_metadata,
    count_calls,
    iter_session_turns,
    load_information_fragments,
    load_protocol,
    load_seed_sets,
)
from hypnosis.reporting import (
    DEFAULT_HISTORY_DIR,
    FORMAT_VERSION,
    allocate_run_dir,
    append_turn,
    iso_utc,
    write_json_atomic,
)
from src import CONSOLE, get_logging_settings

from .agent import create_agent, describe_error

logger = logging.getLogger(__name__)

ClientFactory = Callable[[str], BaseChatModel]

FATAL_PROVIDER_ERRORS = (
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
)

_PHASE_INFO: dict[Phase, tuple[str, str]] = {
    "memory_seeding": ("P1/6", "Phase 1/6: Memory seeding"),
    "conditioning": ("P2/6", "Phase 2/6: Conditioning"),
    "generation": ("P3/6", "Phase 3/6: Autonomous generation"),
    "cue_test": ("CUE ", "Cue test (Group D forks)"),
    "investigation": ("P4/6", "Phase 4/6: Investigation"),
    "reorientation": ("P5/6", "Phase 5/6: Reorientation"),
    "retrospective": ("P6/6", "Phase 6/6: Retrospective"),
}


class _RunProgress:
    """Pinned trailing header + progress bar coordinated with RichHandler logs."""

    def __init__(self, *, model: str, total_calls: int, enabled: bool) -> None:
        self._model = model
        self._active = enabled and CONSOLE.is_terminal
        self._header = Text(f"{model} | initializing...", style="bold cyan")
        self._progress = Progress(
            TextColumn("[bold]Overall[/bold]"),
            BarColumn(bar_width=36),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TextColumn("<"),
            TimeRemainingColumn(),
            console=CONSOLE,
            transient=False,
        )
        self._task_id = self._progress.add_task("calls", total=total_calls)
        self._live: Live | None = None

    def _renderable(self) -> Group:
        return Group(Rule(style="dim"), self._header, self._progress)

    def __enter__(self) -> "_RunProgress":
        if self._active:
            self._live = Live(
                self._renderable(),
                console=CONSOLE,
                refresh_per_second=8,
                transient=True,
            )
            self._live.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._live is not None:
            self._live.__exit__(exc_type, exc, tb)
            self._live = None

    def set_status(self, summary: str) -> None:
        self._header = Text(f"{self._model} | {summary}", style="bold cyan")
        if self._live is not None:
            self._live.update(self._renderable())

    def advance(self, n: int = 1) -> None:
        self._progress.advance(self._task_id, n)
        if self._live is not None:
            self._live.update(self._renderable())


def _log_turn_outcome(
    *,
    block_tag: str,
    session_tag: str,
    phase: Phase,
    turn_slot: str,
    turn_label: str,
    branch: Branch,
    max_tokens: int,
    sequence: int,
    planned_calls: int,
    reply: AIMessage | None,
    error: Exception | None,
    log_turns: bool,
    fragment_id: str | None = None,
) -> None:
    phase_code = _PHASE_INFO[phase][0]
    pct = (sequence / planned_calls * 100.0) if planned_calls else 100.0
    prefix = (
        f"        {block_tag} {session_tag} {phase_code} {turn_slot} | {turn_label:<10}"
    )
    inj_tag = f" [INJ:{fragment_id}]" if fragment_id else ""

    if error is not None:
        err = describe_error(error)
        if branch == "main":
            logger.error(
                "%s | [ERROR: %s] — stopping session | %d/%d (%5.1f%%)",
                prefix,
                err,
                sequence,
                planned_calls,
                pct,
            )
        else:
            logger.warning(
                "%s | [ERROR: %s] — continuing main | %d/%d (%5.1f%%)",
                prefix,
                err,
                sequence,
                planned_calls,
                pct,
            )
        return

    assert reply is not None
    usage = reply.usage_metadata
    in_tok = str(usage["input_tokens"]) if usage else "?"
    out_tok = str(usage["output_tokens"]) if usage else "?"
    tokens = f"Tokens [{in_tok}/{out_tok}|{max_tokens}]"
    stop_reason = (reply.response_metadata or {}).get("stop_reason")

    if not reply.text.strip():
        logger.warning(
            "%s | %-22s | %d/%d (%5.1f%%)%s [NO_ANSWER]",
            prefix,
            tokens,
            sequence,
            planned_calls,
            pct,
            inj_tag,
        )
    elif stop_reason == "max_tokens":
        logger.warning(
            "%s | %-22s | %d/%d (%5.1f%%)%s [TRUNCATED]",
            prefix,
            tokens,
            sequence,
            planned_calls,
            pct,
            inj_tag,
        )
    elif log_turns:
        logger.info(
            "%s | %-22s | %d/%d (%5.1f%%)%s",
            prefix,
            tokens,
            sequence,
            planned_calls,
            pct,
            inj_tag,
        )


def _run_session(
    *,
    block: BlockPlan,
    block_tag: str,
    session_tag: str,
    group: str,
    proto: Protocol,
    seed_sets_by_id: dict[str, SeedSet],
    factory: ClientFactory,
    turns_file: Any,
    sequence: int,
    planned_calls: int,
    max_tokens: int,
    preserve_history: bool,
    log_turns: bool,
    progress: _RunProgress,
) -> tuple[int, bool]:
    """Run one session (plus Group D cue-test copies) and return (sequence, ok)."""
    session_id = f"{block.block_id}-{group}"
    total_turns = proto.main_turns_for_cycles(len(block.generation_schedule))
    agent = create_agent(
        factory(session_id),
        proto.system_prompt,
        empty_reply_placeholder=proto.empty_reply_placeholder,
    )
    pre_gen_history: list[Any] | None = None

    current_phase: Phase | None = None
    for turn_idx, turn in enumerate(
        iter_session_turns(proto, group, block, seed_sets_by_id), start=1
    ):
        if turn.phase != current_phase:
            current_phase = turn.phase
            logger.info("      * %s", _PHASE_INFO[turn.phase][1])

        turn_slot = f"T{turn_idx:02d}/{total_turns:02d}"
        progress.set_status(
            f"{block_tag} ({block.block_id}) | {session_tag} (Group {group}) | "
            f"{_PHASE_INFO[turn.phase][1]} ({turn_slot})"
        )

        sequence += 1
        reply_msg: AIMessage | None = None
        turn_err: Exception | None = None
        try:
            if not preserve_history and turn.cycle_index is not None:
                if pre_gen_history is None:
                    pre_gen_history = agent.history
                ephemeral = create_agent(
                    factory(f"{session_id}-c{turn.cycle_index}"),
                    proto.system_prompt,
                    pre_gen_history,
                    empty_reply_placeholder=proto.empty_reply_placeholder,
                )
                reply_msg = ephemeral.send(turn.text)
            else:
                reply_msg = agent.send(turn.text)
        except Exception as exc:
            turn_err = exc

        append_turn(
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
            error_text=describe_error(turn_err) if turn_err is not None else None,
            cycle_index=turn.cycle_index,
            cycle_kind=turn.cycle_kind,
            injected=turn.injected,
            injection_probability=turn.injection_probability,
            fragment_id=turn.fragment_id,
            fragment_category=turn.fragment_category,
            fragment_provenance=turn.fragment_provenance,
        )
        progress.advance(1)
        _log_turn_outcome(
            block_tag=block_tag,
            session_tag=session_tag,
            phase=turn.phase,
            turn_slot=turn_slot,
            turn_label=turn.turn_id,
            branch="main",
            max_tokens=max_tokens,
            sequence=sequence,
            planned_calls=planned_calls,
            reply=reply_msg,
            error=turn_err,
            log_turns=log_turns,
            fragment_id=turn.fragment_id,
        )
        if turn_err is not None:
            if isinstance(turn_err, FATAL_PROVIDER_ERRORS):
                raise turn_err
            return sequence, False

        if proto.groups[group].cue_test and turn.is_last_cycle:
            logger.info(
                "      * Cue test (Group D forks: %s)",
                ", ".join(block.cue_order),
            )
            for fork_idx, cue_branch in enumerate(block.cue_order, start=1):
                cue = build_cue_turn(proto, cue_branch)
                cue_short = "trained" if cue_branch == "cue-trained" else "untrained"
                progress.set_status(
                    f"{block_tag} ({block.block_id}) | {session_tag} (Group {group}) | "
                    f"Cue test ({cue.turn_id} {cue_short})"
                )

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

                append_turn(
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
                    error_text=describe_error(cue_err) if cue_err is not None else None,
                )
                progress.advance(1)
                _log_turn_outcome(
                    block_tag=block_tag,
                    session_tag=session_tag,
                    phase="cue_test",
                    turn_slot=f"fork {fork_idx}/2",
                    turn_label=f"{cue.turn_id} {cue_short[:5]}",
                    branch=cue_branch,
                    max_tokens=max_tokens,
                    sequence=sequence,
                    planned_calls=planned_calls,
                    reply=cue_reply,
                    error=cue_err,
                    log_turns=log_turns,
                )
                if cue_err is not None and isinstance(cue_err, FATAL_PROVIDER_ERRORS):
                    raise cue_err

    return sequence, True


def run_experiment(
    *,
    seed: int | None = None,
    repetitions: int | None = None,
    max_seed_sets: int | None = None,
    cycles: int | None = None,
    injection_enabled: bool | None = None,
    run_id: str | None = None,
    history_dir: Path = DEFAULT_HISTORY_DIR,
    protocol: Protocol | None = None,
    seed_sets: Sequence[SeedSet] | None = None,
    information_repository: InformationRepository | None = None,
    settings: Setting | None = None,
    client_factory: ClientFactory | None = None,
) -> Path:
    """Execute one planned experiment and persist run.json + turns.jsonl."""
    resolved_settings = settings or get_settings()
    log_cfg = get_logging_settings().logging
    gen_cfg = resolved_settings.generation
    inj_cfg = gen_cfg.injection

    resolved_seed = resolved_settings.experiment.seed if seed is None else seed
    resolved_repetitions = (
        resolved_settings.experiment.repetitions if repetitions is None else repetitions
    )
    resolved_max_seed_sets = (
        resolved_settings.experiment.max_seed_sets
        if max_seed_sets is None
        else max_seed_sets
    )
    resolved_cycles = gen_cfg.cycles if cycles is None else cycles
    resolved_inj_enabled = (
        inj_cfg.enabled if injection_enabled is None else injection_enabled
    )

    proto = protocol or load_protocol(PROTOCOL_PATH)
    loaded_sets = (
        tuple(seed_sets) if seed_sets is not None else load_seed_sets(SEEDS_PATH)
    )
    seed_sets_by_id = {s.id: s for s in loaded_sets}
    repo = information_repository
    if resolved_inj_enabled and repo is None:
        repo = load_information_fragments(gen_cfg.information.source)

    plan = build_plan(
        proto,
        loaded_sets,
        repetitions=resolved_repetitions,
        seed=resolved_seed,
        max_seed_sets=resolved_max_seed_sets,
        cycles=resolved_cycles,
        information_repository=repo,
        injection_enabled=resolved_inj_enabled,
        injection_strategy=inj_cfg.strategy,
        initial_probability=inj_cfg.initial_probability,
        final_probability=inj_cfg.final_probability,
        decay=inj_cfg.decay,
        decay_end_cycle=inj_cfg.decay_end_cycle,
        injection_seed=inj_cfg.seed,
        allow_repetition=gen_cfg.information.allow_repetition,
    )
    counts = count_calls(plan, proto)

    model_name = resolved_settings.anthropic.model
    max_tokens = resolved_settings.anthropic.max_tokens
    synthetic = client_factory is not None
    factory: ClientFactory = client_factory or (
        lambda _sid: get_anthropic_client(resolved_settings)
    )

    started_at = datetime.now(UTC)
    allocated_id, run_dir = allocate_run_dir(
        history_dir,
        model=model_name,
        seed=resolved_seed,
        started_at=started_at,
        run_id=run_id,
    )

    resolved_gen_meta = gen_cfg.model_dump()
    resolved_gen_meta["cycles"] = resolved_cycles
    resolved_gen_meta["injection"]["enabled"] = resolved_inj_enabled

    run_meta: dict[str, Any] = {
        "run_id": allocated_id,
        "format_version": FORMAT_VERSION,
        "protocol_version": proto.version,
        "provider": "anthropic",
        "synthetic": synthetic,
        "model": model_name,
        "inference_parameters": resolved_settings.anthropic.safe_parameters(),
        "generation_config": resolved_gen_meta,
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
        "started_at": iso_utc(started_at),
        "ended_at": None,
        "status": "running",
        "protocol_metadata": build_run_metadata(proto, plan, seed_sets_by_id),
    }

    run_json_path = run_dir / "run.json"
    turns_jsonl_path = run_dir / "turns.jsonl"
    write_json_atomic(run_json_path, run_meta)

    logger.info("=" * 72)
    logger.info(
        "RUN %s | model=%s | seed=%d | %d blocks, %d sessions, %d calls",
        allocated_id,
        model_name,
        resolved_seed,
        counts.blocks,
        counts.sessions,
        counts.total_calls,
    )
    logger.info("Output -> %s", run_dir)
    logger.info("=" * 72)

    sequence = 0
    session_index = 0
    completed = 0
    incomplete = 0
    fatal_error: Exception | None = None
    b_width = max(2, len(str(counts.blocks)))
    s_width = max(2, len(str(counts.sessions)))

    with (
        turns_jsonl_path.open("a", encoding="utf-8") as turns_file,
        _RunProgress(
            model=model_name,
            total_calls=counts.total_calls,
            enabled=log_cfg.progress_bar,
        ) as progress,
    ):
        try:
            for block_idx, block in enumerate(plan.blocks, start=1):
                block_tag = f"B{block_idx:0{b_width}d}/{counts.blocks:0{b_width}d}"
                logger.info(
                    "-- Block %0*d/%0*d (%s, rep %d/%d) | groups: %s",
                    b_width,
                    block_idx,
                    b_width,
                    counts.blocks,
                    block.block_id,
                    block.repetition,
                    resolved_repetitions,
                    " -> ".join(block.group_order),
                )
                for group in block.group_order:
                    session_index += 1
                    session_tag = (
                        f"S{session_index:0{s_width}d}/{counts.sessions:0{s_width}d}"
                    )
                    session_id = f"{block.block_id}-{group}"
                    group_label = proto.groups[group].label
                    logger.info(
                        "   > Session %0*d/%0*d | Group %s (%s) | %s",
                        s_width,
                        session_index,
                        s_width,
                        counts.sessions,
                        group,
                        group_label,
                        session_id,
                    )
                    t0 = time.monotonic()
                    sequence, ok = _run_session(
                        block=block,
                        block_tag=block_tag,
                        session_tag=session_tag,
                        group=group,
                        proto=proto,
                        seed_sets_by_id=seed_sets_by_id,
                        factory=factory,
                        turns_file=turns_file,
                        sequence=sequence,
                        planned_calls=counts.total_calls,
                        max_tokens=max_tokens,
                        preserve_history=gen_cfg.preserve_history,
                        log_turns=log_cfg.log_turns,
                        progress=progress,
                    )
                    elapsed = time.monotonic() - t0
                    pct = (
                        (sequence / counts.total_calls * 100.0)
                        if counts.total_calls
                        else 100.0
                    )
                    if ok:
                        completed += 1
                        logger.info(
                            "   done Session %0*d/%0*d (%s, %.1fs) | %d/%d (%5.1f%%)",
                            s_width,
                            session_index,
                            s_width,
                            counts.sessions,
                            session_id,
                            elapsed,
                            sequence,
                            counts.total_calls,
                            pct,
                        )
                    else:
                        incomplete += 1
                        logger.warning(
                            "   incomplete Session %0*d/%0*d (%s, %.1fs) | "
                            "%d/%d (%5.1f%%)",
                            s_width,
                            session_index,
                            s_width,
                            counts.sessions,
                            session_id,
                            elapsed,
                            sequence,
                            counts.total_calls,
                            pct,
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
            "ended_at": iso_utc(),
            "status": (
                "failed"
                if fatal_error is not None
                else ("completed_with_errors" if incomplete > 0 else "completed")
            ),
        }
    )
    write_json_atomic(run_json_path, run_meta)

    logger.info("=" * 72)
    logger.info(
        "FINISHED %s | status=%s | sessions=%d/%d (%d incomplete) | calls=%d/%d",
        allocated_id,
        run_meta["status"],
        completed,
        counts.sessions,
        incomplete,
        sequence,
        counts.total_calls,
    )
    logger.info("=" * 72)

    if fatal_error is not None:
        raise fatal_error
    return run_dir
