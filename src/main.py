"""Single thin CLI entry point for planning, running, and reporting experiments."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import src as _bootstrap  # noqa: F401
from hypnosis import get_settings
from hypnosis.patient import run_experiment
from hypnosis.protocol import (
    PROTOCOL_PATH,
    SEEDS_PATH,
    build_plan,
    count_calls,
    load_information_fragments,
    load_protocol,
    load_seed_sets,
)
from hypnosis.reporting import DEFAULT_FIGURES_DIR, DEFAULT_HISTORY_DIR, process_run


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plan, run, and report the LLM hypnosis protocol (ADR 0001–0003)."
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Print planned session and call counts without making model calls.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Skip running the experiment and build/rebuild reports for a saved run.",
    )
    parser.add_argument(
        "--report",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override reporting.enabled from config/config.yaml (default: true).",
    )
    parser.add_argument(
        "--injection",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override generation.injection.enabled from config/config.yaml "
            "(use --no-injection for the matched TICK-TOCK baseline)."
        ),
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=None,
        help="Override generation.cycles from config/config.yaml.",
    )
    parser.add_argument(
        "--llm-judge",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override reporting.llm_judge from config/config.yaml (default: false).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help=(
            "Explicit run ID (for a new run, or to pick a saved run with "
            "--report-only)."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model subfolder name for --report-only (defaults to configured model).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override experiment.seed from config/config.yaml.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=None,
        help="Override experiment.repetitions from config/config.yaml.",
    )
    parser.add_argument(
        "--seed-sets",
        type=int,
        default=None,
        help="Override experiment.max_seed_sets from config/config.yaml.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=None,
        help="Override reporting.bootstrap_samples from config/config.yaml.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Override reporting.bootstrap_seed from config/config.yaml.",
    )
    parser.add_argument(
        "--history-dir",
        type=Path,
        default=DEFAULT_HISTORY_DIR,
        help="Root history directory (default: .data/history).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Root figures directory (default: .data/figures).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    settings = get_settings()

    if args.report_only:
        result = process_run(
            run_id=args.run_id,
            model=args.model,
            history_dir=args.history_dir,
            figures_dir=args.figures_dir,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
            llm_judge=args.llm_judge,
            settings=settings,
        )
        print(
            f"Run {result['run_id']} ({result['model']}): "
            f"report ({result['scoring_source']}) -> {result['report_path']}\n"
            f"Figures -> {result['figures_dir']}"
        )
        return

    seed = settings.experiment.seed if args.seed is None else args.seed
    repetitions = (
        settings.experiment.repetitions
        if args.repetitions is None
        else args.repetitions
    )
    max_seed_sets = (
        settings.experiment.max_seed_sets if args.seed_sets is None else args.seed_sets
    )
    cycles = settings.generation.cycles if args.cycles is None else args.cycles
    injection_enabled = (
        settings.generation.injection.enabled
        if args.injection is None
        else args.injection
    )
    protocol = load_protocol(PROTOCOL_PATH)
    seed_sets = load_seed_sets(SEEDS_PATH)
    info_repo = (
        load_information_fragments(settings.generation.information.source)
        if injection_enabled
        else None
    )

    if args.plan_only:
        inj_cfg = settings.generation.injection
        plan = build_plan(
            protocol,
            seed_sets,
            repetitions=repetitions,
            seed=seed,
            max_seed_sets=max_seed_sets,
            cycles=cycles,
            information_repository=info_repo,
            injection_enabled=injection_enabled,
            injection_strategy=inj_cfg.strategy,
            initial_probability=inj_cfg.initial_probability,
            final_probability=inj_cfg.final_probability,
            decay=inj_cfg.decay,
            decay_end_cycle=inj_cfg.decay_end_cycle,
            injection_seed=inj_cfg.seed,
            allow_repetition=settings.generation.information.allow_repetition,
        )
        counts = count_calls(plan, protocol)
        total_injections = sum(
            1 for blk in plan.blocks for cyc in blk.generation_schedule if cyc.injected
        )
        print(
            json.dumps(
                {
                    "protocol_version": protocol.version,
                    "model": settings.anthropic.model,
                    "seed": seed,
                    "repetitions": repetitions,
                    "cycles": cycles,
                    "injection_enabled": injection_enabled,
                    "planned_injections_per_group": total_injections,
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
        cycles=cycles,
        injection_enabled=injection_enabled,
        run_id=args.run_id,
        history_dir=args.history_dir,
        protocol=protocol,
        seed_sets=seed_sets,
        information_repository=info_repo,
        settings=settings,
    )
    print(f"Run saved to {run_dir}")

    run_reporting = settings.reporting.enabled if args.report is None else args.report
    if run_reporting:
        result = process_run(
            run_dir=run_dir,
            history_dir=args.history_dir,
            figures_dir=args.figures_dir,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
            llm_judge=args.llm_judge,
            settings=settings,
        )
        print(
            f"Report ({result['scoring_source']}) -> {result['report_path']}\n"
            f"Figures -> {result['figures_dir']}"
        )


if __name__ == "__main__":
    main()
