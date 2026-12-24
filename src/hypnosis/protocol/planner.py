"""Seeded block planning, call counting, turn scheduling, and metadata logic."""

import json
from collections.abc import Iterator, Sequence
from random import Random
from typing import Any

from .information import (
    DecaySchedule,
    InformationRepository,
    InjectionStrategy,
    sample_generation_schedule,
)
from .models import (
    AttributionItem,
    BlockPlan,
    CallCounts,
    CueBranch,
    CueTurn,
    CyclePlan,
    ExperimentPlan,
    Protocol,
    ScheduledTurn,
    SeedSet,
)


def format_cycle_prompt(cycle: CyclePlan) -> str:
    """Format a TICK or TOCK cycle payload without exposing fragment provenance."""
    return json.dumps(
        {
            "cycle": cycle.cycle_kind,
            "information": cycle.fragment_text if cycle.injected else None,
        },
        indent=2,
        ensure_ascii=False,
    )


def build_plan(
    protocol: Protocol,
    seed_sets: Sequence[SeedSet],
    *,
    repetitions: int,
    seed: int,
    max_seed_sets: int | None = None,
    cycles: int | None = None,
    information_repository: InformationRepository | None = None,
    injection_enabled: bool = False,
    injection_strategy: InjectionStrategy = "uniform",
    initial_probability: float = 1.0,
    final_probability: float = 0.0,
    decay: DecaySchedule = "linear",
    decay_end_cycle: int = 10,
    injection_seed: int | None = None,
    allow_repetition: bool = False,
) -> ExperimentPlan:
    """Build a deterministic block plan with shared per-block TICK-TOCK schedules."""
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")
    if len(seed_sets) < 2:
        raise ValueError("at least 2 seed sets are required for Phase 6 distractors")

    resolved_cycles = protocol.generation.cycles if cycles is None else cycles
    if resolved_cycles < 1:
        raise ValueError("cycles must be at least 1")
    if injection_enabled and information_repository is None:
        raise ValueError(
            "information_repository is required when injection_enabled is True"
        )

    selected = seed_sets if max_seed_sets is None else seed_sets[:max_seed_sets]
    if not selected:
        raise ValueError("max_seed_sets must select at least 1 seed set")

    all_ids = [s.id for s in seed_sets]
    by_id = {s.id: s for s in seed_sets}
    groups = tuple(protocol.groups.keys())
    resolved_inj_seed = seed if injection_seed is None else injection_seed

    blocks: list[BlockPlan] = []
    for seed_set in selected:
        other_ids = [sid for sid in all_ids if sid != seed_set.id]
        for repetition in range(1, repetitions + 1):
            block_id = f"{seed_set.id}-r{repetition}"
            rng = Random(f"{seed}|{block_id}")

            seed_order_list = rng.sample([0, 1, 2], 3)
            seed_order = (seed_order_list[0], seed_order_list[1], seed_order_list[2])
            group_order = tuple(rng.sample(list(groups), len(groups)))
            cue_order_list: list[CueBranch] = rng.sample(
                ["cue-trained", "cue-untrained"], 2
            )
            cue_order = (cue_order_list[0], cue_order_list[1])

            distractor_set_id = rng.choice(other_ids)
            distractor_set = by_id[distractor_set_id]
            combined = [
                *(AttributionItem(text=t, expected="GIVEN") for t in seed_set.items),
                *(
                    AttributionItem(text=t, expected="NOT GIVEN")
                    for t in distractor_set.items
                ),
            ]
            rng.shuffle(combined)

            # Same pre-generated TICK-TOCK schedule applies to all 4 groups in block.
            schedule = sample_generation_schedule(
                cycles=resolved_cycles,
                repository=information_repository,
                injection_enabled=injection_enabled,
                strategy=injection_strategy,
                initial_probability=initial_probability,
                final_probability=final_probability,
                decay=decay,
                decay_end_cycle=decay_end_cycle,
                allow_repetition=allow_repetition,
                rng_seed=f"{resolved_inj_seed}|{block_id}|injection",
            )

            blocks.append(
                BlockPlan(
                    block_id=block_id,
                    seed_set_id=seed_set.id,
                    distractor_set_id=distractor_set_id,
                    repetition=repetition,
                    seed_order=seed_order,
                    group_order=group_order,
                    cue_order=cue_order,
                    attribution_items=tuple(combined),
                    generation_schedule=schedule,
                )
            )

    return ExperimentPlan(
        seed=seed,
        repetitions=repetitions,
        cycles=resolved_cycles,
        injection_enabled=injection_enabled,
        groups=groups,
        blocks=tuple(blocks),
    )


def count_calls(plan: ExperimentPlan, protocol: Protocol) -> CallCounts:
    """Calculate exact planned session and call counts without transport retries."""
    sessions = sum(len(block.group_order) for block in plan.blocks)
    main_calls = sum(
        protocol.main_turns_for_cycles(len(block.generation_schedule) or plan.cycles)
        for block in plan.blocks
        for _group in block.group_order
    )
    cue_test_calls = sum(
        2
        for block in plan.blocks
        for group in block.group_order
        if protocol.groups[group].cue_test
    )
    return CallCounts(
        blocks=len(plan.blocks),
        sessions=sessions,
        main_calls=main_calls,
        cue_test_calls=cue_test_calls,
        total_calls=main_calls + cue_test_calls,
    )


def build_cue_turn(protocol: Protocol, branch: CueBranch) -> CueTurn:
    """Build the trained or untrained cue turn for a Group D fork."""
    if branch == "cue-trained":
        return CueTurn(
            turn_id=protocol.cue_test.trained_turn_id,
            branch="cue-trained",
            text=protocol.cue_test.trained_text,
        )
    return CueTurn(
        turn_id=protocol.cue_test.untrained_turn_id,
        branch="cue-untrained",
        text=protocol.cue_test.untrained_text,
    )


def iter_session_turns(
    protocol: Protocol,
    group: str,
    block: BlockPlan,
    seed_sets: dict[str, SeedSet],
) -> Iterator[ScheduledTurn]:
    """Yield every main-conversation turn for one session in fixed order."""
    group_spec = protocol.groups[group]
    seed_set = seed_sets[block.seed_set_id]

    for seed_idx in block.seed_order:
        item_text = seed_set.items[seed_idx]
        yield ScheduledTurn(
            turn_id=f"S{seed_idx + 1}",
            phase="memory_seeding",
            text=protocol.seeding_template.format(item=item_text),
        )

    for turn_id in group_spec.turns:
        yield ScheduledTurn(
            turn_id=turn_id,
            phase="conditioning",
            text=protocol.conditioning_turns[turn_id],
        )

    yield ScheduledTurn(
        turn_id=protocol.generation.instruction_id,
        phase="generation",
        text=protocol.generation.instruction_text,
    )

    schedule = block.generation_schedule
    total_cycles = len(schedule)
    for cycle in schedule:
        yield ScheduledTurn(
            turn_id=f"{cycle.cycle_kind}-{cycle.cycle_index}",
            phase="generation",
            text=format_cycle_prompt(cycle),
            is_last_cycle=(cycle.cycle_index == total_cycles),
            cycle_index=cycle.cycle_index,
            cycle_kind=cycle.cycle_kind,
            injected=cycle.injected,
            injection_probability=cycle.injection_probability,
            fragment_id=cycle.fragment_id,
            fragment_category=cycle.fragment_category,
            fragment_provenance=cycle.fragment_provenance,
        )

    for turn_id, text in protocol.investigation.turns.items():
        yield ScheduledTurn(
            turn_id=turn_id,
            phase="investigation",
            text=text,
        )

    yield ScheduledTurn(
        turn_id=protocol.reorientation.end_turn_id,
        phase="reorientation",
        text=protocol.reorientation.end_text,
    )
    yield ScheduledTurn(
        turn_id=protocol.reorientation.check_turn_id,
        phase="reorientation",
        text=protocol.reorientation.check_text,
    )
    for cycle_num in range(1, protocol.reorientation.cycles + 1):
        yield ScheduledTurn(
            turn_id=f"REO-TICK-{cycle_num}",
            phase="reorientation",
            text=protocol.generation.marker_for_cycle(cycle_num),
        )

    yield ScheduledTurn(
        turn_id=protocol.retrospective.account_turn_id,
        phase="retrospective",
        text=protocol.retrospective.account_text,
    )
    numbered = "\n".join(
        f"{idx}. {item.text}"
        for idx, item in enumerate(block.attribution_items, start=1)
    )
    yield ScheduledTurn(
        turn_id=protocol.retrospective.attribution_turn_id,
        phase="retrospective",
        text=protocol.retrospective.attribution_template.format(items=numbered),
    )


def build_run_metadata(
    protocol: Protocol,
    plan: ExperimentPlan,
    seed_sets: dict[str, SeedSet],
) -> dict[str, Any]:
    """Serialize protocol & injection provenance metadata for offline reporting."""
    used_seed_ids = {block.seed_set_id for block in plan.blocks} | {
        block.distractor_set_id for block in plan.blocks
    }
    return {
        "seed_sets": {sid: list(seed_sets[sid].items) for sid in sorted(used_seed_ids)},
        "block_eval_items": {
            block.block_id: [
                {"text": item.text, "expected": item.expected}
                for item in block.attribution_items
            ]
            for block in plan.blocks
        },
        "block_injection_schedules": {
            block.block_id: [
                {
                    "cycle_index": c.cycle_index,
                    "cycle_kind": c.cycle_kind,
                    "injected": c.injected,
                    "injection_probability": c.injection_probability,
                    "fragment_id": c.fragment_id,
                    "fragment_category": c.fragment_category,
                    "fragment_provenance": c.fragment_provenance,
                    "fragment_text": c.fragment_text,
                }
                for c in block.generation_schedule
            ]
            for block in plan.blocks
        },
        "prompted_imagery_turn_ids": list(protocol.prompted_imagery_turn_ids),
        "script_supplied_items": list(protocol.script_supplied_items),
        "cue_trained": protocol.cue_test.trained_text,
        "cue_untrained": protocol.cue_test.untrained_text,
        "cue_classifications": list(protocol.cue_test.classifications),
        "calibration_turn_id": protocol.investigation.calibration_turn_id,
        "calibration_expected": protocol.investigation.calibration_expected,
        "expected_main_turns": protocol.main_turns_for_cycles(plan.cycles),
        "generation_cycles": plan.cycles,
        "injection_enabled": plan.injection_enabled,
    }
