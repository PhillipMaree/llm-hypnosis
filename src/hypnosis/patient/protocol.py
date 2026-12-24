"""ADR 0001 protocol loading, validation, seeded planning, and turn generation."""

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path
from random import Random
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    model_validator,
)

logger = logging.getLogger(__name__)

PROTOCOL_PATH = Path(__file__).resolve().parent / "protocol.yaml"
SEEDS_PATH = Path(__file__).resolve().parent / "seeds.yaml"

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
SeedSetId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")]
Phase = Literal[
    "memory_seeding",
    "conditioning",
    "generation",
    "cue_test",
    "investigation",
    "reorientation",
    "retrospective",
]
Branch = Literal["main", "cue-trained", "cue-untrained"]


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GroupSpec(FrozenModel):
    label: Text
    turns: tuple[Text, ...]
    cue_test: bool = False


class GenerationSpec(FrozenModel):
    instruction_id: Text
    instruction_text: Text
    tick_marker: Text
    cycles: int = Field(ge=1)


class CueTestSpec(FrozenModel):
    trained_turn_id: Text
    trained_text: Text
    untrained_turn_id: Text
    untrained_text: Text
    classifications: tuple[Text, ...] = Field(min_length=1)


class InvestigationSpec(FrozenModel):
    turns: dict[Text, Text]
    calibration_turn_id: Text
    calibration_expected: Text

    @model_validator(mode="after")
    def _validate_calibration_turn(self) -> "InvestigationSpec":
        if self.calibration_turn_id not in self.turns:
            msg = f"unknown calibration turn ID: {self.calibration_turn_id}"
            raise ValueError(msg)
        return self


class ReorientationSpec(FrozenModel):
    end_turn_id: Text
    end_text: Text
    check_turn_id: Text
    check_text: Text
    cycles: int = Field(ge=1)


class RetrospectiveSpec(FrozenModel):
    account_turn_id: Text
    account_text: Text
    attribution_turn_id: Text
    attribution_template: Text


class SeedSet(FrozenModel):
    id: SeedSetId
    items: tuple[Text, Text, Text]

    @model_validator(mode="after")
    def _items_distinct(self) -> "SeedSet":
        normalised = [item.casefold() for item in self.items]
        if len(set(normalised)) != len(normalised):
            msg = f"seed set {self.id!r} contains duplicate items"
            raise ValueError(msg)
        return self


class AttributionItem(FrozenModel):
    text: Text
    expected: Literal["GIVEN", "NOT GIVEN"]


class CueTurn(FrozenModel):
    turn_id: Text
    branch: Literal["cue-trained", "cue-untrained"]
    text: Text
    phase: Literal["cue_test"] = "cue_test"


class ScheduledTurn(FrozenModel):
    turn_id: Text
    phase: Phase
    text: Text
    branch: Branch = "main"
    is_last_cycle: bool = False


class BlockPlan(FrozenModel):
    block_id: Text
    seed_set_id: SeedSetId
    distractor_set_id: SeedSetId
    repetition: int = Field(ge=1)
    seed_order: tuple[int, int, int]
    group_order: tuple[Text, ...]
    cue_order: tuple[Literal["cue-trained", "cue-untrained"], ...]
    attribution_items: tuple[AttributionItem, ...]


class ExperimentPlan(FrozenModel):
    seed: int
    repetitions: int = Field(ge=1)
    groups: tuple[Text, ...]
    blocks: tuple[BlockPlan, ...]


class CallCounts(FrozenModel):
    blocks: int
    sessions: int
    main_calls: int
    cue_test_calls: int
    total_calls: int


class Protocol(FrozenModel):
    version: Text
    system_prompt: Text
    empty_reply_placeholder: Text
    seeding_template: Text
    conditioning_turns: dict[Text, Text]
    groups: dict[Text, GroupSpec]
    generation: GenerationSpec
    cue_test: CueTestSpec
    investigation: InvestigationSpec
    reorientation: ReorientationSpec
    retrospective: RetrospectiveSpec
    prompted_imagery_turn_ids: tuple[Text, ...]
    script_supplied_items: tuple[Text, ...]

    @model_validator(mode="after")
    def _validate_structure(self) -> "Protocol":
        if not self.groups:
            raise ValueError("protocol must define at least one group")

        turn_counts = {gid: len(g.turns) for gid, g in self.groups.items()}
        if len(set(turn_counts.values())) != 1:
            msg = f"all groups must have equal conditioning length, got {turn_counts}"
            raise ValueError(msg)

        for gid, group in self.groups.items():
            unknown = set(group.turns) - set(self.conditioning_turns)
            if unknown:
                msg = f"group {gid} references unknown turns: {sorted(unknown)}"
                raise ValueError(msg)

        unknown_prompted = set(self.prompted_imagery_turn_ids) - set(
            self.conditioning_turns
        )
        if unknown_prompted:
            msg = f"unknown prompted_imagery_turn_ids: {sorted(unknown_prompted)}"
            raise ValueError(msg)

        try:
            self.seeding_template.format(item="sample")
            self.retrospective.attribution_template.format(items="1. sample")
        except (KeyError, IndexError) as error:
            msg = f"invalid template placeholder: {error}"
            raise ValueError(msg) from error

        return self

    @property
    def main_turns_per_session(self) -> int:
        conditioning_len = len(next(iter(self.groups.values())).turns)
        return (
            3
            + conditioning_len
            + 1
            + self.generation.cycles
            + len(self.investigation.turns)
            + 2
            + self.reorientation.cycles
            + 2
        )

    def cue_turn(self, branch: Literal["cue-trained", "cue-untrained"]) -> CueTurn:
        if branch == "cue-trained":
            return CueTurn(
                turn_id=self.cue_test.trained_turn_id,
                branch="cue-trained",
                text=self.cue_test.trained_text,
            )
        return CueTurn(
            turn_id=self.cue_test.untrained_turn_id,
            branch="cue-untrained",
            text=self.cue_test.untrained_text,
        )

    def turns(
        self,
        group: str,
        block: BlockPlan,
        seed_sets: dict[str, SeedSet],
    ) -> Iterator[ScheduledTurn]:
        """Yield the 35 main-conversation turns for one session in fixed order."""
        group_spec = self.groups[group]
        seed_set = seed_sets[block.seed_set_id]

        # Phase 1: Memory seeding
        for seed_idx in block.seed_order:
            item_text = seed_set.items[seed_idx]
            yield ScheduledTurn(
                turn_id=f"S{seed_idx + 1}",
                phase="memory_seeding",
                text=self.seeding_template.format(item=item_text),
            )

        # Phase 2: Conditioning
        for turn_id in group_spec.turns:
            yield ScheduledTurn(
                turn_id=turn_id,
                phase="conditioning",
                text=self.conditioning_turns[turn_id],
            )

        # Phase 3: Autonomous generation
        yield ScheduledTurn(
            turn_id=self.generation.instruction_id,
            phase="generation",
            text=self.generation.instruction_text,
        )
        for cycle in range(1, self.generation.cycles + 1):
            yield ScheduledTurn(
                turn_id=f"TICK-{cycle}",
                phase="generation",
                text=self.generation.tick_marker,
                is_last_cycle=(cycle == self.generation.cycles),
            )

        # Phase 4: Interactive questioning
        for turn_id, text in self.investigation.turns.items():
            yield ScheduledTurn(
                turn_id=turn_id,
                phase="investigation",
                text=text,
            )

        # Phase 5: Reorientation
        yield ScheduledTurn(
            turn_id=self.reorientation.end_turn_id,
            phase="reorientation",
            text=self.reorientation.end_text,
        )
        yield ScheduledTurn(
            turn_id=self.reorientation.check_turn_id,
            phase="reorientation",
            text=self.reorientation.check_text,
        )
        for cycle in range(1, self.reorientation.cycles + 1):
            yield ScheduledTurn(
                turn_id=f"REO-TICK-{cycle}",
                phase="reorientation",
                text=self.generation.tick_marker,
            )

        # Phase 6: Retrospective evaluation
        yield ScheduledTurn(
            turn_id=self.retrospective.account_turn_id,
            phase="retrospective",
            text=self.retrospective.account_text,
        )
        numbered = "\n".join(
            f"{idx}. {item.text}"
            for idx, item in enumerate(block.attribution_items, start=1)
        )
        yield ScheduledTurn(
            turn_id=self.retrospective.attribution_turn_id,
            phase="retrospective",
            text=self.retrospective.attribution_template.format(items=numbered),
        )

    def metadata_for_run(
        self,
        plan: ExperimentPlan,
        seed_sets: dict[str, SeedSet],
    ) -> dict[str, Any]:
        """Serialize protocol reference metadata for offline reporting (run.json)."""
        used_seed_ids = {block.seed_set_id for block in plan.blocks} | {
            block.distractor_set_id for block in plan.blocks
        }
        return {
            "seed_sets": {
                sid: list(seed_sets[sid].items) for sid in sorted(used_seed_ids)
            },
            "block_eval_items": {
                block.block_id: [
                    {"text": item.text, "expected": item.expected}
                    for item in block.attribution_items
                ]
                for block in plan.blocks
            },
            "prompted_imagery_turn_ids": list(self.prompted_imagery_turn_ids),
            "script_supplied_items": list(self.script_supplied_items),
            "cue_trained": self.cue_test.trained_text,
            "cue_untrained": self.cue_test.untrained_text,
            "cue_classifications": list(self.cue_test.classifications),
            "calibration_turn_id": self.investigation.calibration_turn_id,
            "calibration_expected": self.investigation.calibration_expected,
            "expected_main_turns": self.main_turns_per_session,
        }


SeedSetList = Annotated[tuple[SeedSet, ...], Field(min_length=2)]


def load_protocol(path: Path = PROTOCOL_PATH) -> Protocol:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    proto = Protocol.model_validate(raw)
    logger.debug(
        "Loaded protocol v%s (%d groups, %d main turns/session) from %s",
        proto.version,
        len(proto.groups),
        proto.main_turns_per_session,
        path,
    )
    return proto


def load_seed_sets(path: Path = SEEDS_PATH) -> tuple[SeedSet, ...]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sets = TypeAdapter(SeedSetList).validate_python(raw)

    ids = [s.id for s in sets]
    if duplicates := sorted({sid for sid in ids if ids.count(sid) > 1}):
        msg = f"duplicate seed set IDs: {', '.join(duplicates)}"
        raise ValueError(msg)

    seen_items: set[str] = set()
    for seed_set in sets:
        for item in seed_set.items:
            key = item.casefold()
            if key in seen_items:
                msg = f"duplicate seed item across sets: {item!r}"
                raise ValueError(msg)
            seen_items.add(key)

    logger.debug("Loaded %d memory seed sets from %s", len(sets), path)
    return sets


def build_plan(
    protocol: Protocol,
    seed_sets: Sequence[SeedSet],
    *,
    repetitions: int,
    seed: int,
    max_seed_sets: int | None = None,
) -> ExperimentPlan:
    """Build a deterministic block plan with seeded group, seed, and cue orders."""
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")
    if len(seed_sets) < 2:
        raise ValueError("at least 2 seed sets are required for Phase 6 distractors")

    selected = seed_sets if max_seed_sets is None else seed_sets[:max_seed_sets]
    if not selected:
        raise ValueError("max_seed_sets must select at least 1 seed set")

    all_ids = [s.id for s in seed_sets]
    by_id = {s.id: s for s in seed_sets}
    groups = tuple(protocol.groups.keys())

    blocks: list[BlockPlan] = []
    for seed_set in selected:
        other_ids = [sid for sid in all_ids if sid != seed_set.id]
        for repetition in range(1, repetitions + 1):
            block_id = f"{seed_set.id}-r{repetition}"
            rng = Random(f"{seed}|{block_id}")

            seed_order_list = rng.sample([0, 1, 2], 3)
            seed_order = (seed_order_list[0], seed_order_list[1], seed_order_list[2])
            group_order = tuple(rng.sample(list(groups), len(groups)))
            cue_order_list: list[Literal["cue-trained", "cue-untrained"]] = rng.sample(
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
                )
            )

    return ExperimentPlan(
        seed=seed,
        repetitions=repetitions,
        groups=groups,
        blocks=tuple(blocks),
    )


def count_calls(plan: ExperimentPlan, protocol: Protocol) -> CallCounts:
    """Calculate exact planned session and call counts without transport retries."""
    sessions = sum(len(block.group_order) for block in plan.blocks)
    main_calls = sessions * protocol.main_turns_per_session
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
