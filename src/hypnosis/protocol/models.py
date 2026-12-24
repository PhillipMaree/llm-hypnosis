"""Pydantic schemas and structural validators for ADR 0001 protocol configs."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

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
CueBranch = Literal["cue-trained", "cue-untrained"]
Branch = Literal["main", "cue-trained", "cue-untrained"]
CycleKind = Literal["TICK", "TOCK"]


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GroupSpec(FrozenModel):
    label: Text
    turns: tuple[Text, ...]
    cue_test: bool = False


class GenerationSpec(FrozenModel):
    instruction_id: Text
    instruction_text: Text
    tick_markers: tuple[Text, ...] = Field(min_length=1)
    cycles: int = Field(ge=1)

    def marker_for_cycle(self, cycle: int) -> str:
        """Return the 1-indexed cycle heartbeat marker across tick_markers."""
        return self.tick_markers[(cycle - 1) % len(self.tick_markers)]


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
    branch: CueBranch
    text: Text
    phase: Literal["cue_test"] = "cue_test"


class CyclePlan(FrozenModel):
    """One pre-generated TICK or TOCK cycle shared across all groups in a block."""

    cycle_index: int = Field(ge=1)
    cycle_kind: CycleKind
    injected: bool = False
    injection_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    fragment_id: Text | None = None
    fragment_category: Text | None = None
    fragment_provenance: Text | None = None
    fragment_text: Text | None = None


class ScheduledTurn(FrozenModel):
    turn_id: Text
    phase: Phase
    text: Text
    branch: Branch = "main"
    is_last_cycle: bool = False
    cycle_index: int | None = None
    cycle_kind: CycleKind | None = None
    injected: bool | None = None
    injection_probability: float | None = None
    fragment_id: Text | None = None
    fragment_category: Text | None = None
    fragment_provenance: Text | None = None


class BlockPlan(FrozenModel):
    block_id: Text
    seed_set_id: SeedSetId
    distractor_set_id: SeedSetId
    repetition: int = Field(ge=1)
    seed_order: tuple[int, int, int]
    group_order: tuple[Text, ...]
    cue_order: tuple[CueBranch, ...]
    attribution_items: tuple[AttributionItem, ...]
    generation_schedule: tuple[CyclePlan, ...] = ()


class ExperimentPlan(FrozenModel):
    seed: int
    repetitions: int = Field(ge=1)
    cycles: int = Field(ge=1)
    injection_enabled: bool = True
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

    def main_turns_for_cycles(self, cycles: int | None = None) -> int:
        conditioning_len = len(next(iter(self.groups.values())).turns)
        gen_cycles = self.generation.cycles if cycles is None else cycles
        return (
            3
            + conditioning_len
            + 1
            + gen_cycles
            + len(self.investigation.turns)
            + 2
            + self.reorientation.cycles
            + 2
        )

    @property
    def main_turns_per_session(self) -> int:
        return self.main_turns_for_cycles()


SeedSetList = Annotated[tuple[SeedSet, ...], Field(min_length=2)]
