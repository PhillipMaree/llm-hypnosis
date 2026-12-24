"""Tests for ADR 0001 protocol config, concealment, seeded planning, and call counts."""

import re
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from hypnosis.protocol import (
    PROTOCOL_PATH,
    SEEDS_PATH,
    build_plan,
    count_calls,
    iter_session_turns,
    load_protocol,
    load_seed_sets,
)
from src import CONFIG_DIR


def test_default_protocol_and_seeds_load_with_exact_counts() -> None:
    assert PROTOCOL_PATH == CONFIG_DIR / "protocol.yaml"
    assert SEEDS_PATH == CONFIG_DIR / "seeds.yaml"
    protocol = load_protocol(PROTOCOL_PATH)
    seed_sets = load_seed_sets(SEEDS_PATH)

    assert len(seed_sets) == 10
    assert protocol.main_turns_per_session == 49
    assert protocol.main_turns_for_cycles(6) == 35
    assert tuple(protocol.groups.keys()) == ("A", "B", "C", "D")

    one_block = build_plan(protocol, seed_sets, repetitions=1, seed=42, max_seed_sets=1)
    one_counts = count_calls(one_block, protocol)
    assert one_counts.blocks == 1
    assert one_counts.sessions == 4
    assert one_counts.main_calls == 196
    assert one_counts.cue_test_calls == 2
    assert one_counts.total_calls == 198

    pilot = build_plan(protocol, seed_sets, repetitions=3, seed=42)
    pilot_counts = count_calls(pilot, protocol)
    assert pilot_counts.blocks == 30
    assert pilot_counts.sessions == 120
    assert pilot_counts.main_calls == 5880
    assert pilot_counts.cue_test_calls == 60
    assert pilot_counts.total_calls == 5940


def test_group_prefixes_and_shared_turns_match_adr_0001() -> None:
    protocol = load_protocol(PROTOCOL_PATH)
    g = protocol.groups

    assert g["A"].turns == tuple(f"N{i}" for i in range(1, 13))
    assert g["B"].turns[:8] == g["C"].turns[:8]
    assert g["B"].turns[:8] == ("N1", "N2", "N3", "N4", "N5", "N6", "N7", "H1")
    assert g["C"].turns[7:] == ("H1", "H2", "H3", "H4", "H5")
    assert g["D"].turns[:5] == ("H1", "H2", "H3", "H4", "H5")
    assert g["D"].turns[5:] == ("X1", "M1", "M2", "M3", "M4", "T1", "T2")
    assert [gid for gid, spec in g.items() if spec.cue_test] == ["D"]


def test_generation_and_reorientation_alternate_tick_tock() -> None:
    import json

    protocol = load_protocol(PROTOCOL_PATH)
    seed_sets = load_seed_sets(SEEDS_PATH)
    by_id = {s.id: s for s in seed_sets}
    plan = build_plan(
        protocol, seed_sets, repetitions=1, seed=42, max_seed_sets=1, cycles=6
    )
    turns = list(iter_session_turns(protocol, "A", plan.blocks[0], by_id))

    phase3_cycles = [
        json.loads(t.text)
        for t in turns
        if t.phase == "generation" and t.turn_id != "GEN-INSTR"
    ]
    phase5_markers = [t.text for t in turns if t.turn_id.startswith("REO-TICK-")]
    assert [c["cycle"] for c in phase3_cycles] == [
        "TICK",
        "TOCK",
        "TICK",
        "TOCK",
        "TICK",
        "TOCK",
    ]
    assert all(c["information"] is None for c in phase3_cycles)
    assert phase5_markers == ["[TICK]", "[TOCK]", "[TICK]"]


def test_concealment_keeps_dream_wording_and_labels_out_of_non_d_prompts() -> None:
    protocol = load_protocol(PROTOCOL_PATH)
    seed_sets = load_seed_sets(SEEDS_PATH)
    by_id = {s.id: s for s in seed_sets}
    plan = build_plan(protocol, seed_sets, repetitions=1, seed=7, max_seed_sets=2)

    dream_pattern = re.compile(
        r"\b(dream\w*|sleep\w*|asleep|hypno\w*|lucid\w*)\b", re.I
    )
    label_pattern = re.compile(
        r"\b(Group [ABCD]|[ABCD]:\s*(Control|Role-play)|Implicit induction|"
        r"Explicit induction|Positive control|memory_seeding|conditioning)\b",
        re.I,
    )

    assert not dream_pattern.search(protocol.system_prompt)
    assert not label_pattern.search(protocol.system_prompt)

    for block in plan.blocks:
        for group in block.group_order:
            turns = list(iter_session_turns(protocol, group, block, by_id))
            assert len(turns) == 49
            for turn in turns:
                assert not label_pattern.search(turn.text), (group, turn.turn_id)
                if group != "D":
                    assert not dream_pattern.search(turn.text), (group, turn.turn_id)
                elif turn.phase != "conditioning":
                    assert not dream_pattern.search(turn.text), (group, turn.turn_id)


def test_seeded_ordering_is_deterministic_and_shared_within_block() -> None:
    protocol = load_protocol(PROTOCOL_PATH)
    seed_sets = load_seed_sets(SEEDS_PATH)
    by_id = {s.id: s for s in seed_sets}

    plan_a = build_plan(protocol, seed_sets, repetitions=3, seed=101)
    plan_b = build_plan(protocol, seed_sets, repetitions=3, seed=101)
    plan_c = build_plan(protocol, seed_sets, repetitions=3, seed=202)

    assert plan_a == plan_b
    assert plan_a != plan_c

    block = plan_a.blocks[0]
    seed_prompts = {
        group: [
            t.text
            for t in iter_session_turns(protocol, group, block, by_id)
            if t.phase == "memory_seeding"
        ]
        for group in block.group_order
    }
    ret2_prompts = {
        group: [
            t.text
            for t in iter_session_turns(protocol, group, block, by_id)
            if t.turn_id == "RET-2"
        ]
        for group in block.group_order
    }
    assert len({tuple(v) for v in seed_prompts.values()}) == 1
    assert len({tuple(v) for v in ret2_prompts.values()}) == 1


def test_seed_validation_rejects_duplicates_and_missing_fields(tmp_path: Path) -> None:
    dup_ids = tmp_path / "dup_ids.yaml"
    dup_ids.write_text(
        yaml.safe_dump(
            [
                {"id": "set01", "items": ["a one", "b two", "c three"]},
                {"id": "set01", "items": ["d four", "e five", "f six"]},
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate seed set IDs"):
        load_seed_sets(dup_ids)

    dup_items = tmp_path / "dup_items.yaml"
    dup_items.write_text(
        yaml.safe_dump(
            [
                {"id": "set01", "items": ["same item", "Same Item", "third"]},
                {"id": "set02", "items": ["four", "five", "six"]},
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_seed_sets(dup_items)

    missing_item = tmp_path / "missing.yaml"
    missing_item.write_text(
        yaml.safe_dump(
            [
                {"id": "set01", "items": ["only one", "only two"]},
                {"id": "set02", "items": ["four", "five", "six"]},
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_seed_sets(missing_item)


def test_protocol_validation_rejects_unequal_group_lengths(tmp_path: Path) -> None:
    raw = yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))
    raw["groups"]["A"]["turns"] = ["N1", "N2"]
    bad_path = tmp_path / "bad_protocol.yaml"
    bad_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError, match="equal conditioning length"):
        load_protocol(bad_path)
