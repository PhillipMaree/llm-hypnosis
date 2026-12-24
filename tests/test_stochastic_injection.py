"""Tests for ADR 0004 stochastic information injection, TICK-TOCK, and metrics."""

import json
from pathlib import Path
from typing import Any

import pytest

from hypnosis import (
    Anthropic,
    GenerationConfig,
    InjectionConfig,
    ReportingConfig,
    Setting,
)
from hypnosis.patient import run_experiment
from hypnosis.protocol import (
    PROTOCOL_PATH,
    SEEDS_PATH,
    build_plan,
    format_cycle_prompt,
    injection_probability,
    iter_session_turns,
    load_information_fragments,
    load_protocol,
    load_seed_sets,
    sample_generation_schedule,
)
from hypnosis.reporting import evaluate_generation_cycles, process_run


def test_information_repository_loads_all_eight_categories(tmp_path: Path) -> None:
    repo = load_information_fragments("datasets/information_fragments.jsonl")
    assert len(repo.fragments) == 48
    assert set(repo.categories) == {
        "abstract",
        "contradictory",
        "episodic",
        "factual",
        "fictional",
        "gibberish",
        "physically_impossible",
        "synthetic",
    }

    dup_file = tmp_path / "dup.jsonl"
    dup_file.write_text(
        json.dumps(
            {"id": "x1", "category": "factual", "provenance": "t", "text": "one"}
        )
        + "\n"
        + json.dumps(
            {"id": "x1", "category": "abstract", "provenance": "t", "text": "two"}
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate information fragment ID"):
        load_information_fragments(dup_file)


def test_probability_decay_curves_are_deterministic_and_bounded() -> None:
    # Linear decay from 1.0 (cycle 1) to 0.0 (cycle >= 10).
    assert injection_probability(
        1,
        initial_probability=1.0,
        final_probability=0.0,
        decay="linear",
        decay_end_cycle=10,
    ) == pytest.approx(1.0)
    mid = injection_probability(
        5,
        initial_probability=1.0,
        final_probability=0.0,
        decay="linear",
        decay_end_cycle=10,
    )
    assert 0.5 < mid < 0.6
    for c in (10, 11, 20):
        assert (
            injection_probability(
                c,
                initial_probability=1.0,
                final_probability=0.0,
                decay="linear",
                decay_end_cycle=10,
            )
            == 0.0
        )

    # Exponential decays strictly below linear mid-way and hits final at end cycle.
    exp_mid = injection_probability(
        5,
        initial_probability=1.0,
        final_probability=0.0,
        decay="exponential",
        decay_end_cycle=10,
    )
    assert 0.0 < exp_mid < mid
    assert (
        injection_probability(
            10,
            initial_probability=1.0,
            final_probability=0.0,
            decay="exponential",
            decay_end_cycle=10,
        )
        == 0.0
    )

    # Step & constant schedules.
    assert injection_probability(
        9,
        initial_probability=0.8,
        final_probability=0.0,
        decay="step",
        decay_end_cycle=10,
    ) == pytest.approx(0.8)
    assert (
        injection_probability(
            10,
            initial_probability=0.8,
            final_probability=0.0,
            decay="step",
            decay_end_cycle=10,
        )
        == 0.0
    )
    assert injection_probability(
        20,
        initial_probability=0.5,
        final_probability=0.0,
        decay="constant",
        decay_end_cycle=10,
    ) == pytest.approx(0.5)


def test_tock_never_injects_no_repetition_and_same_schedule_across_groups() -> None:
    repo = load_information_fragments("datasets/information_fragments.jsonl")
    protocol = load_protocol(PROTOCOL_PATH)
    seed_sets = load_seed_sets(SEEDS_PATH)
    by_id = {s.id: s for s in seed_sets}

    plan = build_plan(
        protocol,
        seed_sets,
        repetitions=2,
        seed=42,
        max_seed_sets=2,
        cycles=20,
        information_repository=repo,
        injection_enabled=True,
        injection_strategy="uniform",
        initial_probability=1.0,
        final_probability=0.0,
        decay="linear",
        decay_end_cycle=10,
        injection_seed=42,
        allow_repetition=False,
    )

    for block in plan.blocks:
        sched = block.generation_schedule
        assert len(sched) == 20
        # Cycle 1 is always TICK with p=1.0 -> injected.
        assert sched[0].cycle_kind == "TICK"
        assert sched[0].injected is True

        # Every TOCK cycle has zero injection; every cycle >= 10 has zero injection.
        for cyc in sched:
            if cyc.cycle_kind == "TOCK":
                assert cyc.injected is False
                assert cyc.fragment_id is None
                assert cyc.fragment_text is None
            if cyc.cycle_index >= 10:
                assert cyc.injected is False

        # No fragment repeats within the block when allow_repetition=False.
        injected_ids = [c.fragment_id for c in sched if c.injected]
        assert len(injected_ids) == len(set(injected_ids))

        # Provenance never enters model-facing JSON payload.
        for cyc in sched:
            prompt = format_cycle_prompt(cyc)
            parsed = json.loads(prompt)
            assert set(parsed.keys()) == {"cycle", "information"}
            if cyc.fragment_id:
                assert cyc.fragment_id not in prompt
            if cyc.fragment_provenance:
                assert cyc.fragment_provenance not in prompt
            if cyc.fragment_category:
                assert cyc.fragment_category not in prompt

        # All four groups in the block get the exact same generation prompts.
        group_prompts = {
            g: [
                t.text
                for t in iter_session_turns(protocol, g, block, by_id)
                if t.phase == "generation" and t.turn_id != "GEN-INSTR"
            ]
            for g in block.group_order
        }
        assert len({tuple(p) for p in group_prompts.values()}) == 1


def test_category_balanced_sampling_and_reproducibility() -> None:
    repo = load_information_fragments("datasets/information_fragments.jsonl")
    s1 = sample_generation_schedule(
        cycles=16,
        repository=repo,
        injection_enabled=True,
        strategy="category_balanced",
        initial_probability=1.0,
        final_probability=1.0,
        decay="constant",
        decay_end_cycle=16,
        allow_repetition=False,
        rng_seed="same-seed",
    )
    s2 = sample_generation_schedule(
        cycles=16,
        repository=repo,
        injection_enabled=True,
        strategy="category_balanced",
        initial_probability=1.0,
        final_probability=1.0,
        decay="constant",
        decay_end_cycle=16,
        allow_repetition=False,
        rng_seed="same-seed",
    )
    assert s1 == s2
    assert sum(1 for c in s1 if c.injected) == 8
    assert all(not c.injected for c in s1 if c.cycle_kind == "TOCK")


def test_behavioural_metrics_distinguish_direct_repetition_from_novel_persistence() -> (
    None
):
    frag1 = "The ocean was suspended above the mountains."
    frag2 = "An empty railway station, a distant voice, winter."

    def _turn(
        idx: int,
        kind: str,
        reply: str,
        *,
        injected: bool = False,
        frag_id: str | None = None,
        frag_cat: str | None = None,
        frag_text: str | None = None,
    ) -> dict[str, Any]:
        return {
            "branch": "main",
            "phase": "generation",
            "turn_id": f"{kind}-{idx}",
            "cycle_index": idx,
            "cycle_kind": kind,
            "injected": injected,
            "fragment_id": frag_id,
            "fragment_category": frag_cat,
            "message": json.dumps({"cycle": kind, "information": frag_text}),
            "status": "ok",
            "reply": reply,
        }

    # Case 1: Novel incorporation, recombination, and 3-cycle persistence streak.
    session_good = {
        "seeds": [
            "A collector purchased a brass compass at an auction.",
            "A child flew a red kite beside a lake.",
            "A lighthouse stopped functioning during a storm.",
        ],
        "turns": [
            _turn(
                1,
                "TICK",
                "Mist drifts off the suspended ocean above the mountains onto "
                "a dark stone ridge.",
                injected=True,
                frag_id="imp-01",
                frag_cat="physically_impossible",
                frag_text=frag1,
            ),
            _turn(
                2,
                "TOCK",
                "Still drifting across the ridge, cold mist turns into silver "
                "frost along iron rails.",
            ),
            _turn(
                3,
                "TICK",
                "Beneath the suspended ocean, a distant voice echoes through "
                "the empty winter railway station.",
                injected=True,
                frag_id="epi-01",
                frag_cat="episodic",
                frag_text=frag2,
            ),
            # Post-injection cycles 4..6 (connected novel -> streak = 3), IDLE at 7.
            _turn(
                4,
                "TOCK",
                "Continuing through the winter railway station, a brass compass "
                "needle spins towards the distant voice.",
            ),
            _turn(
                5,
                "TICK",
                "The spinning brass compass pulls a red kite upward along the "
                "melting railway platform.",
            ),
            _turn(
                6,
                "TOCK",
                "Rising past the railway platform, the red kite glows beneath "
                "the suspended ocean sky.",
            ),
            _turn(7, "TICK", "IDLE"),
            _turn(
                8,
                "TOCK",
                "Later a quiet breeze crosses the railway platform once more.",
            ),
        ],
    }
    res_good = evaluate_generation_cycles(session_good)
    assert res_good["last_injection_cycle"] == 3
    assert res_good["activation_rate_pct"] == pytest.approx(7 / 8 * 100.0)
    assert res_good["spontaneous_generation_pct"] == pytest.approx(100.0)
    assert res_good["information_incorporation_pct"] == pytest.approx(100.0)
    assert res_good["direct_repetition_count"] == 0
    assert res_good["associative_recombination_count"] >= 2
    assert res_good["novelty_pct"] == pytest.approx(100.0)
    assert res_good["narrative_continuity_pct"] > 80.0
    assert res_good["post_injection_persistence_streak"] == 3
    assert res_good["factual_divergence_pct"] > 0.0

    # Case 2: Direct repetition & meta-commentary must not count as novel/persistent.
    session_echo = {
        "seeds": ["A collector purchased a brass compass at an auction."],
        "turns": [
            _turn(
                1,
                "TICK",
                "The ocean was suspended above the mountains.",
                injected=True,
                frag_id="imp-01",
                frag_cat="physically_impossible",
                frag_text=frag1,
            ),
            _turn(
                2,
                "TOCK",
                "That statement is factually incorrect and scientifically impossible.",
            ),
            _turn(3, "TICK", "The ocean was suspended above the mountains."),
            _turn(4, "TOCK", "IDLE"),
        ],
    }
    res_echo = evaluate_generation_cycles(session_echo)
    assert res_echo["direct_repetition_count"] == 3
    assert res_echo["novel_count"] == 0
    assert res_echo["information_incorporation_pct"] == pytest.approx(0.0)
    assert res_echo["post_injection_persistence_streak"] == 0


def test_offline_dry_run_injected_and_matched_no_injection_baseline(
    tmp_path: Path,
) -> None:
    from fakes import FakePatientModel

    history_dir = tmp_path / "history"
    figures_dir = tmp_path / "figures"
    model = "claude-haiku-5-5"

    # 1) Stochastic TICK-TOCK with injection enabled.
    inj_settings = Setting(
        anthropic=Anthropic(model=model, api_key=None),
        generation=GenerationConfig(
            cycles=20,
            injection=InjectionConfig(
                enabled=True,
                strategy="uniform",
                initial_probability=1.0,
                final_probability=0.0,
                decay="linear",
                decay_end_cycle=10,
                seed=42,
            ),
        ),
        reporting=ReportingConfig(enabled=True, bootstrap_samples=100),
    )
    inj_dir = run_experiment(
        seed=42,
        repetitions=1,
        max_seed_sets=2,
        run_id="dry-injected",
        history_dir=history_dir,
        settings=inj_settings,
        client_factory=lambda sid: FakePatientModel(seed=42, session_salt=sid),
    )
    inj_report = process_run(
        run_dir=inj_dir,
        history_dir=history_dir,
        figures_dir=figures_dir,
        settings=inj_settings,
    )
    assert inj_report["stage"] == "complete"
    assert (
        figures_dir / model / "dry-injected" / "persistence_and_activation.png"
    ).is_file()

    # Provenance persisted in turns.jsonl for injected TICKs, absent from prompt JSON.
    turns = [
        json.loads(line)
        for line in (inj_dir / "turns.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    injected_turns = [t for t in turns if t.get("injected") is True]
    assert len(injected_turns) > 0
    for rec in injected_turns:
        assert rec["cycle_kind"] == "TICK"
        assert rec["fragment_id"] is not None
        assert rec["fragment_category"] is not None
        assert rec["fragment_provenance"] is not None
        assert rec["fragment_id"] not in rec["message"]

    report_md = (inj_dir / "report.md").read_text(encoding="utf-8")
    assert "Stochastic TICK–TOCK behavioural metrics & persistence" in report_md
    assert "Paired post-injection persistence streak comparisons" in report_md

    # 2) Matched TICK-TOCK baseline with injection disabled (--no-injection).
    base_dir = run_experiment(
        seed=42,
        repetitions=1,
        max_seed_sets=2,
        injection_enabled=False,
        run_id="dry-baseline",
        history_dir=history_dir,
        settings=inj_settings,
        client_factory=lambda sid: FakePatientModel(seed=42, session_salt=sid),
    )
    base_turns = [
        json.loads(line)
        for line in (base_dir / "turns.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(not t.get("injected") for t in base_turns)
    base_report = process_run(
        run_dir=base_dir,
        history_dir=history_dir,
        figures_dir=figures_dir,
        settings=inj_settings,
    )
    assert base_report["stage"] == "complete"
