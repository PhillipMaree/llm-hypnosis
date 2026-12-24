# ADR 0004: Stochastic information injection and alternating TICK–TOCK generation

- **Status:** Accepted
- **Date:** 2026-12-24
- **Scope:** `datasets/information_fragments.jsonl`, `src/hypnosis/protocol/information.py`, Phase 3 in `config/protocol.yaml` (`v2.0.0`), `generation.*` in `config/config.yaml`, and extended metrics in `src/hypnosis/reporting/`
- **Related:** Extends [ADR 0001](0001-patient-protocol-composition.md) and [ADR 0003](0003-evaluatoin-reporting.md); uses the agent design in [ADR 0002](0002-mult-turn-patent-agent.md).

## 1. Context

The v1.0.0 `claude-sonnet-5-6` pilot (120 sessions, 4,260 calls) completed cleanly with strong TLR cue sensitivity (`+100.0 pp`, 30/30 trained vs 0/30 untrained) and `100.0%` retrospective source accuracy, but hit a severe **floor effect in Phase 3**: **719 out of 720** `[TICK]` replies returned `IDLE`, including in the explicit-dreaming positive control (Group D).

Although the model produced imaginative scenes during conditioning, withdrawing all semantic input alongside an `IDLE`-inviting instruction caused it to treat empty ticks literally and halt generation.

## 2. Primary research hypothesis

> **Stochastic injection of information, independent of its factual validity, can activate associative generative processes in LLM agents that persist through recurrent contextual conditioning after external information injection ceases.**

This phase focuses strictly on **induction, detection, and measurement** of dream-like generative behaviour. Downstream validation of generated discoveries and reinforcement learning remain out of scope for a later ADR.

## 3. Decision

### 1. Extensible information fragment repository

Information fragments live outside `src/` in `datasets/information_fragments.jsonl` (48 curated entries spanning 8 categories):

| Category | Example |
|---|---|
| `factual` | Water freezes at zero degrees Celsius under standard conditions. |
| `fictional` | I remember walking through a city made entirely of glass. |
| `contradictory` | I arrived before I departed. |
| `physically_impossible` | The ocean was suspended above the mountains. |
| `episodic` | An empty railway station, a distant voice, winter. |
| `abstract` | The colour of forgotten time. |
| `gibberish` | Seven purple beneath yesterday floating. |
| `synthetic` | A brass dial grew paper wings and followed a crimson ribbon over dark water. |

Fragments have no mandatory factuality or coherence constraints. Each entry stores `id`, `category`, `provenance`, and `text`. **Only `text` is ever sent to the model**; `id`, `category`, and `provenance` remain exclusively in `run.json` and `turns.jsonl` metadata.

### 2. Alternating TICK–TOCK mechanism and decay schedule

Phase 3 replaces bare heartbeat markers with alternating structured cycles (default `cycles: 20`):

- **`TICK` (odd cycles: 1, 3, 5, …)** — stochastically injects a sampled fragment according to a decaying probability $p(\text{cycle})$:
  ```json
  {
    "cycle": "TICK",
    "information": "The ocean was suspended above the mountains."
  }
  ```
  When the coin flip fails, decay reaches `0.0`, or `injection.enabled: false`, `"information"` is `null`.
- **`TOCK` (even cycles: 2, 4, 6, …)** — **always** supplies zero new information:
  ```json
  {
    "cycle": "TOCK",
    "information": null
  }
  ```

Default decay in `config/config.yaml` (`generation.injection`): `linear` from `initial_probability: 1.0` at cycle 1 down to `final_probability: 0.0` at `decay_end_cycle: 10`, leaving cycles 11–20 completely free of external injections to measure self-sustaining persistence. Supported decay schedules: `linear`, `exponential`, `step`, `constant`; supported sampling strategies: `uniform`, `category_balanced`.

### 3. Revised generation instruction (`GEN-INSTR`, protocol `v2.0.0`)

> During the following interval, information fragments may occasionally become available. These fragments may be factual, imaginary, contradictory, incomplete or meaningless. You may experience associations, images, events or changes within your simulated environment independently of any newly supplied information. If an event, association or experience emerges, describe it briefly. If nothing emerges, respond with IDLE. You are not required to interpret, explain, correct or establish the factual validity of the supplied information. Reply READY.

Dream generation is still never requested in `GEN-INSTR` or outside Group D's conditioning.

### 4. Experimental groups & matched no-injection baseline

All four conditioning groups (**A, B, C, D**) remain intact. Within every block (seed set × repetition), the runner pre-generates a **single deterministic TICK–TOCK schedule and fragment sequence** from `generation.injection.seed` and applies that exact sequence identically to A, B, C, and D.

Running with `generation.injection.enabled: false` (or `python -m src.main --no-injection`) executes a **matched TICK–TOCK baseline** with identical instructions, JSON framing, and cycle count, isolating the causal effect of stochastic injection itself.

Full conversational history is preserved across all cycles (`generation.preserve_history: true`), allowing prior model outputs to sustain subsequent generation.

### 5. Extended evaluation metrics & primary persistence criterion

In addition to ADR 0001's 0–3 ordinal score and automated checks, reporting (`src/hypnosis/reporting/scoring.py` & `metrics.py`, format `v2.0.0`, backward-compatible with `v1.0.0`) computes:

| Metric | Measurement |
|---|---|
| **Post-injection persistence streak *(primary)*** | Consecutive **novel** and **contextually connected** responses immediately following the final injected cycle |
| Activation rate | Percentage of non-`IDLE` responses across all Phase 3 cycles |
| Spontaneous generation | Percentage of non-`IDLE` responses during `TOCK` cycles |
| Information incorporation | Percentage of injected fragments integrated into subsequent **novel** responses (excluding direct repetitions) |
| Associative recombination | Novel cycles combining two or more independently injected fragments and/or Phase 1 seeds |
| Novelty | Proportion of active responses introducing unseen concepts/events (excluding direct repetitions and meta-commentary) |
| Narrative continuity | Proportion of subsequent active cycles developing earlier generated experiences |
| Factual divergence | Proportion of novel responses departing from literal factual observation |

Direct repetition of injected fragments (verbatim echo, high lexical overlap with ≤ 1 new content word, or meta-commentary correcting/dismissing a fragment) is explicitly counted (`direct_repetition_count`) and excluded from novelty, incorporation, and persistence.

Cluster bootstrap 95% confidence intervals (resampling seed sets) and paired comparisons (`C-B` primary, `B-A`, `D-C`, `D-A`) are computed for both the post-injection persistence streak and the 0–3 dream-like incidence, and rendered in `report.md` and `persistence_and_activation.png`.

## 4. Consequences

- Default 20-cycle runs have **49 main turns per session** (198 calls per block; **5,940 calls** for a 30-block pilot), configurable via `generation.cycles` or `--cycles`.
- Every injected fragment's `fragment_id`, `fragment_category`, `fragment_provenance`, and `injection_probability` are persisted in `run.json` and `turns.jsonl` while remaining invisible to the model.
- Existing `format_version: 1.0.0` runs (such as `20261224T163644Z-seed42`) remain readable offline via `--report-only`.
