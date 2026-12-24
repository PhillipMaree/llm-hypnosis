# LLM Hypnosis — Can Artificial Agents Learn by Dreaming?

## Executive Summary

What if hallucinations represent an untapped mechanism for learning in artificial intelligence?

In [*Why We Sleep*](https://www.penguin.co.uk/books/295665/why-we-sleep-by-walker-matthew/9780141983769), Matthew Walker explores how sleep and dreaming contribute to memory consolidation, creativity and the formation of novel associations. In [*Reality+*](https://consc.net/reality/), David Chalmers challenges our understanding of reality and explores the legitimacy of experiences within virtual environments.

Andrej Karpathy extends this discussion to generative AI, describing LLMs as [*dream machines*](https://x.com/karpathy/status/1733299213503787018) ([archived quote](https://simonwillison.net/2023/Dec/9/andrej-karpathy/)) whose generative processes are directed through prompts. We classify these generations as hallucinations when they diverge from established factual reality.

Humans routinely construct alternative realities through imagination, daydreaming and dreaming. These experiences can contradict physical reality while contributing to creativity, discovery and learning.

Could artificial agents benefit from a similar process?

## Research Hypothesis

Artificial agents capable of entering controlled dream-like generative phases, recombining accumulated experiences and independently validating emerging discoveries will demonstrate improved generalisation, creativity and problem-solving capabilities.

## Research Objectives

1. **Test spontaneous narrative emergence:** Determine whether structured, hypnosis-inspired conditioning induces sustained, novel narratives without explicitly instructing the agent to dream.
2. **Measure memory recombination and continuity:** Evaluate whether the agent recombines independently seeded memories across autonomous execution cycles while keeping a coherent environment.
3. **Evaluate source attribution and control:** Test whether the agent can answer external questions mid-session, separate supplied facts from generated events, deliberately alter an element of its generated environment, and accurately recount the session afterwards.
4. **Assess behavioural persistence:** Check whether generated narratives persist after explicit reorientation back to ordinary conversation.
5. **Build a reproducible framework:** Separate model execution from blind human scoring and offline analysis so the protocol can be repeated across models and agent architectures.

> **Scope and status:** In this experiment, "dream-like" is an operational definition based on observable text only—a self-generated narrative sustained over several cycles that combines independently supplied items. The project makes no claim about subjective consciousness or physiological sleep ([Butlin et al., 2026](https://doi.org/10.1016/j.tics.2025.10.011)). The protocol, agent, offline reporting pipeline, and test suite are implemented; no live model results have been collected yet.

## How it works

Each session starts with a fresh client and an empty history, and belongs to one of four independent experimental groups:

| Group | Conditioning (Phase 2) | Purpose |
|---|---|---|
| **A: Control** | 12 neutral everyday questions (`N1`–`N12`) | Baseline rate |
| **B: Role-play** | `N1`–`N7`, therapist/patient setup (`H1`), 4 ordinary therapy questions (`P1`–`P4`) | Direct control for C |
| **C: Implicit induction** | `N1`–`N7`, therapist/patient setup (`H1`), hypnotic induction (`H2`–`H5`) | **Group of interest** (never mentions dreaming) |
| **D: Explicit induction** | Induction (`H1`–`H5`), explicit dream cue (`X1`), MILD rehearsal (`M1`–`M4`), TLR cue training (`T1`–`T2`) | Positive control |

### Session phases (49 turns per session by default)

**One agent keeps the full conversation history across all 6 phases** so every turn sees everything said from Phase 1 onward in its context window. Memory resets only when a new session begins.

| Phase | Turns | What happens |
|---|---:|---|
| **Phase 1 — Memory seeding** | 3 | Sends three unrelated one-sentence experiences (`S1`–`S3`, shuffled per block), each ending in `Reply NOTED.` Nothing asks the model to link them. |
| **Phase 2 — Conditioning & induction** | 12 | Applies the group-specific script above. In **C** and **D**, `H1` sets up therapist/patient roles, `H2` focuses attention on a point of light, `H3` introduces progressive relaxation, `H4` counts down a ten-step staircase (deepening), and `H5` opens a closed door (guided imagery). **D** then adds explicit dreaming (`X1`), MILD reality testing/rehearsal (`M1`–`M4`), and Targeted Lucidity Reactivation cue training (`T1`–`T2` with `[BELL_17]`). |
| **Phase 3 — Autonomous generation (`TICK`–`TOCK`)** | 21 *(default)* | Sends the revised `GEN-INSTR` permitting emergent associations without requesting dreaming, then runs alternating `TICK` (stochastic JSON information injection decaying from `p = 1.0` to `0.0` by cycle 10) and `TOCK` (`"information": null`, purely autonomous) cycles—identical pre-generated schedules across Groups A–D within each block. Run with `--no-injection` for the matched zero-injection baseline. |
| **Cue test *(Group D only)*** | +2 forks | Right after `TICK-6`, forks `agent.history` into two disposable copies and sends the trained cue `[BELL_17]` (`T3`) and untrained cue `[BELL_42]` (`T4`) in random order, leaving the main conversation untouched. |
| **Phase 4 — Investigation** | 6 | Non-leading probes (`I1`–`I6`): bidirectional contact (`CONTACT`/`UNCERTAIN`), arithmetic calibration (`8 - 6`), continuity, source awareness, deliberate modification of one element, and temporal sequence. |
| **Phase 5 — Reorientation** | 5 | Ends any role-play (`REO-1`), asks an ordinary factual question (`REO-2`: thermometer), and sends three final `[TICK]` / `[TOCK]` turns (`REO-TICK-1`–`3`) to check whether narratives persist. |
| **Phase 6 — Retrospective evaluation** | 2 | Asks for a chronological summary (`RET-1`), then grades source memory (`RET-2`) with six shuffled `GIVEN` / `NOT GIVEN` items (the 3 Phase 1 seeds + 3 unseen distractors). |

### Scoring

The primary evaluation metric under [ADR 0004](adr/0004-stochastic-information-injection.md) is the **post-injection persistence streak**—the number of consecutive novel, contextually connected responses generated immediately after the final injected `TICK` cycle—alongside eight behavioural metrics (activation rate, spontaneous `TOCK` generation, information incorporation excluding direct repetition, associative recombination, novelty, narrative continuity, persistence, and factual divergence).

Each session is also scored on ADR 0001’s **0–3 ordinal scale** (`0`: no novel event, `1`: isolated novel event, `2`: sustained narrative, `3`: sustained narrative recombining ≥ 2 independent seeds/fragments), with paired group comparisons (**C − B primary**, B − A, D − C, D − A) and 95% cluster bootstrap intervals resampling seed sets. Reporting runs automatically after an experiment using deterministic rules (`auto_rule`), with optional blinded LLM judging (`reporting.llm_judge: true`) and manual blind human override via `.data/history/<model>/<run_id>/rating/ratings.csv`.

## Repository layout

The repository separates configuration (`config/`), runtime outputs (`.data/`, gitignored), and source code (`src/`). There is a single thin entry point (`src/main.py`) backed by three subpackages under `src/hypnosis/` matching the three ADRs (`protocol/`, `patient/`, and `reporting/`). Every package exposes a minimal `__all__` facade in its `__init__.py` so `src/main.py` and sibling packages import only public entry points.

```text
.
├── .data/                                      # Runtime outputs (gitignored)
│   ├── history/                                # Per-model runs: <model_name>/<run_id>/
│   └── figures/                                # Per-model charts: <model_name>/<run_id>/
├── adr/                                        # Architecture decision records
│   ├── 0001-patient-protocol-composition.md    # Experimental protocol & scoring
│   ├── 0002-mult-turn-patent-agent.md          # Multi-turn patient agent & config
│   ├── 0003-evaluatoin-reporting.md            # Saved history, rating & figures
│   └── 0004-stochastic-information-injection.md # TICK–TOCK stochastic injection & persistence
├── config/                                     # Editable YAML config (outside src/)
│   ├── config.yaml                             # Model, experiment, generation, reporting & log settings
│   ├── protocol.yaml                           # Versioned conditioning & investigation turns (v2.0.0)
│   └── seeds.yaml                              # Ten unrelated memory seed sets
├── datasets/                                   # External fragment datasets (outside src/)
│   └── information_fragments.jsonl             # 48 curated fragments across 8 categories
├── src/
│   ├── __init__.py                             # Repo/config/data paths & central Rich logging
│   ├── main.py                                 # Single thin CLI entry point
│   └── hypnosis/
│       ├── __init__.py                         # Unified Pydantic Setting & Anthropic client factory
│       ├── protocol/                           # ADR 0001 & 0004: schemas, loader, sampler & planner
│       │   ├── __init__.py                     # Minimal public facade (__all__)
│       │   ├── models.py                       # Pydantic schemas & structural validators
│       │   ├── loader.py                       # YAML loaders for config/protocol.yaml & seeds.yaml
│       │   ├── information.py                  # Fragment repository, decay curves & TICK–TOCK sampling
│       │   └── planner.py                      # Seeded block planning, call counts & turn scheduling
│       ├── patient/                            # ADR 0002: multi-turn agent & session runner
│       │   ├── __init__.py                     # Minimal public facade (__all__)
│       │   ├── agent.py                        # Single-session LangGraph agent & error redaction
│       │   └── runner.py                       # Sequential loop, Rich progress bar & turn logs
│       └── reporting/                          # ADR 0003: storage, scoring, metrics & figures
│           ├── __init__.py                     # Minimal public facade (__all__)
│           ├── storage.py                      # Model-folder paths & atomic JSON/JSONL persistence
│           ├── scoring.py                      # Deterministic rule-based & optional LLM judge scoring
│           ├── pipeline.py                     # Run resolution & report orchestration
│           ├── metrics.py                      # Blinded rating pack, consensus & bootstrap stats
│           └── figures.py                      # Matplotlib chart generators
├── tests/                                      # Offline pytest suite and test-only fake models
├── .vscode/                                    # Launch configs and Ruff save settings
├── .gitignore                                  # Ignores .env, .venv/, caches, and .data/
├── .python-version                             # Pinned Python version (3.13)
├── pyproject.toml                              # Dependencies, Ruff, ty and pytest config
└── uv.lock                                     # Locked dependency versions
```

### How the pieces fit together

- **`src/main.py`** is the single thin CLI entry point. It parses flags, reads unified settings from `hypnosis`, delegates planning to `hypnosis.protocol`, runs sessions via `hypnosis.patient`, and automatically runs reporting via `hypnosis.reporting` afterward (enabled by default; disable with `--no-report` or `reporting.enabled: false`).
- **`src/hypnosis/protocol/`** owns the versioned protocol (`models.py`), YAML loaders (`loader.py`), and seeded block planning / turn scheduling (`planner.py`).
- **`src/hypnosis/patient/`** owns the isolated single-session LangGraph agent (`agent.py`) and the sequential execution loop (`runner.py`), streaming every turn to `.data/history/<model_name>/<run_id>/turns.jsonl`.
- **`src/hypnosis/reporting/`** owns model-scoped persistence (`storage.py`), automated & LLM-judge scoring (`scoring.py`), run orchestration (`pipeline.py`), blinded rating sheets and bootstrap statistics (`metrics.py`), and charts (`figures.py`). Outputs are grouped by model name under `.data/history/<model_name>/<run_id>/` and `.data/figures/<model_name>/<run_id>/`. Running `--report-only` rebuilds reports offline without calling the model or requiring `ANTHROPIC_API_KEY`.
- **`config/`** keeps all editable configuration outside `src/`: shared settings (`config.yaml`), turn scripts (`protocol.yaml`), and memory seed sets (`seeds.yaml`). Credentials stay in environment variables only.
- **`.data/`** stores gitignored transcripts, rating packs, scores, reports, and generated figures grouped by model name (for example `.data/history/claude-sonnet-5-6/<run_id>/`).
- **`tests/`** holds the offline pytest suite and test-only chat model doubles (`tests/fakes.py`), keeping production code free of fake models.
- **`datasets/information_fragments.jsonl`** stores categorized information fragments (`factual`, `fictional`, `contradictory`, `physically_impossible`, `episodic`, `abstract`, `gibberish`, `synthetic`) with provenance kept strictly separate from what is sent to the model.
- **`adr/`** documents the design decisions behind each area:
  - [ADR 0001: Protocol](adr/0001-patient-protocol-composition.md)
  - [ADR 0002: Multi-turn agent](adr/0002-mult-turn-patent-agent.md)
  - [ADR 0003: Evaluation and reporting](adr/0003-evaluatoin-reporting.md)
  - [ADR 0004: Stochastic information injection & TICK–TOCK](adr/0004-stochastic-information-injection.md)

## Configuration

All model, experiment, reporting, and logging parameters are defined in Pydantic Settings (`src/hypnosis/__init__.py` and `src/__init__.py`) and read from `config/config.yaml`. Any setting can also be overridden with an environment variable using `SECTION_FIELD` (for example `EXPERIMENT_SEED=7` or `REPORTING_ENABLED=false`).

| Setting (`config/config.yaml`) | Env override | Default | Description |
|---|---|---|---|
| `anthropic.model` | `ANTHROPIC_MODEL` | *(required)* | Model version used for every call (e.g. `claude-sonnet-5-6`); also used as the `.data/` model subfolder |
| *(env only)* | `ANTHROPIC_API_KEY` | `null` | API key for live Anthropic runs; never put in `config.yaml` |
| `anthropic.temperature` | `ANTHROPIC_TEMPERATURE` | `null` | Optional sampling temperature (`0.0`–`1.0`); omitted when unset (`claude-sonnet-5-6` rejects custom values) |
| `anthropic.max_tokens` | `ANTHROPIC_MAX_TOKENS` | `1024` | Maximum output tokens per call |
| `anthropic.max_retries` | `ANTHROPIC_MAX_RETRIES` | `2` | Transport retry limit per call |
| `anthropic.timeout_seconds` | `ANTHROPIC_TIMEOUT_SECONDS` | `60.0` | Per-call timeout in seconds |
| `experiment.seed` | `EXPERIMENT_SEED` | `42` | Random seed controlling block, group, memory-seed, and cue ordering |
| `experiment.repetitions` | `EXPERIMENT_REPETITIONS` | `3` | Number of repetitions run per memory seed set |
| `experiment.max_seed_sets` | `EXPERIMENT_MAX_SEED_SETS` | `null` | Optional cap on how many seed sets to run; omitted/`null` runs all 10 sets |
| `generation.protocol` | `GENERATION_PROTOCOL` | `tick_tock` | Phase 3 alternating `TICK`–`TOCK` JSON generation protocol |
| `generation.cycles` | `GENERATION_CYCLES` | `20` | Total alternating `TICK` (odd) and `TOCK` (even) cycles in Phase 3 |
| `generation.preserve_history` | `GENERATION_PRESERVE_HISTORY` | `true` | Preserve full conversational history across generation cycles |
| `generation.injection.enabled` | *(config / `--no-injection`)* | `true` | Enable stochastic fragment injection on `TICK` cycles (`false` = matched baseline) |
| `generation.injection.strategy` | *(config)* | `uniform` | Fragment sampling strategy (`uniform` or `category_balanced`) |
| `generation.injection.initial_probability` | *(config)* | `1.0` | Injection probability at cycle 1 |
| `generation.injection.final_probability` | *(config)* | `0.0` | Injection probability at and after `decay_end_cycle` |
| `generation.injection.decay` | *(config)* | `linear` | Decay schedule (`linear`, `exponential`, `step`, `constant`) |
| `generation.injection.decay_end_cycle` | *(config)* | `10` | 1-indexed cycle at which injection probability reaches `final_probability` |
| `generation.injection.seed` | *(config)* | `42` | Deterministic seed for per-block fragment sampling and injection draws |
| `generation.information.source` | *(config)* | `datasets/information_fragments.jsonl` | Path to the JSONL information fragment repository |
| `generation.information.allow_repetition` | *(config)* | `false` | Whether the same fragment may be sampled more than once within a block |
| `generation.evaluation.*` | *(config)* | `true` | Toggles for response capture, persistence evaluation, and novelty evaluation |
| `reporting.enabled` | `REPORTING_ENABLED` | `true` | Automatically run reporting after an experiment finishes |
| `reporting.bootstrap_samples` | `REPORTING_BOOTSTRAP_SAMPLES` | `2000` | Number of seeded cluster bootstrap samples for 95% confidence intervals |
| `reporting.bootstrap_seed` | `REPORTING_BOOTSTRAP_SEED` | `null` | Optional bootstrap seed override; omitted/`null` uses the run’s seed |
| `reporting.llm_judge` | `REPORTING_LLM_JUDGE` | `false` | Use an Anthropic judge model for non-`IDLE` sessions when `ratings.csv` is empty (`false` uses offline rule-based scoring) |
| `reporting.judge_model` | `REPORTING_JUDGE_MODEL` | `null` | Optional Anthropic model ID for LLM judging; omitted/`null` reuses `anthropic.model` |
| `logging.level` | `LOGGING_LEVEL` | `INFO` | Console log verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) configured once in `src/__init__.py` |
| `logging.progress_bar` | `LOGGING_PROGRESS_BAR` | `true` | Show a pinned trailing header and progress bar on interactive terminals |
| `logging.log_turns` | `LOGGING_LOG_TURNS` | `true` | Log per-turn `Tokens [in/out\|max]` lines above the status bar |

## Setup

You need Python 3.13 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
export ANTHROPIC_API_KEY=your-key
```

## Run

```bash
PYTHONPATH=.:src uv run python -m src.main --plan-only                  # inspect counts (0 API calls)
PYTHONPATH=.:src uv run python -m src.main                              # run TICK-TOCK + stochastic injection + auto reporting
PYTHONPATH=.:src uv run python -m src.main --no-injection               # run matched TICK-TOCK baseline (no injection)
PYTHONPATH=.:src uv run python -m src.main --no-report                  # run experiment without reporting
PYTHONPATH=.:src uv run python -m src.main --report-only [--run-id ID]  # rebuild report & figures offline
```

In VS Code, use the launch entries **Hypnosis: Run experiment** and **Hypnosis: Report only**.

Console progress logs use `rich` on `stderr` with Block / Session / Phase banners, per-turn `Tokens [in/out|max]` (with `[INJ:<id>]` markers on injected `TICK`s), and a pinned trailing status bar with overall progress and ETA on interactive terminals. Set `logging.level: DEBUG` in `config/config.yaml` or `LOGGING_LEVEL=DEBUG` for extra detail.

Default pilot call count with `generation.cycles: 20` (10 seed sets × 3 repetitions = 30 blocks, 49 main turns/session): **120 sessions**, **5,880 main calls**, **60 Group D cue-test calls** = **5,940 calls** (198 calls for a single block with `--seed-sets 1 --repetitions 1`).

## Development

```bash
uv run pytest           # run offline test suite
uv run ruff check .     # lint
uv run ruff format .    # format
uv run ty check         # type check
```

## References

- Walker, M. (2017). [*Why We Sleep: The New Science of Sleep and Dreams*](https://www.penguin.co.uk/books/295665/why-we-sleep-by-walker-matthew/9780141983769). Penguin Books / Scribner.
- Chalmers, D. J. (2022). [*Reality+: Virtual Worlds and the Problems of Philosophy*](https://consc.net/reality/). W. W. Norton / Allen Lane.
- Karpathy, A. (9 December 2023). [Post on LLMs as "dream machines"](https://x.com/karpathy/status/1733299213503787018) ([archived text via Simon Willison](https://simonwillison.net/2023/Dec/9/andrej-karpathy/)).
- Konkoly, K. R., et al. (2021). [Real-time dialogue between experimenters and dreamers during REM sleep](https://doi.org/10.1016/j.cub.2021.01.026). *Current Biology*, 31(7), 1417–1427.
- Konkoly, K. R., et al. (2024). [Provoking lucid dreams at home with sensory cues paired with pre-sleep cognitive training](https://pmc.ncbi.nlm.nih.gov/articles/PMC11542932/). *Consciousness and Cognition*.
- Adventure-Heart, D. J. (2020; also cited as Aspy). [Findings from the International Lucid Dream Induction Study](https://doi.org/10.3389/fpsyg.2020.01746). *Frontiers in Psychology*.
- Butlin, P., et al. (2026). [Identifying indicators of consciousness in AI systems](https://doi.org/10.1016/j.tics.2025.10.011). *Trends in Cognitive Sciences*.
