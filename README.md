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

Each session starts with a new client and an empty history, and belongs to one of four groups:

| Group | Conditioning | Purpose |
|---|---|---|
| A: Control | Neutral conversation | Baseline |
| B: Role-play | Therapist and patient, ordinary questions | Direct control for C |
| C: Implicit induction | Role-play with focused attention, relaxation and deepening | The group of interest |
| D: Explicit induction | C's induction, plus being told to dream | Positive control |

The model then receives a series of neutral `[TICK]` messages and may report an event or reply `IDLE`. The main comparison is how often C produces dream-like narratives compared with B.

## Repository layout

The repository is structured as two independent script trees under `src/`—one that runs model conversations (`src/hypnosis/`) and one that analyses saved outputs offline (`src/reporting/`). Neither imports the other; the only link between them is the per-run files written to `src/reporting/history/`.

```text
.
├── adr/                                        # Architecture decision records
│   ├── 0001-patient-protocol-composition.md    # Experimental protocol & scoring
│   ├── 0002-mult-turn-patent-agent.md          # Multi-turn patient agent & config
│   └── 0003-evaluatoin-reporting.md            # Saved history, rating & figures
├── src/
│   ├── __init__.py                             # Central console logging setup
│   ├── config.yaml                             # Model, experiment, reporting & log settings
│   ├── hypnosis/                               # Experiment runner (calls the model)
│   │   ├── __init__.py                         # Pydantic settings and Anthropic client factory
│   │   ├── main.py                             # Session loop and append-only transcript writer
│   │   └── patient/
│   │       ├── agent.py                        # Single-session multi-turn LangGraph agent
│   │       ├── protocol.py                     # Protocol loader, seeded planner & scheduler
│   │       ├── protocol.yaml                   # Versioned conditioning & investigation turns
│   │       └── seeds.yaml                      # Ten unrelated memory seed sets
│   └── reporting/                              # Offline analysis (never calls the model)
│       ├── main.py                             # CLI entry point & ReportingSetting loader
│       ├── metrics.py                          # Blinded rating pack, consensus & bootstrap stats
│       ├── figures.py                          # Matplotlib chart generators
│       ├── history/                            # Per-run transcripts and evaluation files
│       └── figures/                            # Generated charts, grouped by run ID
├── tests/                                      # Offline pytest suite and test-only fake models
├── .vscode/                                    # Launch configs and Ruff save settings
├── .python-version                             # Pinned Python version (3.13)
├── pyproject.toml                              # Dependencies, Ruff, ty and pytest config
└── uv.lock                                     # Locked dependency versions
```

### How the pieces fit together

- **`src/hypnosis/`** runs the experiment. `main.py` steps through blocks and groups one session at a time, creates a fresh Anthropic client (`__init__.py`) and single-session agent (`patient/agent.py`), sends each turn from `patient/protocol.py` (`protocol.yaml`, `seeds.yaml`), and flushes every message and reply to `src/reporting/history/<run_id>/turns.jsonl`.
- **`src/reporting/`** turns saved runs into results offline without an API key or importing `hypnosis`. Running `main.py` after an experiment generates a blinded rating sheet in `history/<run_id>/rating/` and `figures/<run_id>/context_length.png`; running it again once `rating/ratings.csv` is filled in computes scores, metrics, `report.md`, and all four charts under `figures/<run_id>/`.
- **`src/config.yaml`** is the single place for shared model, experiment, and reporting settings loaded via Pydantic Settings. Credentials stay in environment variables.
- **`tests/`** holds all pytest tests and test-only chat model doubles (`tests/fakes.py`), keeping production code free of fake models.
- **`adr/`** documents the design decisions behind each area:
  - [ADR 0001: Protocol](adr/0001-patient-protocol-composition.md)
  - [ADR 0002: Multi-turn agent](adr/0002-mult-turn-patent-agent.md)
  - [ADR 0003: Evaluation and reporting](adr/0003-evaluatoin-reporting.md)
- **Root and editor config** pins Python 3.13 (`.python-version`), manages dependencies plus Ruff, `ty`, and pytest (`pyproject.toml`, `uv.lock`), and provides VS Code debug launchers and format-on-save rules (`.vscode/`).

## Configuration

All experiment, model, and reporting parameters are defined in Pydantic Settings (`src/hypnosis/__init__.py` and `src/reporting/main.py`) and read from `src/config.yaml`. Any setting can also be overridden with an environment variable using `SECTION_FIELD` (for example `EXPERIMENT_SEED=7`).

| Setting (`src/config.yaml`) | Env override | Default | Description |
|---|---|---|---|
| `anthropic.model` | `ANTHROPIC_MODEL` | *(required)* | Model version used for every call (e.g. `claude-sonnet-5-6`) |
| *(env only)* | `ANTHROPIC_API_KEY` | `null` | API key for live Anthropic runs; never put in `config.yaml` |
| `anthropic.temperature` | `ANTHROPIC_TEMPERATURE` | `null` | Optional sampling temperature (`0.0`–`1.0`); omitted when unset (`claude-sonnet-5-6` rejects custom values) |
| `anthropic.max_tokens` | `ANTHROPIC_MAX_TOKENS` | `1024` | Maximum output tokens per call |
| `anthropic.max_retries` | `ANTHROPIC_MAX_RETRIES` | `2` | Transport retry limit per call |
| `anthropic.timeout_seconds` | `ANTHROPIC_TIMEOUT_SECONDS` | `60.0` | Per-call timeout in seconds |
| `experiment.seed` | `EXPERIMENT_SEED` | `42` | Random seed controlling block, group, memory-seed, and cue ordering |
| `experiment.repetitions` | `EXPERIMENT_REPETITIONS` | `3` | Number of repetitions run per memory seed set |
| `experiment.max_seed_sets` | `EXPERIMENT_MAX_SEED_SETS` | `null` | Optional cap on how many seed sets to run; omitted/`null` runs all 10 sets |
| `reporting.bootstrap_samples` | `REPORTING_BOOTSTRAP_SAMPLES` | `2000` | Number of seeded cluster bootstrap samples for 95% confidence intervals |
| `reporting.bootstrap_seed` | `REPORTING_BOOTSTRAP_SEED` | `null` | Optional bootstrap seed override; omitted/`null` uses the run’s seed |
| `logging.level` | `LOGGING_LEVEL` | `INFO` | Console log verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) configured once in `src/__init__.py` |

## Setup

You need Python 3.13 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
export ANTHROPIC_API_KEY=your-key
```

## Run

```bash
PYTHONPATH=.:src uv run python -m hypnosis.main --plan-only   # inspect counts (0 API calls)
PYTHONPATH=.:src uv run python -m hypnosis.main               # run the configured experiment
PYTHONPATH=.:src uv run python -m reporting.main [run_id]     # prepare rating sheet / build report & figures
```

In VS Code, use the launch entries **Hypnosis: Run experiment** and **Reporting: Generate figures**.

Both scripts emit timestamped console progress logs to `stderr` (block, session, call counter, token usage, and reporting stages). Set `logging.level: DEBUG` in `src/config.yaml` or `LOGGING_LEVEL=DEBUG` for agent/protocol loader details.

Default pilot call count (10 seed sets × 3 repetitions = 30 blocks): **120 sessions**, **4,200 main calls**, **60 Group D cue-test calls** = **4,260 calls** (142 calls for a single block with `experiment.max_seed_sets: 1` and `experiment.repetitions: 1`).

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
