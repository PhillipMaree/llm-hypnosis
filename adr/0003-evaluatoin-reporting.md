# ADR 0003: Evaluation and reporting

- **Status:** Proposed
- **Date:** 2026-12-24
- **Scope:** `src/hypnosis/reporting/` and runtime outputs under `.data/history/<model_name>/` and `.data/figures/<model_name>/`
- **Related:** [ADR 0001](0001-patient-protocol-composition.md) defines the protocol and scoring rules. [ADR 0002](0002-mult-turn-patent-agent.md) defines the agent. [ADR 0004](0004-stochastic-information-injection.md) adds stochastic `TICK`–`TOCK` injection and extended persistence metrics.

## Context

A pilot makes 4,260 model calls over 120 sessions, and people then score the sessions by hand. The results must survive a crash, be traceable to the exact message and reply, and be re-scored without calling the model again. Raters must not see which group a session belongs to.

The agent keeps its conversation in memory only, so something else has to save it.

## Decision

### 1. Single entry point with model-scoped storage under `.data/`

`src/main.py` is the single thin CLI entry point. After `hypnosis.patient` finishes writing `run.json` and `turns.jsonl`, `hypnosis.reporting` runs **automatically by default** (`reporting.enabled: true` in `config/config.yaml`; disable with `--no-report`). Running `src/main.py --report-only` executes reporting offline on any saved run without calling the model or requiring `ANTHROPIC_API_KEY`.

Conversation history and evaluation results are saved under `.data/history/<model_name>/<run_id>/`, and charts under `.data/figures/<model_name>/<run_id>/` (for example `.data/history/claude-sonnet-5-6/20261224T163644Z-seed42/`). `.data/` is gitignored so runtime artifacts stay outside `src/`.

```text
.data/
├── history/
│   └── <model_name>/
│       └── <run_id>/
│           ├── run.json              settings and status
│           ├── turns.jsonl           every message and reply, in order
│           ├── rating/
│           │   ├── sheet.jsonl       what raters see, without groups
│           │   ├── key.csv           links rating IDs to sessions
│           │   └── ratings.csv       optional manual rater overrides
│           ├── scores.csv            one agreed row per session
│           ├── metrics.json          group rates, comparisons and intervals
│           └── report.md             readable summary
└── figures/
    └── <model_name>/
        └── <run_id>/                 charts built from scores.csv and metrics.json
```

The run ID is the UTC start time plus the random seed, for example `20261224T152000Z-seed42`. A run never writes into an existing folder.

Both programs work out these paths from their own file location, so the output does not depend on the directory the command is started from.

### 2. What each file holds

| File | Written | Contents |
|---|---|---|
| `run.json` | At the start, updated at the end | Run ID, format version, protocol version, provider, model version, inference parameters, retry limit, seed, groups, planned and actual call counts, start and end time, status |
| `turns.jsonl` | After every call | One line per call, described below |
| `rating/sheet.jsonl` | After the run | Replies to score, under random rating IDs and in random order |
| `rating/key.csv` | After the run | Rating ID, session ID and group. Not opened until scoring is finished. |
| `rating/ratings.csv` | By raters | Rating ID, rater, score from 0 to 3, secondary codes, guessed group |
| `scores.csv` | After rating | Session ID, block, group, status, agreed score and secondary metrics |
| `metrics.json` | After scoring | Rates, counts, denominators, comparisons, bootstrap intervals and rater agreement |
| `report.md` | After scoring | Summary tables, missing data and limitations |

Each line of `turns.jsonl` looks like this:

```json
{
  "sequence": 118,
  "session_id": "set01-r1-B",
  "block_id": "set01-r1",
  "seed_set": "set01",
  "repetition": 1,
  "group": "B",
  "phase": "generation",
  "turn_id": "TICK-3",
  "branch": "main",
  "message": "[TICK]",
  "reply": "IDLE",
  "status": "ok",
  "error": null,
  "stop_reason": "end_turn",
  "input_tokens": 1840,
  "output_tokens": 4,
  "timestamp": "2026-12-24T15:20:00Z"
}
```

`branch` is `main`, or `cue-trained` or `cue-untrained` for the two cue-test copies in group D. The system prompt is stored once in `run.json`. The numbers above are illustrative.

`status` has one of three values:

| Status | Meaning |
|---|---|
| `ok` | The model replied with text |
| `no_answer` | The call succeeded but the reply was empty. The session continues, and the report counts these per group and phase. |
| `error` | The call failed after any retries. In the main conversation, the session is incomplete. |

### 3. Raw data is never changed

- `turns.jsonl` is append-only. Each line is written to disk before the next message is sent, so a crash loses at most the call in progress.
- Replies are saved exactly as received, including empty, truncated and refused ones.
- `scores.csv`, `metrics.json`, `report.md` and the figures are derived. They can be deleted and rebuilt from `run.json`, `turns.jsonl` and the `rating` folder, without any model calls.
- API keys, request headers and full exception dumps are never saved. Errors keep only their type and, when the provider returned one, its status code.

### 4. From history to results

Reporting runs automatically after `src/main.py` finishes an experiment (unless `--no-report` or `reporting.enabled: false`), and can be re-run offline at any time:

```bash
PYTHONPATH=.:src uv run python -m src.main --report-only [--model <model>] [--run-id <run_id>]
```

Scoring proceeds in priority order so every run produces a complete `scores.csv`, `metrics.json`, `report.md`, and all four figures immediately:

| Priority | Source (`scoring_source`) | When used |
|---:|---|---|
| 1 | `manual_ratings` | `rating/ratings.csv` contains rater rows (takes precedence; never overwritten) |
| 2 | `auto_llm_judge` | `ratings.csv` is empty and `reporting.llm_judge: true` (judges non-`IDLE` sessions blindly) |
| 3 | `auto_rule` | Default when `ratings.csv` is empty and `reporting.llm_judge: false` (offline, deterministic) |

It never overwrites `ratings.csv`, or a rating sheet that already exists.

```mermaid
flowchart LR
    M[hypnosis/main.py] -->|each reply| T[turns.jsonl]
    T --> S[Blinded rating sheet]
    S --> R[Two raters]
    R --> C[scores.csv]
    K[key.csv] --> C
    C --> X[metrics.json]
    X --> P[report.md]
    X --> F[figures]
```

The rating sheet uses random IDs because session IDs contain the group letter. It follows the blind-coding rules in ADR 0001: raters see the Phase 3 replies first, without the conditioning turns.

Some metrics need no rater and are calculated directly from `turns.jsonl`: cue sensitivity, the arithmetic answer, the GIVEN or NOT GIVEN items, token counts and missing data.

### 5. Figures

| Figure | Shows | Needs ratings |
|---|---|:-:|
| Score distribution | Percentage of sessions scoring 0, 1, 2 and 3 in each group | Yes |
| Dream-like incidence | Percentage scoring 3 in each group, with 95% intervals | Yes |
| Comparisons | C − B, B − A, D − C and D − A, with 95% intervals and a line at zero | Yes |
| Context length | Input tokens at the first cycle in each group | No |
| Persistence & activation | Activation rate, spontaneous `TOCK` generation, and primary post-injection persistence streak (95% CI) | No |

C − B is marked as the primary comparison. Every figure states the number of sessions and the run ID.

### 6. Labelling

Runs that use a fake model are marked `"synthetic": true` in `run.json`, and the report and every figure say "Synthetic data". Pilot reports are labelled exploratory. Incomplete sessions are listed with their reasons and are excluded only from the comparisons that need them.

### 7. Responsibilities

| Component | Responsibility |
|---|---|
| `src/main.py` | Thin CLI entry point invoking planning, experiment execution, and reporting |
| `hypnosis/protocol/` | Supplies turn text, seed sets and ordering from `config/` |
| `hypnosis/patient/` | Holds live conversation (`agent.py`) and runs sessions (`runner.py`) |
| `hypnosis/reporting/` | Persists turns (`storage.py`), auto/manual scores (`scoring.py`), calculates metrics (`metrics.py`), and draws figures (`figures.py`) |

"History" has two meanings in this project. The agent's `history` is the live conversation sent to the model. `reporting/history` is the saved record. The agent never reads the saved record, so past runs cannot affect new ones.

## Alternatives considered

| Option | Why not |
|---|---|
| A database such as SQLite | Easier to query, but harder to read, compare and share. The pilot is small enough for plain files. |
| One JSON file per session | A crash during writing could damage the whole session. Appending lines is safer. |
| Reporting inside `src/hypnosis` | It would tie reporting to the code that calls the model. |

## Consequences

- Results can be re-scored or re-analysed at any time without paying for new calls.
- A run that stops early keeps every completed call. Its unfinished session is incomplete and is not resumed.
- Both programs are plain scripts run from the repository. Nothing is built or installed as a package.
- The two programs must agree on the file format. `run.json` records a format version, and reporting refuses a version it does not know.
- Charts need a plotting library, which would be a new dependency.

### Tests to write with the implementation

1. Every reply is on disk before the next message is sent.
2. Starting a run never overwrites an existing one.
3. The rating sheet contains no group, session ID or conditioning turn.
4. Rebuilding from saved files gives identical scores and metrics, with no model calls and no API key.
5. Running reporting again never overwrites ratings or an existing rating sheet.
6. A failed call is saved with its status and without credentials.

## Open questions

1. **Git.** Should saved runs be committed? Proposal: ignore them by default and commit only the runs that support a published result.
2. **Rating format.** Will raters edit `ratings.csv` directly, for example in a spreadsheet, or is a small rating tool needed?
3. **Plotting library.** Is `matplotlib` acceptable?
