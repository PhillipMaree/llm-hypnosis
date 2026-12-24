# ADR 0003: Evaluation and reporting

- **Status:** Proposed
- **Date:** 2026-12-24
- **Scope:** `src/reporting`, with its own `main.py`, `history` and `figures`
- **Related:** [ADR 0001](0001-patient-protocol-composition.md) defines the protocol and scoring rules. [ADR 0002](0002-mult-turn-patent-agent.md) defines the agent.

## Context

A pilot makes 4,260 model calls over 120 sessions, and people then score the sessions by hand. The results must survive a crash, be traceable to the exact message and reply, and be re-scored without calling the model again. Raters must not see which group a session belongs to.

The agent keeps its conversation in memory only, so something else has to save it.

## Decision

### 1. Running and reporting are separate programs

| Program | Does | Calls the model |
|---|---|:-:|
| `src/hypnosis/main.py` | Runs the experiment and writes `run.json` and `turns.jsonl` | Yes |
| `src/reporting/main.py` | Reads a saved run and writes the rating sheet, scores, metrics, report and figures | No |

The saved files are the only link between them. Neither program imports the other, so reports can be rebuilt without an API key and a reporting error cannot damage a run.

Conversation history and evaluation results are saved under `src/reporting/history`, with one folder per run. Figures are saved under `src/reporting/figures`, using the same run ID.

```text
src/reporting/
├── main.py                       reads history, writes results and figures
├── history/
│   └── <run_id>/
│       ├── run.json              settings and status
│       ├── turns.jsonl           every message and reply, in order
│       ├── rating/
│       │   ├── sheet.jsonl       what raters see, without groups
│       │   ├── key.csv           links rating IDs to sessions
│       │   └── ratings.csv       each rater's scores
│       ├── scores.csv            one agreed row per session
│       ├── metrics.json          group rates, comparisons and intervals
│       └── report.md             readable summary
└── figures/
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

Reporting takes a run ID, or uses the most recent run if none is given:

```bash
uv run python src/reporting/main.py <run_id>
```

People score the sessions part-way through, so the same command is run twice:

| When | What it produces |
|---|---|
| After the run, before rating | The rating sheet and key, and the figures that need no ratings. It states that ratings are still missing. |
| After `ratings.csv` is filled in | Scores, metrics, report and all figures |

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

C − B is marked as the primary comparison. Every figure states the number of sessions and the run ID.

### 6. Labelling

Runs that use a fake model are marked `"synthetic": true` in `run.json`, and the report and every figure say "Synthetic data". Pilot reports are labelled exploratory. Incomplete sessions are listed with their reasons and are excluded only from the comparisons that need them.

### 7. Responsibilities

| Component | Responsibility |
|---|---|
| `hypnosis/main.py` | Runs the sessions and saves each message and reply |
| `hypnosis/patient/protocol.py` | Supplies turn text, seed sets and ordering |
| `hypnosis/patient/agent.py` | Holds the live conversation in memory |
| `reporting/main.py` | Prepares the rating sheet, calculates results and draws figures |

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
