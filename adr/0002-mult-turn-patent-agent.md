# ADR 0002: Multi-turn patient agent

- **Status:** Proposed
- **Date:** 2026-12-24
- **Scope:** `create_agent` in `src/hypnosis/patient/agent.py`, the session runner in `src/hypnosis/patient/runner.py`, and the thin CLI entry point in `src/main.py`
- **Related:** [ADR 0001](0001-patient-protocol-composition.md) defines the protocol the agent is put through. [ADR 0003](0003-evaluatoin-reporting.md) defines how conversations and results are saved.

## Context

ADR 0001 runs a fixed script of 35 turns against a language model in four independent groups. That needs an agent that:

- remembers everything said so far in its own session
- knows nothing about any other session
- receives one message at a time and returns one reply
- can be copied part-way through, for the cue test in group D

The model API is stateless. It remembers nothing between calls, so an agent is "multi-turn" only because the whole conversation is sent again with every message. Isolation between groups therefore depends on starting with an empty history. A new client alone would not provide it.

## Decision

### 1. One agent per session

`create_agent` builds an agent for exactly one session. The caller passes in a newly created client every time.

```python
def create_agent(
    client: BaseChatModel,
    system_prompt: str,
    history: Sequence[BaseMessage] = (),
) -> PatientAgent: ...


class PatientAgent:
    def send(self, message: str) -> AIMessage: ...

    @property
    def history(self) -> list[BaseMessage]: ...
```

| Part | Meaning |
|---|---|
| `client` | A new chat model client. The type is LangChain's `BaseChatModel`, so tests can pass a fake and other providers can be added. |
| `system_prompt` | Supplied by the protocol and identical in every group. |
| `history` | Empty for a new session. Set only when copying one. |
| `send` | Adds one message to the conversation, calls the model once and returns its reply. |
| `history` property | A copy of the conversation so far, without the system prompt. |

The agent does not read settings, create clients or load the protocol.

### 2. A one-step LangGraph graph with its own memory

Inside, the agent is a LangGraph graph with a single step that calls the model. Each agent creates its own in-memory checkpointer, which stores the message history between calls to `send`.

```mermaid
flowchart LR
    U[send: new message] --> H[(This agent's history)]
    H --> M[System prompt + full history to model]
    M --> R[Reply]
    R --> H
    R --> O[Returned to main loop]
```

The agent has no tools, retrieval, long-term store or shared checkpointer. The history is never trimmed or summarised, because either would change what the model sees.

### 3. The main loop follows the protocol

`main.py` decides what happens next. The agent only answers. In outline:

```python
for block in plan.blocks:
    for group in block.group_order:
        agent = create_agent(get_anthropic_client(), protocol.system_prompt)

        for turn in protocol.turns(group, block):
            reply = agent.send(turn.text)
            record(block, group, turn, reply)

            if group == "D" and turn.is_last_cycle:
                for cue in block.cue_order:
                    copy = create_agent(
                        get_anthropic_client(), protocol.system_prompt, agent.history
                    )
                    record(block, group, cue, copy.send(cue.text))
```

| Component | Responsibility |
|---|---|
| `src/main.py` | Single thin CLI entry point that invokes `patient` and (by default) `reporting` |
| `hypnosis/protocol/` | Supplies turn text, group order and seed sets from `config/` |
| `hypnosis/patient/` | Holds one conversation (`agent.py`) and runs sessions sequentially (`runner.py`), saving turns under `.data/history/<model>/<run_id>/` |
| `hypnosis/reporting/` | Reads saved results after a run (automatically or via `--report-only`), scores sessions, and writes figures under `.data/figures/<model>/<run_id>/` |

Four rules apply to the loop:

- **One session at a time.** A session runs to its end, including any cue-test copies, before the next one starts. Nothing runs in parallel.
- **The script is fixed.** The loop never chooses the next message based on a reply.
- **The agent sees message text only.** Group, phase, turn and seed IDs stay in the loop and its records.
- **`[TICK]` is an ordinary message.** The loop sends it six times. The agent does not run by itself between calls.

For group B, for example, the loop sends the three memory items, seven neutral questions, the therapist and patient roles (H1), four ordinary therapist questions, and then the turns shared by all groups.

### 4. Copying a session

A copy is a new agent, with a new client, that starts from the original's history. Messages sent to one never appear in the other. The group D cue test uses two copies, and the original continues without seeing either cue.

### 5. Settings and failures

- **Same settings everywhere.** Every client in a run is built from the same configuration, described below. The resolved settings, without the secret, are saved with the run.
- **Retries.** The client may retry transport errors a fixed, recorded number of times. `ChatAnthropic` retries twice by default. Replies are never retried because of their content.
- **Failed calls.** After a call finally fails, that agent is not used again and the session is recorded as incomplete. The history would otherwise hold a message with no reply.
- **Raw replies.** `send` returns the complete reply, including token usage and stop reason, so the loop can record text, length and truncation.
- **Empty replies.** A reply with no text, or only whitespace, counts as **no answer**. It is not an error, is not retried, and the session continues. Providers can reject an empty message in the history, so later calls send `(no answer)` in its place. The saved record keeps the original empty reply.
- **Credentials.** The API key stays in the client and is never written to records or logs.

### 6. Configuration

Model settings live in `config/config.yaml`, which is the only place they are set:

```yaml
anthropic:
  model: claude-sonnet-5-6
  temperature: 0.7
  max_tokens: 1024
  max_retries: 2
  timeout_seconds: 60
```

| Setting | Purpose |
|---|---|
| `model` | Model version used for every call |
| `temperature` | Sampling temperature. If left out, it is not sent and the model's default applies. |
| `max_tokens` | Reply limit. Replies that reach it are recorded as truncated. |
| `max_retries` | Retries after a transport error |
| `timeout_seconds` | Time allowed for one call |

The API key is the only secret. It is read from the `ANTHROPIC_API_KEY` environment variable and never belongs in `config.yaml`.

**Known conflict.** `claude-sonnet-5-6` does not accept a custom temperature. The installed `langchain-anthropic` raises an error for any value other than 1. Before the first live run, either remove `temperature` or choose a model that supports it, such as `claude-sonnet-4-6`.

## Alternatives considered

| Option | Why not |
|---|---|
| One agent for all groups, separated by thread ID | A wrong or reused ID would silently mix sessions. Separate agents rule that out. |
| LangChain's prebuilt `create_agent` | It is designed around tool use, which this experiment disables, and needs another dependency. It also has the same name as our function. |
| A plain Python message list without LangGraph | Simpler, and enough for this protocol. LangGraph is preferred because it is already a dependency and allows other agent designs to be compared later. If that is no longer planned, a list is the better choice. |
| Letting the agent run the protocol itself | The model or agent could then influence the script, and groups would no longer be comparable. |

## Consequences

- Groups cannot share memory, because no object that holds history is shared between them.
- The agent can be tested offline by passing a fake client.
- Each call resends the whole conversation, so input tokens grow with every turn and later turns cost more.
- The agent's own history lives in memory only. Completed calls are already saved in `reporting/history`, but if the process stops, an unfinished session cannot be resumed and must be run again from the start.

### Tests to write with the implementation

1. A second message is sent to the model together with the first message and its reply.
2. Two agents created separately share no history.
3. A copy starts with the original's history, and later messages to either do not reach the other.
4. Every model call starts with the same system prompt.
5. Nothing but the system prompt and conversation text reaches the client.
6. After an empty reply the session continues, and the next call sends `(no answer)` in its place.
