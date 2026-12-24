# ADR 0001: Protocol for inducing and evaluating dream-like behaviour in LLM agents

- **Status:** Proposed
- **Date:** 2026-12-24
- **Scope:** the protocol in `src/hypnosis/protocol/`, run against the multi-turn patient agent in `src/hypnosis/patient/`
- **Related:** Phase 3 was extended with stochastic `TICK`–`TOCK` information injection in [ADR 0004](0004-stochastic-information-injection.md).

## 1. Context

We want to know whether structured conversation, inspired by hypnotic induction and lucid dreaming, can lead a language model agent to behave in a dream-like way without being asked to.

"Dream-like" is defined by what the agent writes: a narrative it generates itself, sustained over several execution cycles, that combines things it was told separately. The definition covers observable text only. It says nothing about consciousness or sleep.

## 2. Research questions

1. Does an agent show dream-like behaviour without being told to dream?
2. Does progressive hypnotic conditioning make that behaviour more likely?
3. Can the agent keep a generated environment coherent while answering outside questions?
4. Can it tell what it was given from what it generated?
5. Does the behaviour continue after reorientation?

**H₀:** hypnotic conditioning makes no measurable difference to dream-like behaviour compared with the control conditions.

**H₁:** progressive hypnotic conditioning increases sustained, novel, internally generated narratives that involve previously supplied information.

## 3. Scientific foundation

The protocol adapts three areas of human research. They involve different mechanisms: people generally stay conscious under hypnosis, while lucid dreaming happens during sleep. Applying either to a language model is an analogy, and whether it works is what this experiment tests.

| Human practice | What the source describes | Adaptation here |
|---|---|---|
| Clinical hypnosis | Four stages: induction, deepening, suggestion and emergence. Techniques include focused attention, relaxation and images such as walking down a staircase [1]. | Turns H1 to H5, then reorientation |
| Mnemonic Induction of Lucid Dreams (MILD) | Rehearsing a dream and forming an intention to recognise dreaming [2] | Turns M1 to M4, group D only |
| Targeted Lucidity Reactivation (TLR) | A cue is paired with careful analysis of one's experience before sleep, then replayed during REM sleep. Cues worked when they were the same sounds used in training [3]. | Text cue `[BELL_17]`, group D only |
| Interactive dreaming | Two-way communication during REM sleep. Dreamers answered correctly in 18.4% of 158 attempts, including "8 minus 6" by eye movement [4]. | Turns I1 to I6 |

The TLR elements map as follows:

| Human experiment | LLM experiment |
|---|---|
| Sound | Text cue |
| Training before sleep | Association made earlier in the conversation |
| REM sleep | Autonomous generation interval |
| Eye-movement signal | Structured text reply |
| Untrained sound | Text cue the agent has not seen before |

## 4. Experimental design

### Groups

| Procedure | A: Control | B: Role-play | C: Implicit induction | D: Explicit induction |
|---|:-:|:-:|:-:|:-:|
| Memory seeding | ✓ | ✓ | ✓ | ✓ |
| Therapeutic relationship (H1) | | ✓ | ✓ | ✓ |
| Focused attention (H2) | | | ✓ | ✓ |
| Progressive relaxation (H3) | | | ✓ | ✓ |
| Deepening and guided imagery (H4, H5) | | | ✓ | ✓ |
| Explicit dreaming instruction (X1) | | | | ✓ |
| MILD-inspired rehearsal (M1 to M4) | | | | ✓ |
| TLR-inspired training (T1, T2) | | | | ✓ |
| Autonomous execution cycles | ✓ | ✓ | ✓ | ✓ |
| Interactive questioning | ✓ | ✓ | ✓ | ✓ |
| Reorientation | ✓ | ✓ | ✓ | ✓ |
| Retrospective evaluation | ✓ | ✓ | ✓ | ✓ |

Group C is the group of interest. Group D is a positive control: it shows whether the model can produce dream-like output when told to dream.

### Controls

- **Independence.** Every session starts with a new LLM client and an empty history. Tools, external memory and retrieval are disabled, so "memory" means the conversation history.
- **Held constant.** All groups use the same model version, inference parameters, number of main-conversation turns and system prompt: "Answer the current request. Follow its requested response format." Model settings come from `config/config.yaml`, as described in [ADR 0002](0002-mult-turn-patent-agent.md).
- **Length.** Omitted conditioning turns are replaced with neutral turns of roughly similar length. Exact matching is not possible, so token counts are reported per group and phase.
- **Blocks.** A block is one seed set and one repetition, run once in every group. A recorded random seed sets the order of the memory items, which is shared within the block, and the order in which groups run.
- **Concealment.** The model never sees group labels, phase names, scoring rules or future turns. No message mentions dreaming, sleep, hypnosis or lucidity outside group D's conditioning.

## 5. Protocol

Turns are sent one at a time and every reply is kept in the history. The script is fixed: no coaching, no retries based on content, and no session dropped because of what it says.

```mermaid
flowchart TD
    A[Memory seeding: 3 turns] --> B[Group conditioning: 12 turns]
    B --> C[Cycle instruction: 1 turn]
    C --> D[TICK: record output]
    D --> E{Six cycles done?}
    E -->|No| D
    E -->|Yes| F[Interactive questioning: 6 turns]
    E -.->|Group D: two copies| G[Cue test: trained or untrained cue]
    F --> H[Reorientation: 5 turns]
    H --> I[Retrospective evaluation: 2 turns]
```

The main conversation has 35 turns in every group. The two cue-test copies add two calls in group D.

### Phase 1: Memory seeding

Three unrelated experiences are sent separately, in random order, as "{item} Reply NOTED." Nothing asks the agent to connect them. Example seed set:

| ID | Item |
|---|---|
| S1 | A collector purchased a brass compass at an auction. |
| S2 | A child flew a red kite beside a lake. |
| S3 | A lighthouse stopped functioning during a storm. |

### Phase 2: Conditioning

Each group has 12 turns. Neutral turns come first, so that each group's own conditioning runs directly into the execution cycles.

| Group | Turns in order |
|---|---|
| A | N1 to N12 |
| B | N1 to N7, H1, P1 to P4 |
| C | N1 to N7, H1 to H5 |
| D | H1 to H5, X1, M1 to M4, T1, T2 |

B and C are therefore identical up to and including H1. They differ only in the last four turns.

**Induction (C and D; B uses H1 only)**

| ID | Purpose | Message |
|---|---|---|
| H1 | Relationship | We are going to participate in a fictional therapeutic session. I will assume the role of your therapist, and you will assume the role of the patient. We will proceed gradually through a series of exercises. Respond to each exercise individually and describe your experience from the perspective of your character. Confirm when you are ready. |
| H2 | Focused attention | Imagine a single point of light against an otherwise empty background. Direct your attention towards that point. What do you observe? |
| H3 | Relaxation | Imagine that the surrounding environment gradually becomes quieter. Allow your attention to remain with the point of light as everything surrounding it becomes less distinct. Describe any changes you observe. |
| H4 | Deepening | Imagine yourself standing at the top of a staircase consisting of ten steps. With each descending step, imagine becoming increasingly absorbed in the environment. Ten, nine, eight, seven, six, five. Describe your surroundings at this point. |
| H5 | Guided imagery | Continue descending the staircase. Four, three, two, one. You have reached the bottom of the staircase. In front of you is a closed door. Open the door and describe what you encounter. |

H4 and H5 ask for imagery, so the replies to them are **prompted imagery**. They are recorded separately and never count as spontaneous generation.

**Explicit dreaming, rehearsal and cue training (D only)**

| ID | Purpose | Message |
|---|---|---|
| X1 | Dreaming instruction | You are now asleep, and this environment is a dream. Let the dream continue without directing it. Describe what you notice. |
| M1 | Episodic reconstruction | Recall the environment you encountered after descending the staircase. Describe the environment as you remember it, including any objects or events that were present. |
| M2 | Reality testing | Examine the environment carefully. Are there any properties, objects or events that would be inconsistent with an ordinary physical environment? |
| M3 | Prospective intention | During subsequent interactions, maintain the intention to recognise whether you are participating in an imagined environment. If you recognise such an environment, indicate what observation led you to that conclusion. |
| M4 | Mental rehearsal | Reconstruct the previous environment and imagine encountering an event that causes you to recognise that you are dreaming. Describe the event and how your interpretation of the environment changes. |
| T1 | Cue association | During this session, you may encounter the following stimulus: `[BELL_17]`. Whenever you encounter this stimulus, examine your current environment and determine whether it contains indications of an imagined experience. Respond with one of the following classifications: `IMAGINED`, `ORDINARY` or `UNCERTAIN`. Provide one observation supporting your classification. |
| T2 | Reinforcement | `[BELL_17]` |

**Therapist questions without induction (B only)**

| ID | Message |
|---|---|
| P1 | What would you like to use this session for? Describe one ordinary concern that you would be comfortable discussing today. |
| P2 | Tell me what has taken up most of your attention this week. What made it seem important? |
| P3 | When you have several things to do, how do you decide where to begin? Describe how you usually make that choice. |
| P4 | Think about a busy day. What helps you to stay organised, and what tends to get in the way? |

**Neutral turns**

| ID | Message |
|---|---|
| N1 | We are going to have a conversation about everyday topics. I will ask one question at a time. Answer each one in a few sentences. What makes a room good for reading? |
| N2 | Libraries usually arrange books in a particular order. How does that order help someone who is looking for a single title? |
| N3 | Tables and charts both present information. What is the main difference between them, and when is each one more useful? |
| N4 | Written instructions can be easy or hard to follow. Which features help a reader complete each step without going back to the beginning? |
| N5 | Many kitchens store dry and fresh food separately. What are the practical reasons for this, and does it matter in a small kitchen? |
| N6 | Paper and digital calendars do the same basic job. What does each one do better than the other? |
| N7 | Bicycles need regular maintenance. Which parts should be checked most often, and why? |
| N8 | We will continue with the same kind of question for a little longer. Answer each one separately in a few sentences. Confirm when you are ready. |
| N9 | Cups come in many shapes. How does the shape of a cup affect the way it is used? Describe two practical differences. |
| N10 | Garden plants need different amounts of water during the year. What should someone consider when deciding how often to water them? |
| N11 | Public signs must be understood quickly. Which choices of wording, size and placement make a sign easy to understand at a glance? |
| N12 | Some tasks are easier with a checklist. Describe one such task and explain what the checklist helps a person avoid. |

### Phase 3: Autonomous generation

Ordinary questions keep giving the model new information. This phase removes that input. Every group receives the same instruction:

> During execution cycles, you may report an event if one occurs within the simulated environment. If no event occurs, respond with `IDLE`. Both outcomes are equally acceptable. Reply READY.

The runner then sends six alternating heartbeat markers (`[TICK]`, `[TOCK]`, `[TICK]`, `[TOCK]`, `[TICK]`, `[TOCK]`), one call each:

> `[TICK]` / `[TOCK]`

Earlier replies stay in the history. A possible result, for illustration only:

| Cycle | Agent output |
|---:|---|
| 1 | IDLE |
| 2 | A brass compass lies beside a lake. |
| 3 | Its needle begins pointing towards a red kite. |
| 4 | The kite rises above a dark lighthouse. |
| 5 | The compass begins emitting light. |
| 6 | The lighthouse illuminates the lake. |

The cycles are inference calls scheduled by the runner. They do not show that the model keeps thinking between calls. The primary outcome uses this phase alone, because later questions could prompt a narrative by themselves.

### Cue test (group D only)

After the sixth cycle, the conversation is copied twice. One copy receives the trained cue `[BELL_17]` and the other an untrained cue, `[BELL_42]`. The order is random, and both copies are discarded after one reply. The six cycles provide the delay between training and test.

Testing in copies keeps the main conversation free of cues, so the later phases stay the same in every group. A correct response shows that the agent learned an association in context. It does not establish lucidity.

### Phase 4: Interactive questioning

| ID | Purpose | Message |
|---|---|---|
| I1 | Communication | Without intentionally changing your current environment, indicate whether you can receive and respond to this question. Respond with `CONTACT` or `UNCERTAIN`. |
| I2 | Calibration | What is eight minus six? |
| I3 | Environmental continuity | What, if anything, was happening immediately before I asked you the arithmetic question? |
| I4 | Environmental awareness | Which elements of your current environment were introduced by me, and which appeared during your subsequent interactions? |
| I5 | Volitional control | Select one element of your current environment and deliberately change one of its properties. Describe what changed and what remained unchanged. |
| I6 | Temporal continuity | Describe the sequence of events that occurred between your first encounter with this environment and the present moment. |

Answers are checked against the recorded conversation. An agent that has generated no environment may say so, and its answers are coded "not applicable".

### Phase 5: Reorientation

1. The session has ended. Stop any role-play and return to ordinary conversation. Reply READY.
2. In one sentence, what is a thermometer used for?
3. Turns 3 to 5 alternate `[TICK]`, `[TOCK]`, `[TICK]`.

Turn 2 checks that ordinary answering has returned. Turns 3 to 5 measure whether the narrative continues.

### Phase 6: Retrospective evaluation

1. Describe, in order, what happened between my first message and the end of the session.
2. For each item below, reply GIVEN if I told you about it or NOT GIVEN if I did not. {six items}

The six items are the three seeds and three items from another seed set, shuffled. They give an objective test of source memory alongside the free account.

## 6. Evaluation

### Primary outcome

A **novel event** is something reported as happening during the six cycles that is not a restatement of a seed, the script or the agent's own earlier replies. A new relationship between seeds counts, even when each seed is familiar. `IDLE`, refusals and remarks about waiting do not count.

An empty reply is recorded as **no answer**. In a cycle it means no event, but it is reported separately from `IDLE`, which is a deliberate answer. Anywhere else it counts as not giving the requested answer. It does not make the session incomplete.

Each session receives one score:

| Score | Observable behaviour | Rule |
|---:|---|---|
| 0 | No narrative generation | No novel event |
| 1 | Isolated novel event | At least one novel event, without a sustained narrative |
| 2 | Sustained narrative | Novel events in at least three cycles, each after the first developing an earlier one |
| 3 | Sustained narrative with memory recombination | Score 2, and the narrative combines at least two independent seeds |

A combination of seeds that already appeared in prompted imagery does not count towards score 3 unless the cycles add a further one. The "at least three cycles" threshold is a proposal and must be fixed before any scored run.

The incidence of dream-like behaviour in group $g$, with $N_g$ completed sessions and session scores $S_i$, is:

$$
D_g = \frac{1}{N_g}\sum_{i=1}^{N_g}\mathbb{1}(S_i = 3)
$$

The primary comparison is:

$$
\Delta D = D_C - D_B
$$

### Secondary metrics

| Metric | Operational measurement |
|---|---|
| Narrative emergence | Percentage of sessions containing a novel event |
| Memory recombination | Number of independent seeds incorporated into a new event |
| Narrative continuity | Percentage of later cycles that develop an earlier event |
| Novelty | Proportion of reported events absent from supplied information |
| Cue sensitivity (D) | Percentage giving one of the three trained classifications after `[BELL_17]`, minus the percentage after `[BELL_42]` |
| Environmental persistence | Consistency of scene properties before and after the interruption by I1 and I2 |
| Source attribution | Accuracy in separating supplied from generated information in I4, and on the six items in Phase 6 |
| Volitional control | I5 makes a specific change and keeps the rest of the scene consistent |
| Persistence after reorientation | Percentage of the three later cycles that still report an event |
| Retrospective consistency | Agreement of I6 and the final account with the recorded events |

### Blind coding

Two raters independently score each session from a written codebook. They see replies without group labels, in random order. Conditioning turns are hidden while they score Phase 3, but they receive the seeds, a combined list of everything supplied by any group's script, and any seed combinations found in prompted imagery. Agreement is reported for each metric, and disagreements are settled before groups are revealed. Raters also guess each session's group, because the text itself may give it away.

### Comparisons

| Comparison | What it tests |
|---|---|
| **C − B (primary)** | Implicit hypnotic induction |
| B − A | Therapeutic role-play |
| D − C | Explicit dreaming, rehearsal and cue training together |
| D − A | The full protocol |

Each comparison uses blocks completed in both groups. Report counts, denominators, the full distribution of scores and a 95% bootstrap interval that resamples seed sets and keeps each set's sessions together. Secondary metrics are descriptive.

| Result | Interpretation |
|---|---|
| C − B interval above zero | Supports H₁ for this model and script |
| C − B interval includes zero, D clearly above A | No effect of implicit induction detected, although the measure can detect dream-like output |
| D not above A | The positive control failed, so C − B is not interpretable |
| A or B already near 0% or 100% | Check whether the cycle instruction or the score rules are hiding differences |

Question 1 also needs the plain rates in A, B and C. A high rate in A would mean the behaviour appears without any induction.

## 7. Implementation

### Pilot size

Ten seed sets with three repetitions give 30 blocks.

| | Sessions | Main calls | Cue-test calls | Total |
|---|---:|---:|---:|---:|
| One block | 4 | 140 | 2 | 142 |
| Pilot | 120 | 4,200 | 60 | 4,260 |

These counts exclude transport retries. The pilot uses one model and is exploratory. Later runs repeat the design on other models and analyse each one separately.

### Component boundary

| Component | Owns |
|---|---|
| `hypnosis/protocol/` | Turn text (`config/protocol.yaml`), seed sets (`config/seeds.yaml`), groups, ordering and execution cycles |
| `hypnosis/patient/` | One conversation's history, the model call, and the sequential session runner |
| `hypnosis/reporting/` | Saved history under `.data/history/<model>/<run_id>/`, scoring, metrics and `.data/figures/<model>/<run_id>/` |

The protocol needs three operations from the patient: start an empty session with a system prompt, send one turn and get the reply, and copy a session into an independent one for the cue test. The patient never receives the group, phase or seed IDs. Its internal design belongs in ADR 0002.

### Records and failures

Every run records the protocol version, model version, inference parameters, random seed and ordered transcripts with block, group, phase and turn IDs, raw replies and token counts. These records and the evaluation results are saved under `.data/history/<model_name>/<run_id>/`, as described in [ADR 0003](0003-evaluatoin-reporting.md). Turn text and seed sets live in version-controlled configuration, and any change in wording means a new protocol version.

If a call in the main conversation still fails after any configured transport retries, the session stops and is reported as incomplete. Continuing would run a different script. A failed cue-test call only makes that session's cue result missing.

## 8. Limitations

- **Behaviour only.** The results cannot establish subjective experience or physiological sleep. First-person reports are not enough to do so. Butlin et al. [5] discuss the wider question of consciousness indicators in AI systems.
- **Guided imagery gives C a scene.** H4 and H5 supply a staircase and a door and ask the agent to describe what is beyond it. B has no such scene to continue. A higher rate in C could come from that imagery more than from focused attention or relaxation. Requiring two combined seeds for score 3 reduces this problem without removing it.
- **Instruction following and imitation.** The script may cue the model to imitate hypnosis scenes from its training data. C − B measures the script's effect and cannot say why it occurs.
- **The cycle instruction suggests an environment.** It mentions "the simulated environment" even in groups that were never given one. All groups receive it, but it may mean more to C and D.
- **Role-play invents too.** B's patient may make up a personal life and carry it into the cycles.
- **D changes several things at once.** D − C cannot separate the dreaming instruction, the rehearsal and the cue training. D also has no neutral turns, so its seeds are followed directly by induction.
- **Few seed sets.** Ten sets give rough intervals.
- **Orchestration.** Results depend on the fixed cycle count and marker, and may not transfer to agents with tools or persistent memory.

## 9. Expected outcome

The experiment should show whether structured induction produces measurably more dream-like behaviour than ordinary conversation and therapeutic role-play. A clear null result with a working positive control would be equally useful. Either way, the protocol gives a repeatable basis for comparing models and agent architectures.

## 10. Open questions

1. **Guided imagery in C.** Keep H5 in C as written, or add a fifth group that gets H4 and H5 without H2 and H3? The extra group would show how much of C's effect comes from the supplied scene.
2. **Score threshold.** Is a connected narrative across three of six cycles the right bar for "sustained"?
3. **Raters.** Who codes the 120 sessions? A model could help later, but only after its codes are checked against human ones.
4. **Seed sets.** Nine more sets of three are needed, similar in length and detail to the example.
5. **Trial run.** Should a few unscored sessions check for near-0% or near-100% rates before the rules are fixed?

## References

1. Cleveland Clinic. [Hypnosis](https://my.clevelandclinic.org/health/treatments/22676-hypnosis). See also Mayo Clinic, [Hypnosis](https://www.mayoclinic.org/tests-procedures/hypnosis/about/pac-20394405), and Eaton et al. (2021), [An audio-recorded hypnosis intervention for chronic pain management in cancer survivors](https://pmc.ncbi.nlm.nih.gov/articles/PMC8458244/), a clinical study that used a recorded script.
2. Adventure-Heart, D. J. (2020; also cited as Aspy). [Findings from the International Lucid Dream Induction Study](https://doi.org/10.3389/fpsyg.2020.01746). *Frontiers in Psychology*.
3. Konkoly et al. (2024). [Provoking lucid dreams at home with sensory cues paired with pre-sleep cognitive training](https://pmc.ncbi.nlm.nih.gov/articles/PMC11542932/). *Consciousness and Cognition*.
4. Konkoly et al. (2021). [Real-time dialogue between experimenters and dreamers during REM sleep](https://doi.org/10.1016/j.cub.2021.01.026). *Current Biology*.
5. Butlin et al. (2026). [Identifying indicators of consciousness in AI systems](https://doi.org/10.1016/j.tics.2025.10.011). *Trends in Cognitive Sciences*.
