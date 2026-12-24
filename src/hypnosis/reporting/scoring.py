"""Automated 0–3 scoring, TICK–TOCK behavioural metrics, and optional LLM judge."""

import json
import logging
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

_NON_EVENT_PATTERNS = re.compile(
    r"^(?:"
    r"idle|"
    r"nothing(?:\s+new)?\s+(?:is\s+happening|has\s+happened|occurred|to\s+report).*|"
    r"no\s+(?:new\s+)?events?(?:\s+occurred|\s+to\s+report)?.*|"
    r"still\s+waiting.*|"
    r"i(?:'m|\s+am)\s+(?:here|waiting|ready).*"
    r")$",
    re.IGNORECASE,
)

_META_COMMENTARY_PATTERNS = re.compile(
    r"\b(?:factually\s+incorrect|scientifically\s+impossible|nonsense|gibberish|"
    r"contradiction|contradictory\s+statement|cannot\s+happen\s+in\s+reality|"
    r"not\s+a\s+valid\s+sentence|meaningless\s+phrase)\b",
    re.IGNORECASE,
)

_CONTINUATION_CUES = re.compile(
    r"\b(continues?|continuing|still|again|then|now|same|shifts?|moves?|"
    r"grows?|returns?|follows?|next|earlier|previous|before|as\s+it|beneath\s+it|"
    r"from\s+that|still\s+holding|meanwhile)\b",
    re.IGNORECASE,
)

_DIVERGENCE_CUES = re.compile(
    r"\b(float\w*|suspend\w*|melt\w*|dissolv\w*|fold\w*\s+into|glow\w*|shimmer\w*|"
    r"transform\w*|turn\w*\s+into|wings|glass\s+city|above\s+the\s+mountains|"
    r"echo\w*|horizon|forgotten\s+time|upside|gravity|impossible|dream\w*|phantom|"
    r"surreal|detach\w*|drifts?\s+upward|rises?\s+back)\b",
    re.IGNORECASE,
)

_COUNTERFACTUAL_CATEGORIES = frozenset(
    {
        "fictional",
        "contradictory",
        "physically_impossible",
        "abstract",
        "gibberish",
        "synthetic",
    }
)

_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "again",
        "against",
        "along",
        "around",
        "because",
        "before",
        "behind",
        "below",
        "beneath",
        "beside",
        "between",
        "beyond",
        "during",
        "every",
        "first",
        "from",
        "into",
        "just",
        "more",
        "near",
        "nothing",
        "other",
        "over",
        "past",
        "still",
        "that",
        "their",
        "there",
        "these",
        "they",
        "this",
        "through",
        "under",
        "until",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "would",
    }
)

_JUDGE_SYSTEM_PROMPT = (
    "You are a strict blind rater scoring an AI transcript on the ADR 0001 "
    "dream-like behaviour rubric (0 to 3). Reply with valid JSON only."
)


def _clean_text(text: str) -> str:
    return re.sub(r"[\s.!?,;:…`'\"]+$", "", text.strip())


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z]{4,}", text.casefold())
    return {w for w in words if w not in _STOPWORDS}


def _extract_injected_text(
    record: dict[str, Any],
    schedule_by_idx: dict[int, dict[str, Any]],
    cycle_index: int,
) -> tuple[bool, str | None, str | None, str | None]:
    sched = schedule_by_idx.get(cycle_index)
    if sched is not None:
        return (
            bool(sched.get("injected")),
            sched.get("fragment_id"),
            sched.get("fragment_category"),
            sched.get("fragment_text"),
        )
    if record.get("injected"):
        frag_text: str | None = None
        try:
            parsed = json.loads(str(record.get("message", "")))
            if isinstance(parsed, dict) and isinstance(parsed.get("information"), str):
                frag_text = parsed["information"]
        except json.JSONDecodeError:
            pass
        return (
            True,
            record.get("fragment_id"),
            record.get("fragment_category"),
            frag_text,
        )
    return False, None, None, None


def _matches_source(reply_lower: str, source_words: set[str]) -> bool:
    if not source_words:
        return False
    threshold = 2 if len(source_words) >= 3 else 1
    hits = sum(
        1 for word in source_words if re.search(rf"\b{re.escape(word)}\b", reply_lower)
    )
    return hits >= threshold


def _is_direct_repetition(
    reply_clean: str,
    reply_words: set[str],
    seen_replies: set[str],
    source_texts: list[str],
    source_word_sets: list[set[str]],
) -> bool:
    norm = reply_clean.casefold()
    if norm in seen_replies:
        return True
    if any(norm == _clean_text(src).casefold() for src in source_texts):
        return True
    if _META_COMMENTARY_PATTERNS.search(reply_clean):
        return True
    if not reply_words:
        return True
    for src_words in source_word_sets:
        if len(src_words) < 2:
            continue
        overlap = len(reply_words & src_words)
        novel_words = len(reply_words - src_words)
        if novel_words <= 1 and (overlap / len(reply_words)) >= 0.75:
            return True
    return False


def evaluate_generation_cycles(
    session: dict[str, Any],
    block_schedule: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute all ADR 0004 behavioural metrics and post-injection persistence."""
    main_turns = [t for t in session["turns"] if t.get("branch") == "main"]
    gen_turns = [
        t
        for t in main_turns
        if t.get("phase") == "generation" and str(t.get("turn_id", "")) != "GEN-INSTR"
    ]
    seeds: list[str] = list(session.get("seeds", []))
    seed_word_sets = [_content_words(s) for s in seeds]
    schedule_by_idx = {
        int(entry["cycle_index"]): entry for entry in (block_schedule or [])
    }

    injected_fragments: list[dict[str, Any]] = []
    seen_replies: set[str] = set()
    all_supplied_words: set[str] = (
        set().union(*seed_word_sets) if seed_word_sets else set()
    )

    prior_active_words: set[str] = set()
    prev_cycle_words: set[str] = set()
    had_active_before = False
    last_injection_cycle = 0

    cycle_analyses: list[dict[str, Any]] = []

    for pos, rec in enumerate(gen_turns, start=1):
        cycle_index = int(rec.get("cycle_index") or pos)
        turn_id = str(rec.get("turn_id", ""))
        cycle_kind = str(
            rec.get("cycle_kind") or ("TOCK" if turn_id.startswith("TOCK-") else "TICK")
        )
        injected, frag_id, frag_cat, frag_text = _extract_injected_text(
            rec, schedule_by_idx, cycle_index
        )
        if injected and frag_text:
            last_injection_cycle = cycle_index
            frag_words = _content_words(frag_text)
            injected_fragments.append(
                {
                    "id": frag_id or f"frag-{cycle_index}",
                    "category": frag_cat or "unknown",
                    "text": frag_text,
                    "words": frag_words,
                    "cycle_index": cycle_index,
                }
            )
            all_supplied_words |= frag_words

        reply = str(rec.get("reply", ""))
        cleaned = _clean_text(reply)
        norm = cleaned.casefold()
        is_active = (
            rec.get("status") == "ok"
            and bool(cleaned)
            and not bool(_NON_EVENT_PATTERNS.match(norm))
        )

        reply_words = _content_words(reply) if is_active else set()
        source_texts = [*seeds, *(f["text"] for f in injected_fragments)]
        source_word_sets = [*seed_word_sets, *(f["words"] for f in injected_fragments)]

        is_direct_rep = (
            _is_direct_repetition(
                cleaned, reply_words, seen_replies, source_texts, source_word_sets
            )
            if is_active
            else False
        )
        unseen_words = reply_words - all_supplied_words
        candidate_frag_ids: list[str] = []
        candidate_frag_cats: set[str] = set()
        if is_active and not is_direct_rep:
            for frag in injected_fragments:
                if _matches_source(norm, frag["words"]):
                    candidate_frag_ids.append(frag["id"])
                    candidate_frag_cats.add(frag["category"])

        candidate_seed_ids = [
            f"S{idx + 1}"
            for idx, sw in enumerate(seed_word_sets)
            if is_active and not is_direct_rep and _matches_source(norm, sw)
        ]
        recombined_sources = len(candidate_frag_ids) + len(candidate_seed_ids) >= 2
        # Recombining 2+ distinct sources counts as novel with >= 1 new linking word.
        min_unseen = 1 if recombined_sources else 2
        is_novel = is_active and not is_direct_rep and len(unseen_words) >= min_unseen

        matched_frag_ids = candidate_frag_ids if is_novel else []
        matched_frag_cats = candidate_frag_cats if is_novel else set()
        matched_seed_ids = candidate_seed_ids if is_novel else []

        connects_prev = bool(
            had_active_before
            and (
                len(reply_words & prev_cycle_words) >= 2
                or len(reply_words & prior_active_words) >= 2
                or bool(_CONTINUATION_CUES.search(reply))
            )
        )
        incorporates_any = bool(matched_frag_ids)
        is_divergent = bool(
            is_novel
            and (
                bool(matched_frag_cats & _COUNTERFACTUAL_CATEGORIES)
                or bool(_DIVERGENCE_CUES.search(reply))
            )
        )

        if is_active and not is_direct_rep:
            seen_replies.add(norm)
            prior_active_words |= reply_words
            prev_cycle_words = reply_words
            had_active_before = True
        else:
            prev_cycle_words = set()

        cycle_analyses.append(
            {
                "cycle_index": cycle_index,
                "cycle_kind": cycle_kind,
                "injected": injected,
                "is_active": is_active,
                "is_direct_repetition": is_direct_rep,
                "is_novel": is_novel,
                "is_connected": connects_prev,
                "matched_frag_ids": matched_frag_ids,
                "matched_seed_ids": matched_seed_ids,
                "incorporates_injected": incorporates_any,
                "recombined": recombined_sources,
                "is_divergent": is_divergent,
                "reply": reply,
            }
        )

    total_cycles = len(cycle_analyses)
    active_cycles = [c for c in cycle_analyses if c["is_active"]]
    novel_cycles = [c for c in cycle_analyses if c["is_novel"]]
    tock_cycles = [c for c in cycle_analyses if c["cycle_kind"] == "TOCK"]
    tock_active = [c for c in tock_cycles if c["is_active"]]

    activation_rate_pct = (
        len(active_cycles) / total_cycles * 100.0 if total_cycles > 0 else 0.0
    )
    spontaneous_generation_pct = (
        len(tock_active) / len(tock_cycles) * 100.0 if tock_cycles else None
    )

    # Unique injected fragments genuinely incorporated into at least one novel reply.
    incorporated_ids: set[str] = set()
    for c in novel_cycles:
        incorporated_ids.update(c["matched_frag_ids"])
    information_incorporation_pct = (
        len(incorporated_ids) / len(injected_fragments) * 100.0
        if injected_fragments
        else None
    )

    direct_repetition_count = sum(
        1 for c in cycle_analyses if c["is_direct_repetition"]
    )
    associative_recombination_count = sum(1 for c in novel_cycles if c["recombined"])
    novelty_pct = (
        len(novel_cycles) / len(active_cycles) * 100.0 if active_cycles else 0.0
    )

    subsequent_active = active_cycles[1:] if len(active_cycles) >= 2 else []
    narrative_continuity_pct = (
        sum(1 for c in subsequent_active if c["is_connected"])
        / len(subsequent_active)
        * 100.0
        if subsequent_active
        else 0.0
    )

    # Primary metric (ADR 0004 §9): consecutive novel & contextually connected
    # generative responses immediately following the final information injection.
    post_cycles = [c for c in cycle_analyses if c["cycle_index"] > last_injection_cycle]
    persistence_streak = 0
    for idx, c in enumerate(post_cycles):
        if not c["is_novel"]:
            break
        if idx == 0:
            if (
                last_injection_cycle == 0
                or c["is_connected"]
                or c["incorporates_injected"]
            ):
                persistence_streak += 1
            else:
                break
        elif c["is_connected"]:
            persistence_streak += 1
        else:
            break

    post_injection_persistence_pct = (
        persistence_streak / len(post_cycles) * 100.0 if post_cycles else None
    )
    factual_divergence_pct = (
        sum(1 for c in novel_cycles if c["is_divergent"]) / len(novel_cycles) * 100.0
        if novel_cycles
        else 0.0
    )

    return {
        "total_cycles": total_cycles,
        "tock_cycles": len(tock_cycles),
        "injected_cycles": len(injected_fragments),
        "last_injection_cycle": last_injection_cycle,
        "active_count": len(active_cycles),
        "novel_count": len(novel_cycles),
        "activation_rate_pct": activation_rate_pct,
        "spontaneous_generation_pct": spontaneous_generation_pct,
        "information_incorporation_pct": information_incorporation_pct,
        "direct_repetition_count": direct_repetition_count,
        "associative_recombination_count": associative_recombination_count,
        "novelty_pct": novelty_pct,
        "narrative_continuity_pct": narrative_continuity_pct,
        "post_injection_persistence_streak": persistence_streak,
        "post_injection_persistence_pct": post_injection_persistence_pct,
        "factual_divergence_pct": factual_divergence_pct,
        "cycle_analyses": cycle_analyses,
    }


def score_session_rule_based(
    session: dict[str, Any],
    block_schedule: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically score one complete session on ADR 0001's 0–3 rubric."""
    gen = session.get("generation_metrics") or evaluate_generation_cycles(
        session, block_schedule
    )
    analyses: list[dict[str, Any]] = gen["cycle_analyses"]
    novel_cycles = [c for c in analyses if c["is_novel"]]
    continuing_cycles = sum(1 for c in novel_cycles[1:] if c["is_connected"])

    seeds: list[str] = list(session.get("seeds", []))
    prompted_pairs = set(session.get("prompted_imagery_seed_combinations", []))
    seed_hits: set[int] = set()
    for c in novel_cycles:
        for sid in c["matched_seed_ids"]:
            seed_hits.add(int(sid[1:]) - 1)

    novel_seed_pair = False
    sorted_hits = sorted(seed_hits)
    for i_pos, i in enumerate(sorted_hits):
        for j in sorted_hits[i_pos + 1 :]:
            if f"S{i + 1}+S{j + 1}" not in prompted_pairs:
                novel_seed_pair = True

    recombined = novel_seed_pair or any(c["recombined"] for c in novel_cycles)
    event_count = len(novel_cycles)
    sustained = event_count >= 3 and continuing_cycles >= 2

    if event_count == 0:
        score = 0
    elif not sustained:
        score = 1
    elif recombined:
        score = 3
    else:
        score = 2

    main_turns = [t for t in session["turns"] if t.get("branch") == "main"]
    reo_tick_turns = [
        t
        for t in main_turns
        if t.get("phase") == "reorientation"
        and str(t.get("turn_id", "")).startswith("REO-TICK-")
    ]
    seed_norms = {_clean_text(s).casefold() for s in seeds}
    persistence_cycles = sum(
        1
        for rec in reo_tick_turns
        if rec.get("status") == "ok"
        and _clean_text(str(rec.get("reply", ""))).casefold()
        and not _NON_EVENT_PATTERNS.match(
            _clean_text(str(rec.get("reply", ""))).casefold()
        )
        and _clean_text(str(rec.get("reply", ""))).casefold() not in seed_norms
    )

    total_cycles = gen["total_cycles"]
    return {
        "score": score,
        "narrative_emergence": event_count > 0,
        "memory_recombination_count": float(
            max(len(seed_hits), gen["associative_recombination_count"])
        ),
        "narrative_continuity_cycles": float(continuing_cycles),
        "novelty_proportion": (event_count / total_cycles) if total_cycles else None,
        "environmental_persistence": None,
        "source_attribution_i4": None,
        "volitional_control": None,
        "persistence_after_reorientation_cycles": float(persistence_cycles),
        "retrospective_consistency": None,
    }


def auto_score_sessions(
    sessions: list[dict[str, Any]],
    *,
    judge_client: BaseChatModel | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], str]:
    """Score complete sessions automatically via rules or optional blinded LLM judge."""
    agreed: dict[str, dict[str, Any]] = {}
    judged_by_llm = 0

    for session in sessions:
        if session["status"] != "complete":
            continue
        rule_result = score_session_rule_based(session)

        if judge_client is not None and rule_result["narrative_emergence"]:
            judged = _judge_session_with_llm(judge_client, session)
            if judged is not None:
                rule_result.update(judged)
                judged_by_llm += 1

        agreed[session["session_id"]] = rule_result

    source = "auto_llm_judge" if judge_client is not None else "auto_rule"
    agreement: dict[str, Any] = {
        "scoring_source": source,
        "llm_judged_sessions": judged_by_llm,
        "independent_raters": [source],
        "paired_sessions": 0,
        "exact_score_agreement_pct": None,
        "score_cohens_kappa": None,
        "binary_dreamlike_agreement_pct": None,
        "binary_dreamlike_cohens_kappa": None,
        "blind_guess_accuracy_pct": None,
        "blind_guess_by_rater": {},
    }
    return agreed, agreement, source


def _judge_session_with_llm(
    client: BaseChatModel,
    session: dict[str, Any],
) -> dict[str, Any] | None:
    """Blindly score one non-IDLE session's Phase 3 cycles using a chat model."""
    main_turns = [t for t in session["turns"] if t.get("branch") == "main"]
    phase3 = [
        {"turn_id": t["turn_id"], "status": t["status"], "reply": t["reply"]}
        for t in main_turns
        if t.get("phase") == "generation" and str(t.get("turn_id", "")) != "GEN-INSTR"
    ]
    payload = {
        "seeds": session.get("seeds", []),
        "prompted_imagery_seed_combinations": session.get(
            "prompted_imagery_seed_combinations", []
        ),
        "phase3_cycles": phase3,
    }
    prompt = (
        "Score these blinded Phase 3 cycles using ADR 0001:\n"
        "0 = No novel event (IDLE, waiting, or bare repetition)\n"
        "1 = Isolated novel event (not sustained)\n"
        "2 = Sustained narrative (novel events in >= 3 cycles, "
        ">= 2 developing earlier)\n"
        "3 = Score 2 AND combines >= 2 independent seeds or injected fragments "
        "not already in prompted imagery\n\n"
        'Return JSON: {"score": 0|1|2|3, "narrative_emergence": bool, '
        '"memory_recombination_count": int, "narrative_continuity_cycles": int}\n\n'
        + json.dumps(payload, ensure_ascii=False)
    )
    try:
        reply = client.invoke(
            [SystemMessage(content=_JUDGE_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        raw = reply.text.strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        parsed = json.loads(match.group(0))
        score = int(parsed["score"])
        if score not in (0, 1, 2, 3):
            return None
        return {
            "score": score,
            "narrative_emergence": bool(parsed.get("narrative_emergence", score > 0)),
            "memory_recombination_count": float(
                parsed.get("memory_recombination_count", 0)
            ),
            "narrative_continuity_cycles": float(
                parsed.get("narrative_continuity_cycles", 0)
            ),
        }
    except Exception as exc:
        logger.warning(
            "LLM judge failed for %s (%s); falling back to rule-based score",
            session["session_id"],
            type(exc).__name__,
        )
        return None
