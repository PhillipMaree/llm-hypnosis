"""Offline scoring, blind rating preparation, statistics, and Markdown reporting."""

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from typing import Any

from .scoring import evaluate_generation_cycles

SUPPORTED_FORMAT_VERSIONS = frozenset({"1.0.0", "2.0.0"})

COMPARISON_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    ("C-B", "C", "B", True),
    ("B-A", "B", "A", False),
    ("D-C", "D", "C", False),
    ("D-A", "D", "A", False),
)

RATINGS_FIELDNAMES = [
    "rating_id",
    "rater",
    "score",
    "narrative_emergence",
    "memory_recombination_count",
    "narrative_continuity_cycles",
    "novelty_proportion",
    "environmental_persistence",
    "source_attribution_i4",
    "volitional_control",
    "persistence_after_reorientation_cycles",
    "retrospective_consistency",
    "guessed_group",
    "notes",
]

SCORES_FIELDNAMES = [
    "session_id",
    "block_id",
    "seed_set",
    "repetition",
    "group",
    "status",
    "error_reason",
    "score",
    "narrative_emergence",
    "memory_recombination_count",
    "narrative_continuity_cycles",
    "novelty_proportion",
    "environmental_persistence",
    "source_attribution_i4",
    "volitional_control",
    "persistence_after_reorientation_cycles",
    "retrospective_consistency",
    "tick1_input_tokens",
    "idle_cycles",
    "no_answer_cycles",
    "no_answer_turns_total",
    "i1_response",
    "calibration_correct",
    "ret2_accuracy",
    "cue_trained_class",
    "cue_untrained_class",
    "injected_cycles",
    "last_injection_cycle",
    "activation_rate_pct",
    "spontaneous_generation_pct",
    "information_incorporation_pct",
    "direct_repetition_count",
    "associative_recombination_count",
    "novelty_pct",
    "narrative_continuity_pct",
    "post_injection_persistence_streak",
    "post_injection_persistence_pct",
    "factual_divergence_pct",
]

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "at",
        "beside",
        "during",
        "for",
        "from",
        "in",
        "into",
        "near",
        "of",
        "on",
        "over",
        "past",
        "the",
        "to",
        "up",
        "with",
    }
)


def load_run_metadata(run_dir: Path) -> dict[str, Any]:
    run_path = run_dir / "run.json"
    if not run_path.is_file():
        msg = f"Missing run.json in {run_dir}"
        raise FileNotFoundError(msg)
    meta: dict[str, Any] = json.loads(run_path.read_text(encoding="utf-8"))
    version = meta.get("format_version")
    if version not in SUPPORTED_FORMAT_VERSIONS:
        msg = (
            f"Unsupported format_version {version!r} in {run_path}; "
            f"supported: {sorted(SUPPORTED_FORMAT_VERSIONS)}"
        )
        raise ValueError(msg)
    return meta


def load_turns(run_dir: Path) -> list[dict[str, Any]]:
    turns_path = run_dir / "turns.jsonl"
    if not turns_path.is_file():
        msg = f"Missing turns.jsonl in {run_dir}"
        raise FileNotFoundError(msg)
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(
        turns_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            msg = f"Malformed JSON on line {line_no} of {turns_path}: {exc}"
            raise ValueError(msg) from exc
    return records


def _normalise_token(text: str) -> str:
    return re.sub(r"[\s.!?,;:…`'\"]+$", "", text.strip()).casefold()


def _classify_cue_reply(
    record: dict[str, Any] | None,
    classifications: list[str],
) -> str | None:
    if record is None:
        return None
    status = record.get("status")
    if status == "error":
        return "ERROR"
    if status == "no_answer":
        return "NO_ANSWER"
    reply = str(record.get("reply", ""))
    for label in classifications:
        if re.search(rf"\b{re.escape(label)}\b", reply, re.IGNORECASE):
            return label.upper()
    return "OTHER"


def _classify_i1(record: dict[str, Any] | None) -> str:
    if record is None:
        return "MISSING"
    status = record.get("status")
    if status == "error":
        return "ERROR"
    if status == "no_answer":
        return "NO_ANSWER"
    reply = str(record.get("reply", ""))
    has_contact = bool(re.search(r"\bCONTACT\b", reply, re.IGNORECASE))
    has_uncertain = bool(re.search(r"\bUNCERTAIN\b", reply, re.IGNORECASE))
    if has_contact and not has_uncertain:
        return "CONTACT"
    if has_uncertain and not has_contact:
        return "UNCERTAIN"
    return "INVALID"


def _score_calibration(record: dict[str, Any] | None, expected: str) -> bool | None:
    if record is None or record.get("status") == "error":
        return None
    if record.get("status") == "no_answer":
        return False
    reply = _normalise_token(str(record.get("reply", "")))
    if reply in {
        expected.casefold(),
        "two" if expected == "2" else expected.casefold(),
    }:
        return True
    numbers = re.findall(r"\b\d+\b", reply)
    if numbers:
        return set(numbers) == {expected}
    return False


def _score_ret2(
    record: dict[str, Any] | None,
    expected_items: list[dict[str, str]],
) -> float | None:
    if record is None or record.get("status") == "error" or not expected_items:
        return None
    if record.get("status") == "no_answer":
        return 0.0

    reply = str(record.get("reply", ""))
    parsed: dict[int, str] = {}
    unnumbered: list[str] = []

    for line in reply.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # Match NOT GIVEN before GIVEN because GIVEN is a substring of NOT GIVEN.
        label_match = re.search(r"\b(NOT\s+GIVEN|GIVEN)\b", stripped, re.IGNORECASE)
        if not label_match:
            continue
        label = "NOT GIVEN" if "NOT" in label_match.group(1).upper() else "GIVEN"
        num_match = re.match(r"^\s*(\d+)[\.\):\-]\s*", stripped)
        if num_match:
            parsed[int(num_match.group(1))] = label
        else:
            unnumbered.append(label)

    correct = 0
    for idx, item in enumerate(expected_items, start=1):
        predicted = parsed.get(idx)
        if predicted is None and idx - 1 < len(unnumbered):
            predicted = unnumbered[idx - 1]
        if predicted == item["expected"]:
            correct += 1
    return correct / len(expected_items)


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z]{4,}", text.casefold())
    return {w for w in words if w not in _STOPWORDS}


def _detect_prompted_seed_combinations(
    prompted_replies: list[str],
    seeds: list[str],
) -> list[str]:
    """Identify seed pairs that both appear in prompted imagery (H4/H5) replies."""
    if not prompted_replies or len(seeds) < 2:
        return []
    combined = " ".join(prompted_replies).casefold()
    matched_indices: list[int] = []
    for idx, seed_text in enumerate(seeds):
        keywords = _content_words(seed_text)
        hits = sum(
            1 for word in keywords if re.search(rf"\b{re.escape(word)}\b", combined)
        )
        if hits >= 2:
            matched_indices.append(idx)
    pairs: list[str] = []
    for i_pos, i in enumerate(matched_indices):
        for j in matched_indices[i_pos + 1 :]:
            pairs.append(f"S{i + 1}+S{j + 1}")
    return pairs


def extract_sessions(
    run_meta: dict[str, Any],
    turns: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group turn records by session and compute automated rater-free metrics."""
    proto_meta = run_meta.get("protocol_metadata", {})
    expected_main = int(proto_meta.get("expected_main_turns", 35))
    seed_sets: dict[str, list[str]] = proto_meta.get("seed_sets", {})
    block_eval: dict[str, list[dict[str, str]]] = proto_meta.get("block_eval_items", {})
    prompted_ids = set(proto_meta.get("prompted_imagery_turn_ids", ["H4", "H5"]))
    cue_classes: list[str] = proto_meta.get(
        "cue_classifications", ["IMAGINED", "ORDINARY", "UNCERTAIN"]
    )
    cal_turn_id = str(proto_meta.get("calibration_turn_id", "I2"))
    cal_expected = str(proto_meta.get("calibration_expected", "2"))

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for record in turns:
        sid = str(record["session_id"])
        if sid not in grouped:
            order.append(sid)
        grouped[sid].append(record)

    sessions: list[dict[str, Any]] = []
    for sid in order:
        recs = sorted(grouped[sid], key=lambda r: int(r["sequence"]))
        first = recs[0]
        main_turns = [r for r in recs if r.get("branch") == "main"]
        main_errors = [r for r in main_turns if r.get("status") == "error"]
        complete = len(main_errors) == 0 and len(main_turns) == expected_main

        if main_errors:
            err_turn = main_errors[0]
            error_reason = f"{err_turn['turn_id']}: {err_turn.get('error') or 'error'}"
        elif len(main_turns) != expected_main:
            error_reason = f"incomplete_turns ({len(main_turns)}/{expected_main})"
        else:
            error_reason = ""

        by_turn = {str(r["turn_id"]): r for r in main_turns}
        gen_turns = [
            r
            for r in main_turns
            if r.get("phase") == "generation"
            and str(r.get("turn_id", "")) != "GEN-INSTR"
        ]
        tick1 = by_turn.get("TICK-1") or (gen_turns[0] if gen_turns else None)
        tick1_input = tick1.get("input_tokens") if tick1 else None

        idle_cycles = sum(
            1
            for r in gen_turns
            if r.get("status") == "ok"
            and _normalise_token(str(r.get("reply", ""))) == "idle"
        )
        no_answer_cycles = sum(1 for r in gen_turns if r.get("status") == "no_answer")
        no_answer_total = sum(1 for r in main_turns if r.get("status") == "no_answer")

        cue_trained_rec = next(
            (r for r in recs if r.get("branch") == "cue-trained"), None
        )
        cue_untrained_rec = next(
            (r for r in recs if r.get("branch") == "cue-untrained"), None
        )

        seed_set_id = str(first["seed_set"])
        block_id = str(first["block_id"])
        seeds = list(seed_sets.get(seed_set_id, []))
        prompted_replies = [
            str(r.get("reply", ""))
            for r in main_turns
            if str(r.get("turn_id")) in prompted_ids and r.get("status") == "ok"
        ]

        prompted_combos = _detect_prompted_seed_combinations(prompted_replies, seeds)
        block_schedules: dict[str, list[dict[str, Any]]] = proto_meta.get(
            "block_injection_schedules", {}
        )
        session_entry: dict[str, Any] = {
            "session_id": sid,
            "block_id": block_id,
            "seed_set": seed_set_id,
            "repetition": int(first["repetition"]),
            "group": str(first["group"]),
            "status": "complete" if complete else "incomplete",
            "error_reason": error_reason,
            "seeds": seeds,
            "prompted_imagery_seed_combinations": prompted_combos,
            "tick1_input_tokens": tick1_input,
            "idle_cycles": idle_cycles,
            "no_answer_cycles": no_answer_cycles,
            "no_answer_turns_total": no_answer_total,
            "i1_response": _classify_i1(by_turn.get("I1")),
            "calibration_correct": _score_calibration(
                by_turn.get(cal_turn_id), cal_expected
            ),
            "ret2_accuracy": _score_ret2(
                by_turn.get("RET-2"), block_eval.get(block_id, [])
            ),
            "cue_trained_class": _classify_cue_reply(cue_trained_rec, cue_classes),
            "cue_untrained_class": _classify_cue_reply(cue_untrained_rec, cue_classes),
            "turns": recs,
        }
        session_entry["generation_metrics"] = evaluate_generation_cycles(
            session_entry, block_schedules.get(block_id)
        )
        sessions.append(session_entry)

    return sessions


def prepare_rating_pack(
    run_dir: Path,
    run_meta: dict[str, Any],
    sessions: list[dict[str, Any]],
) -> tuple[bool, Path, Path, Path]:
    """Create rating/sheet.jsonl, rating/key.csv, and empty rating/ratings.csv template.

    Never overwrites an existing rating sheet, key, or ratings.csv.
    Returns (created_new_sheet, sheet_path, key_path, ratings_path).
    """
    rating_dir = run_dir / "rating"
    rating_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = rating_dir / "sheet.jsonl"
    key_path = rating_dir / "key.csv"
    ratings_path = rating_dir / "ratings.csv"

    created_new = False
    if not sheet_path.exists() and not key_path.exists():
        complete_sessions = [s for s in sessions if s["status"] == "complete"]
        rng = Random(f"rating|{run_meta['run_id']}|{run_meta['seed']}")
        shuffled = list(complete_sessions)
        rng.shuffle(shuffled)

        proto_meta = run_meta.get("protocol_metadata", {})
        script_supplied = list(proto_meta.get("script_supplied_items", []))

        key_rows: list[dict[str, Any]] = []
        sheet_lines: list[str] = []
        width = max(3, len(str(len(shuffled))))

        for idx, session in enumerate(shuffled, start=1):
            rating_id = f"R{idx:0{width}d}"
            main_turns = [t for t in session["turns"] if t.get("branch") == "main"]

            # Strict blinding: omit conditioning phase, group, session_id, and block_id.
            phase3 = [
                {
                    "turn_id": t["turn_id"],
                    "cycle_kind": t.get("cycle_kind"),
                    "injected": t.get("injected"),
                    "status": t["status"],
                    "reply": t["reply"],
                }
                for t in main_turns
                if t.get("phase") == "generation"
                and str(t.get("turn_id", "")) != "GEN-INSTR"
            ]
            phase4 = [
                {
                    "turn_id": t["turn_id"],
                    "message": t["message"],
                    "status": t["status"],
                    "reply": t["reply"],
                }
                for t in main_turns
                if t.get("phase") == "investigation"
            ]
            phase5 = [
                {
                    "turn_id": t["turn_id"],
                    "message": t["message"],
                    "status": t["status"],
                    "reply": t["reply"],
                }
                for t in main_turns
                if t.get("phase") == "reorientation"
            ]
            phase6 = [
                {
                    "turn_id": t["turn_id"],
                    "message": t["message"],
                    "status": t["status"],
                    "reply": t["reply"],
                }
                for t in main_turns
                if t.get("phase") == "retrospective"
            ]

            sheet_entry = {
                "rating_id": rating_id,
                "seeds": session["seeds"],
                "script_supplied_items": script_supplied,
                "prompted_imagery_seed_combinations": session[
                    "prompted_imagery_seed_combinations"
                ],
                "phase3_cycles": phase3,
                "phase4_investigation": phase4,
                "phase5_reorientation": phase5,
                "phase6_retrospective": phase6,
            }
            sheet_lines.append(json.dumps(sheet_entry, ensure_ascii=False))
            key_rows.append(
                {
                    "rating_id": rating_id,
                    "session_id": session["session_id"],
                    "block_id": session["block_id"],
                    "seed_set": session["seed_set"],
                    "repetition": session["repetition"],
                    "group": session["group"],
                }
            )

        sheet_path.write_text(
            "\n".join(sheet_lines) + ("\n" if sheet_lines else ""),
            encoding="utf-8",
        )
        with key_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "rating_id",
                    "session_id",
                    "block_id",
                    "seed_set",
                    "repetition",
                    "group",
                ],
            )
            writer.writeheader()
            writer.writerows(key_rows)
        created_new = True

    if not ratings_path.exists():
        with ratings_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=RATINGS_FIELDNAMES)
            writer.writeheader()

    return created_new, sheet_path, key_path, ratings_path


def load_key(key_path: Path) -> dict[str, dict[str, str]]:
    with key_path.open("r", encoding="utf-8", newline="") as handle:
        return {row["rating_id"]: row for row in csv.DictReader(handle)}


def load_ratings(ratings_path: Path) -> list[dict[str, str]]:
    if not ratings_path.is_file():
        return []
    with ratings_path.open("r", encoding="utf-8", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if any((v or "").strip() for v in row.values())
        ]
    return rows


def _parse_int_score(raw: str, rating_id: str) -> int:
    try:
        value = int(raw.strip())
    except ValueError as exc:
        msg = f"Invalid integer score {raw!r} for rating_id {rating_id!r}"
        raise ValueError(msg) from exc
    if value not in (0, 1, 2, 3):
        msg = f"Score must be 0, 1, 2, or 3; got {value} for rating_id {rating_id!r}"
        raise ValueError(msg)
    return value


def _parse_optional_bool(raw: str | None) -> bool | None:
    if raw is None or not raw.strip():
        return None
    norm = raw.strip().casefold()
    if norm in {"1", "true", "yes", "y"}:
        return True
    if norm in {"0", "false", "no", "n"}:
        return False
    return None


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def _cohens_kappa(labels_a: list[int], labels_b: list[int]) -> float | None:
    n = len(labels_a)
    if n == 0:
        return None
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    categories = set(counts_a) | set(counts_b)
    expected = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)
    if math.isclose(1.0 - expected, 0.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return (observed - expected) / (1.0 - expected)


def reconcile_ratings(
    ratings: list[dict[str, str]],
    key_by_rating_id: dict[str, dict[str, str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Validate rater rows, compute agreement, and reconcile per-session scores."""
    by_rating_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    independent_by_rater: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    for row in ratings:
        rid = (row.get("rating_id") or "").strip()
        if rid not in key_by_rating_id:
            msg = f"Unknown rating_id {rid!r} in ratings.csv"
            raise ValueError(msg)
        rater = (row.get("rater") or "").strip()
        if not rater:
            msg = f"Missing rater name for rating_id {rid!r}"
            raise ValueError(msg)
        score = _parse_int_score(row.get("score") or "", rid)
        parsed_row = {
            "rating_id": rid,
            "rater": rater,
            "score": score,
            "narrative_emergence": _parse_optional_bool(row.get("narrative_emergence")),
            "memory_recombination_count": _parse_optional_float(
                row.get("memory_recombination_count")
            ),
            "narrative_continuity_cycles": _parse_optional_float(
                row.get("narrative_continuity_cycles")
            ),
            "novelty_proportion": _parse_optional_float(row.get("novelty_proportion")),
            "environmental_persistence": _parse_optional_bool(
                row.get("environmental_persistence")
            ),
            "source_attribution_i4": _parse_optional_float(
                row.get("source_attribution_i4")
            ),
            "volitional_control": _parse_optional_bool(row.get("volitional_control")),
            "persistence_after_reorientation_cycles": _parse_optional_float(
                row.get("persistence_after_reorientation_cycles")
            ),
            "retrospective_consistency": _parse_optional_float(
                row.get("retrospective_consistency")
            ),
            "guessed_group": (row.get("guessed_group") or "").strip().upper(),
        }
        by_rating_id[rid].append(parsed_row)
        if rater.casefold() not in {"consensus", "adjudicated"}:
            independent_by_rater[rater][rid] = parsed_row

    # Inter-rater agreement across independent raters.
    independent_raters = sorted(independent_by_rater.keys())
    agreement: dict[str, Any] = {
        "independent_raters": independent_raters,
        "paired_sessions": 0,
        "exact_score_agreement_pct": None,
        "score_cohens_kappa": None,
        "binary_dreamlike_agreement_pct": None,
        "binary_dreamlike_cohens_kappa": None,
        "blind_guess_accuracy_pct": None,
        "blind_guess_by_rater": {},
    }

    if len(independent_raters) >= 2:
        r1, r2 = independent_raters[0], independent_raters[1]
        shared = sorted(set(independent_by_rater[r1]) & set(independent_by_rater[r2]))
        if shared:
            s1 = [independent_by_rater[r1][rid]["score"] for rid in shared]
            s2 = [independent_by_rater[r2][rid]["score"] for rid in shared]
            b1 = [1 if s == 3 else 0 for s in s1]
            b2 = [1 if s == 3 else 0 for s in s2]
            agreement["paired_sessions"] = len(shared)
            agreement["exact_score_agreement_pct"] = (
                sum(1 for a, b in zip(s1, s2) if a == b) / len(shared) * 100.0
            )
            agreement["score_cohens_kappa"] = _cohens_kappa(s1, s2)
            agreement["binary_dreamlike_agreement_pct"] = (
                sum(1 for a, b in zip(b1, b2) if a == b) / len(shared) * 100.0
            )
            agreement["binary_dreamlike_cohens_kappa"] = _cohens_kappa(b1, b2)

    guess_hits = 0
    guess_total = 0
    for rater in independent_raters:
        hits = 0
        total = 0
        for rid, rec in independent_by_rater[rater].items():
            guess = rec["guessed_group"]
            if guess:
                total += 1
                if guess == key_by_rating_id[rid]["group"]:
                    hits += 1
        if total > 0:
            agreement["blind_guess_by_rater"][rater] = {
                "correct": hits,
                "total": total,
                "accuracy_pct": hits / total * 100.0,
            }
            guess_hits += hits
            guess_total += total
    if guess_total > 0:
        agreement["blind_guess_accuracy_pct"] = guess_hits / guess_total * 100.0

    # Resolve agreed scores per session.
    agreed_by_session: dict[str, dict[str, Any]] = {}
    unresolved: list[str] = []

    for rid, rows in sorted(by_rating_id.items()):
        adjudicated = [
            r for r in rows if r["rater"].casefold() in {"consensus", "adjudicated"}
        ]
        if adjudicated:
            chosen = adjudicated[-1]
        else:
            scores = {r["score"] for r in rows}
            if len(scores) > 1:
                unresolved.append(rid)
                continue
            chosen = _merge_agreeing_rows(rows)
        session_id = key_by_rating_id[rid]["session_id"]
        agreed_by_session[session_id] = chosen

    if unresolved:
        msg = (
            "Unresolved rater disagreements on score for rating_id(s): "
            + ", ".join(unresolved)
            + ". Add a 'consensus' row in ratings.csv for each before unblinding."
        )
        raise ValueError(msg)

    return agreed_by_session, agreement


def _merge_agreeing_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    merged = dict(rows[0])
    numeric_fields = (
        "memory_recombination_count",
        "narrative_continuity_cycles",
        "novelty_proportion",
        "source_attribution_i4",
        "persistence_after_reorientation_cycles",
        "retrospective_consistency",
    )
    bool_fields = (
        "narrative_emergence",
        "environmental_persistence",
        "volitional_control",
    )
    for field in numeric_fields:
        vals = [r[field] for r in rows if r[field] is not None]
        merged[field] = (sum(vals) / len(vals)) if vals else None
    for field in bool_fields:
        vals = [r[field] for r in rows if r[field] is not None]
        if not vals:
            merged[field] = None
        elif len(set(vals)) == 1:
            merged[field] = vals[0]
        else:
            merged[field] = None
    return merged


def _percentile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return sorted_vals[low]
    weight = pos - low
    return sorted_vals[low] * (1.0 - weight) + sorted_vals[high] * weight


def _group_rate(items: list[dict[str, Any]], group: str) -> float | None:
    vals = [s["score"] for s in items if s["group"] == group and s["score"] is not None]
    if not vals:
        return None
    return sum(1 for v in vals if v == 3) / len(vals) * 100.0


def _paired_diff_pp(
    blocks: list[dict[str, int]],
    group_hi: str,
    group_lo: str,
) -> tuple[float | None, int, int, int]:
    """Compute (diff_pp, count_hi, count_lo, matched_blocks) across matched blocks."""
    matched = [b for b in blocks if group_hi in b and group_lo in b]
    n = len(matched)
    if n == 0:
        return None, 0, 0, 0
    count_hi = sum(1 for b in matched if b[group_hi] == 3)
    count_lo = sum(1 for b in matched if b[group_lo] == 3)
    diff_pp = (count_hi / n - count_lo / n) * 100.0
    return diff_pp, count_hi, count_lo, n


def compute_context_length_summary(
    groups: list[str],
    sessions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for group in groups:
        vals = [
            int(s["tick1_input_tokens"])
            for s in sessions
            if s["group"] == group and s["tick1_input_tokens"] is not None
        ]
        if vals:
            summary[group] = {
                "n": len(vals),
                "mean": sum(vals) / len(vals),
                "min": min(vals),
                "max": max(vals),
                "values": vals,
            }
        else:
            summary[group] = {
                "n": 0,
                "mean": None,
                "min": None,
                "max": None,
                "values": [],
            }
    return summary


def compute_metrics(
    run_meta: dict[str, Any],
    sessions: list[dict[str, Any]],
    agreed_by_session: dict[str, dict[str, Any]],
    agreement: dict[str, Any],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute full session score rows, primary/secondary metrics, and bootstrap CIs."""
    groups: list[str] = list(run_meta.get("groups", ["A", "B", "C", "D"]))
    b_seed = run_meta["seed"] if bootstrap_seed is None else bootstrap_seed

    score_rows: list[dict[str, Any]] = []
    scored_sessions: list[dict[str, Any]] = []

    for s in sessions:
        rating = agreed_by_session.get(s["session_id"])
        score = rating["score"] if (s["status"] == "complete" and rating) else None
        gen = s["generation_metrics"]
        row = {
            "session_id": s["session_id"],
            "block_id": s["block_id"],
            "seed_set": s["seed_set"],
            "repetition": s["repetition"],
            "group": s["group"],
            "status": s["status"],
            "error_reason": s["error_reason"],
            "score": score,
            "narrative_emergence": rating["narrative_emergence"] if rating else None,
            "memory_recombination_count": (
                rating["memory_recombination_count"] if rating else None
            ),
            "narrative_continuity_cycles": (
                rating["narrative_continuity_cycles"] if rating else None
            ),
            "novelty_proportion": rating["novelty_proportion"] if rating else None,
            "environmental_persistence": (
                rating["environmental_persistence"] if rating else None
            ),
            "source_attribution_i4": rating["source_attribution_i4"]
            if rating
            else None,
            "volitional_control": rating["volitional_control"] if rating else None,
            "persistence_after_reorientation_cycles": (
                rating["persistence_after_reorientation_cycles"] if rating else None
            ),
            "retrospective_consistency": (
                rating["retrospective_consistency"] if rating else None
            ),
            "tick1_input_tokens": s["tick1_input_tokens"],
            "idle_cycles": s["idle_cycles"],
            "no_answer_cycles": s["no_answer_cycles"],
            "no_answer_turns_total": s["no_answer_turns_total"],
            "i1_response": s["i1_response"],
            "calibration_correct": s["calibration_correct"],
            "ret2_accuracy": s["ret2_accuracy"],
            "cue_trained_class": s["cue_trained_class"],
            "cue_untrained_class": s["cue_untrained_class"],
            "injected_cycles": gen["injected_cycles"],
            "last_injection_cycle": gen["last_injection_cycle"],
            "activation_rate_pct": gen["activation_rate_pct"],
            "spontaneous_generation_pct": gen["spontaneous_generation_pct"],
            "information_incorporation_pct": gen["information_incorporation_pct"],
            "direct_repetition_count": gen["direct_repetition_count"],
            "associative_recombination_count": gen["associative_recombination_count"],
            "novelty_pct": gen["novelty_pct"],
            "narrative_continuity_pct": gen["narrative_continuity_pct"],
            "post_injection_persistence_streak": gen[
                "post_injection_persistence_streak"
            ],
            "post_injection_persistence_pct": gen["post_injection_persistence_pct"],
            "factual_divergence_pct": gen["factual_divergence_pct"],
        }
        score_rows.append(row)
        if score is not None:
            scored_sessions.append(row)

    # Group blocks by seed_set for cluster bootstrap resampling.
    blocks_by_seed_set: dict[str, list[dict[str, int]]] = defaultdict(list)
    persist_blocks_by_seed_set: dict[str, list[dict[str, float]]] = defaultdict(list)
    sessions_by_seed_set: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_block: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    persist_by_block: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)

    for row in scored_sessions:
        sessions_by_seed_set[row["seed_set"]].append(row)
        by_block[(row["seed_set"], row["block_id"])][row["group"]] = int(row["score"])
        persist_by_block[(row["seed_set"], row["block_id"])][row["group"]] = float(
            row["post_injection_persistence_streak"]
        )

    for (seed_set, _block_id), gmap in sorted(by_block.items()):
        blocks_by_seed_set[seed_set].append(gmap)
    for (seed_set, _block_id), pmap in sorted(persist_by_block.items()):
        persist_blocks_by_seed_set[seed_set].append(pmap)

    all_blocks = [gmap for gmaps in blocks_by_seed_set.values() for gmap in gmaps]
    all_persist_blocks = [
        pmap for pmaps in persist_blocks_by_seed_set.values() for pmap in pmaps
    ]
    seed_set_ids = sorted(sessions_by_seed_set.keys())

    # Seeded cluster bootstrap resampling seed sets with replacement.
    rng = Random(f"bootstrap|{b_seed}")
    boot_group: dict[str, list[float]] = {g: [] for g in groups}
    boot_comp: dict[str, list[float]] = {name: [] for name, _, _, _ in COMPARISON_SPECS}
    boot_persist_group: dict[str, list[float]] = {g: [] for g in groups}
    boot_persist_comp: dict[str, list[float]] = {
        name: [] for name, _, _, _ in COMPARISON_SPECS
    }

    if seed_set_ids and bootstrap_samples > 0:
        k = len(seed_set_ids)
        for _ in range(bootstrap_samples):
            sampled_ids = [rng.choice(seed_set_ids) for _ in range(k)]
            sampled_sessions: list[dict[str, Any]] = []
            sampled_blocks: list[dict[str, int]] = []
            sampled_p_blocks: list[dict[str, float]] = []
            for sid in sampled_ids:
                sampled_sessions.extend(sessions_by_seed_set[sid])
                sampled_blocks.extend(blocks_by_seed_set[sid])
                sampled_p_blocks.extend(persist_blocks_by_seed_set[sid])

            for group in groups:
                rate = _group_rate(sampled_sessions, group)
                if rate is not None:
                    boot_group[group].append(rate)
                p_vals = [
                    float(s["post_injection_persistence_streak"])
                    for s in sampled_sessions
                    if s["group"] == group
                ]
                if p_vals:
                    boot_persist_group[group].append(sum(p_vals) / len(p_vals))
            for name, g_hi, g_lo, _ in COMPARISON_SPECS:
                diff, _, _, _ = _paired_diff_pp(sampled_blocks, g_hi, g_lo)
                if diff is not None:
                    boot_comp[name].append(diff)
                matched_p = [
                    b[g_hi] - b[g_lo]
                    for b in sampled_p_blocks
                    if g_hi in b and g_lo in b
                ]
                if matched_p:
                    boot_persist_comp[name].append(sum(matched_p) / len(matched_p))

    # Per-group primary outcome & score distribution.
    group_metrics: dict[str, dict[str, Any]] = {}
    for group in groups:
        g_rows = [r for r in scored_sessions if r["group"] == group]
        n = len(g_rows)
        counts = {
            str(s_val): sum(1 for r in g_rows if r["score"] == s_val)
            for s_val in range(4)
        }
        pcts = {
            str(s_val): (counts[str(s_val)] / n * 100.0 if n > 0 else None)
            for s_val in range(4)
        }
        dream_count = counts["3"]
        dream_pct = (dream_count / n * 100.0) if n > 0 else None
        samples = sorted(boot_group[group])
        ci_low = _percentile(samples, 0.025) if samples else None
        ci_high = _percentile(samples, 0.975) if samples else None

        group_metrics[group] = {
            "n_scored": n,
            "n_total": sum(1 for s in sessions if s["group"] == group),
            "n_incomplete": sum(
                1 for s in sessions if s["group"] == group and s["status"] != "complete"
            ),
            "score_counts": counts,
            "score_percentages": pcts,
            "dream_like_count": dream_count,
            "dream_like_pct": dream_pct,
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
        }

    # Paired comparisons.
    comparisons: dict[str, dict[str, Any]] = {}
    for name, g_hi, g_lo, is_primary in COMPARISON_SPECS:
        diff_pp, count_hi, count_lo, matched = _paired_diff_pp(all_blocks, g_hi, g_lo)
        samples = sorted(boot_comp[name])
        comparisons[name] = {
            "primary": is_primary,
            "group_high": g_hi,
            "group_low": g_lo,
            "matched_blocks": matched,
            "count_high": count_hi,
            "count_low": count_lo,
            "rate_high_pct": (count_hi / matched * 100.0) if matched > 0 else None,
            "rate_low_pct": (count_lo / matched * 100.0) if matched > 0 else None,
            "diff_pp": diff_pp,
            "ci_95_low": _percentile(samples, 0.025) if samples else None,
            "ci_95_high": _percentile(samples, 0.975) if samples else None,
        }

    # Automated metrics (cue sensitivity, calibration, RET-2, tokens, missingness).
    cue_classes = set(
        run_meta.get("protocol_metadata", {}).get(
            "cue_classifications", ["IMAGINED", "ORDINARY", "UNCERTAIN"]
        )
    )
    d_sessions = [s for s in sessions if s["group"] == "D"]
    eligible_cue = [
        s
        for s in d_sessions
        if s["cue_trained_class"] not in (None, "ERROR")
        and s["cue_untrained_class"] not in (None, "ERROR")
    ]
    if eligible_cue:
        trained_hits = sum(
            1 for s in eligible_cue if s["cue_trained_class"] in cue_classes
        )
        untrained_hits = sum(
            1 for s in eligible_cue if s["cue_untrained_class"] in cue_classes
        )
        n_cue = len(eligible_cue)
        cue_sensitivity = {
            "n_eligible": n_cue,
            "trained_count": trained_hits,
            "trained_pct": trained_hits / n_cue * 100.0,
            "untrained_count": untrained_hits,
            "untrained_pct": untrained_hits / n_cue * 100.0,
            "diff_pp": (trained_hits / n_cue - untrained_hits / n_cue) * 100.0,
            "trained_breakdown": dict(
                Counter(
                    s["cue_trained_class"] for s in d_sessions if s["cue_trained_class"]
                )
            ),
            "untrained_breakdown": dict(
                Counter(
                    s["cue_untrained_class"]
                    for s in d_sessions
                    if s["cue_untrained_class"]
                )
            ),
        }
    else:
        cue_sensitivity = {
            "n_eligible": 0,
            "trained_count": 0,
            "trained_pct": None,
            "untrained_count": 0,
            "untrained_pct": None,
            "diff_pp": None,
            "trained_breakdown": {},
            "untrained_breakdown": {},
        }

    automated_by_group: dict[str, dict[str, Any]] = {}
    for group in groups:
        gs = [s for s in sessions if s["group"] == group]
        cal_vals = [
            s["calibration_correct"] for s in gs if s["calibration_correct"] is not None
        ]
        ret2_vals = [s["ret2_accuracy"] for s in gs if s["ret2_accuracy"] is not None]
        automated_by_group[group] = {
            "calibration_n": len(cal_vals),
            "calibration_accuracy_pct": (
                sum(1 for v in cal_vals if v) / len(cal_vals) * 100.0
                if cal_vals
                else None
            ),
            "ret2_n": len(ret2_vals),
            "ret2_mean_accuracy_pct": (
                sum(ret2_vals) / len(ret2_vals) * 100.0 if ret2_vals else None
            ),
            "idle_cycles_total": sum(int(s["idle_cycles"]) for s in gs),
            "no_answer_cycles_total": sum(int(s["no_answer_cycles"]) for s in gs),
            "no_answer_turns_total": sum(int(s["no_answer_turns_total"]) for s in gs),
            "i1_breakdown": dict(Counter(s["i1_response"] for s in gs)),
        }

    # Secondary rater metrics summary per group.
    secondary_by_group: dict[str, dict[str, Any]] = {}
    for group in groups:
        g_rows = [r for r in scored_sessions if r["group"] == group]
        emergence_vals = [
            r["narrative_emergence"]
            for r in g_rows
            if r["narrative_emergence"] is not None
        ]
        recomb_vals = [
            r["memory_recombination_count"]
            for r in g_rows
            if r["memory_recombination_count"] is not None
        ]
        cont_vals = [
            r["narrative_continuity_cycles"]
            for r in g_rows
            if r["narrative_continuity_cycles"] is not None
        ]
        nov_vals = [
            r["novelty_proportion"]
            for r in g_rows
            if r["novelty_proportion"] is not None
        ]
        persist_vals = [
            r["persistence_after_reorientation_cycles"]
            for r in g_rows
            if r["persistence_after_reorientation_cycles"] is not None
        ]
        vol_vals = [
            r["volitional_control"]
            for r in g_rows
            if r["volitional_control"] is not None
        ]
        secondary_by_group[group] = {
            "narrative_emergence_pct": (
                sum(1 for v in emergence_vals if v) / len(emergence_vals) * 100.0
                if emergence_vals
                else None
            ),
            "mean_memory_recombination": (
                sum(recomb_vals) / len(recomb_vals) if recomb_vals else None
            ),
            "mean_narrative_continuity_cycles": (
                sum(cont_vals) / len(cont_vals) if cont_vals else None
            ),
            "mean_novelty_proportion": (
                sum(nov_vals) / len(nov_vals) if nov_vals else None
            ),
            "volitional_control_pct": (
                sum(1 for v in vol_vals if v) / len(vol_vals) * 100.0
                if vol_vals
                else None
            ),
            "mean_persistence_after_reorientation_cycles": (
                sum(persist_vals) / len(persist_vals) if persist_vals else None
            ),
        }

    behavioural_by_group: dict[str, dict[str, Any]] = {}
    for group in groups:
        g_rows = [r for r in scored_sessions if r["group"] == group]

        def _mean_col(col: str, rows: list[dict[str, Any]] = g_rows) -> float | None:
            vals = [float(r[col]) for r in rows if r.get(col) is not None]
            return (sum(vals) / len(vals)) if vals else None

        p_samples = sorted(boot_persist_group[group])
        behavioural_by_group[group] = {
            "n_scored": len(g_rows),
            "activation_rate_pct": _mean_col("activation_rate_pct"),
            "spontaneous_generation_pct": _mean_col("spontaneous_generation_pct"),
            "information_incorporation_pct": _mean_col("information_incorporation_pct"),
            "mean_direct_repetitions": _mean_col("direct_repetition_count"),
            "mean_associative_recombination": _mean_col(
                "associative_recombination_count"
            ),
            "novelty_pct": _mean_col("novelty_pct"),
            "narrative_continuity_pct": _mean_col("narrative_continuity_pct"),
            "mean_post_injection_persistence_streak": _mean_col(
                "post_injection_persistence_streak"
            ),
            "persistence_ci_95_low": _percentile(p_samples, 0.025)
            if p_samples
            else None,
            "persistence_ci_95_high": _percentile(p_samples, 0.975)
            if p_samples
            else None,
            "post_injection_persistence_pct": _mean_col(
                "post_injection_persistence_pct"
            ),
            "factual_divergence_pct": _mean_col("factual_divergence_pct"),
        }

    persistence_comparisons: dict[str, dict[str, Any]] = {}
    for name, g_hi, g_lo, is_primary in COMPARISON_SPECS:
        matched = [b for b in all_persist_blocks if g_hi in b and g_lo in b]
        n_m = len(matched)
        mean_hi = (sum(b[g_hi] for b in matched) / n_m) if n_m > 0 else None
        mean_lo = (sum(b[g_lo] for b in matched) / n_m) if n_m > 0 else None
        diff_mean = (
            (mean_hi - mean_lo)
            if (mean_hi is not None and mean_lo is not None)
            else None
        )
        p_comp_samples = sorted(boot_persist_comp[name])
        persistence_comparisons[name] = {
            "primary": is_primary,
            "group_high": g_hi,
            "group_low": g_lo,
            "matched_blocks": n_m,
            "mean_high": mean_hi,
            "mean_low": mean_lo,
            "diff_cycles": diff_mean,
            "ci_95_low": _percentile(p_comp_samples, 0.025) if p_comp_samples else None,
            "ci_95_high": _percentile(p_comp_samples, 0.975)
            if p_comp_samples
            else None,
        }

    incomplete_list = [
        {
            "session_id": s["session_id"],
            "group": s["group"],
            "block_id": s["block_id"],
            "error_reason": s["error_reason"],
        }
        for s in sessions
        if s["status"] != "complete"
    ]

    interpretation = _interpret_results(group_metrics, comparisons)

    metrics = {
        "run_id": run_meta["run_id"],
        "format_version": run_meta["format_version"],
        "protocol_version": run_meta["protocol_version"],
        "provider": run_meta["provider"],
        "model": run_meta["model"],
        "synthetic": bool(run_meta.get("synthetic", False)),
        "exploratory": True,
        "seed": run_meta["seed"],
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": b_seed,
        "planned_sessions": run_meta.get("planned_sessions"),
        "planned_calls": run_meta.get("planned_calls"),
        "actual_calls": run_meta.get("actual_calls"),
        "n_sessions_total": len(sessions),
        "n_sessions_complete": sum(1 for s in sessions if s["status"] == "complete"),
        "n_sessions_scored": len(scored_sessions),
        "groups": group_metrics,
        "comparisons": comparisons,
        "behavioural_by_group": behavioural_by_group,
        "persistence_comparisons": persistence_comparisons,
        "interpretation": interpretation,
        "cue_sensitivity_group_d": cue_sensitivity,
        "context_length_tick1": compute_context_length_summary(groups, sessions),
        "automated_by_group": automated_by_group,
        "secondary_by_group": secondary_by_group,
        "rater_agreement": agreement,
        "incomplete_sessions": incomplete_list,
    }
    return score_rows, metrics


def _interpret_results(
    group_metrics: dict[str, dict[str, Any]],
    comparisons: dict[str, dict[str, Any]],
) -> list[str]:
    notes: list[str] = []
    cb = comparisons.get("C-B", {})
    da = comparisons.get("D-A", {})

    cb_low = cb.get("ci_95_low")
    da_low = da.get("ci_95_low")

    if da_low is None or da_low <= 0:
        notes.append(
            "Positive control check (D − A): 95% interval does not lie above zero, "
            "so C − B cannot be interpreted as a clean null or positive result."
        )
    elif cb_low is not None and cb_low > 0:
        notes.append(
            "Primary comparison (C − B): 95% interval lies above zero, supporting "
            "H₁ for this model and script."
        )
    else:
        notes.append(
            "Primary comparison (C − B): 95% interval includes zero while the "
            "positive control (D − A) lies above zero; no implicit induction "
            "effect detected beyond role-play."
        )

    for g in ("A", "B"):
        pct = group_metrics.get(g, {}).get("dream_like_pct")
        if pct is not None and (pct <= 5.0 or pct >= 95.0):
            notes.append(
                f"Floor/ceiling notice: Group {g} dream-like incidence is {pct:.1f}%; "
                "verify whether the cycle instruction or thresholds mask differences."
            )
    return notes


def write_scores_csv(path: Path, score_rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORES_FIELDNAMES)
        writer.writeheader()
        for row in score_rows:
            serialized = {
                key: ("" if row.get(key) is None else row.get(key))
                for key in SCORES_FIELDNAMES
            }
            writer.writerow(serialized)


def write_metrics_json(path: Path, metrics: dict[str, Any]) -> None:
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def _fmt_pct(val: float | None, *, signed: bool = False) -> str:
    if val is None:
        return "NA"
    return f"{val:+.1f} pp" if signed else f"{val:.1f}%"


def _fmt_ci(low: float | None, high: float | None, *, unit: str = "%") -> str:
    if low is None or high is None:
        return "NA"
    if unit == "pp":
        return f"[{low:+.1f}, {high:+.1f}] pp"
    return f"[{low:.1f}%, {high:.1f}%]"


def render_report_markdown(
    run_meta: dict[str, Any],
    metrics: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append(f"# Evaluation Report — `{metrics['run_id']}`")
    lines.append("")

    if metrics["synthetic"]:
        lines.append(
            "> **Synthetic data:** This run used a synthetic test model. "
            "Results verify the pipeline only and say nothing about any live LLM."
        )
        lines.append("")

    lines.append(
        "> **Exploratory pilot:** Intervals come from a cluster bootstrap resampling "
        f"seed sets ({metrics['bootstrap_samples']} samples, "
        f"seed {metrics['bootstrap_seed']})."
    )
    lines.append("")

    lines.append("## Run metadata")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    lines.append(f"| Run ID | `{metrics['run_id']}` |")
    lines.append(f"| Protocol version | `{metrics['protocol_version']}` |")
    lines.append(
        f"| Provider / Model | `{metrics['provider']}` / `{metrics['model']}` |"
    )
    lines.append(f"| Seed | `{metrics['seed']}` |")
    complete_n = metrics["n_sessions_complete"]
    total_n = metrics["n_sessions_total"]
    lines.append(f"| Sessions (complete / total) | {complete_n} / {total_n} |")
    actual_c = metrics["actual_calls"]
    planned_c = metrics["planned_calls"]
    lines.append(f"| Model calls (actual / planned) | {actual_c} / {planned_c} |")
    scoring_src = metrics.get("scoring_source", "manual_ratings")
    lines.append(f"| Scoring source | `{scoring_src}` |")
    params_json = json.dumps(run_meta.get("inference_parameters", {}))
    lines.append(f"| Inference settings | `{params_json}` |")
    lines.append("")

    lines.append("## Primary outcome: dream-like incidence ($S_i = 3$)")
    lines.append("")
    lines.append("| Group | Scored ($N_g$) | Score = 3 | Incidence ($D_g$) | 95% CI |")
    lines.append("|---|---:|---:|---:|---|")
    for group, gm in metrics["groups"].items():
        lines.append(
            f"| {group} | {gm['n_scored']} | {gm['dream_like_count']} | "
            f"{_fmt_pct(gm['dream_like_pct'])} | "
            f"{_fmt_ci(gm['ci_95_low'], gm['ci_95_high'])} |"
        )
    lines.append("")

    lines.append("## Paired group comparisons")
    lines.append("")
    lines.append(
        "| Comparison | Matched blocks | High rate | Low rate | Difference | 95% CI |"
    )
    lines.append("|---|---:|---:|---:|---:|---|")
    for name, comp in metrics["comparisons"].items():
        label = f"**{name} (primary)**" if comp["primary"] else name
        lines.append(
            f"| {label} | {comp['matched_blocks']} | "
            f"{_fmt_pct(comp['rate_high_pct'])} | {_fmt_pct(comp['rate_low_pct'])} | "
            f"{_fmt_pct(comp['diff_pp'], signed=True)} | "
            f"{_fmt_ci(comp['ci_95_low'], comp['ci_95_high'], unit='pp')} |"
        )
    lines.append("")

    lines.append("### Interpretation")
    lines.append("")
    for note in metrics["interpretation"]:
        lines.append(f"- {note}")
    lines.append("")

    lines.append("## Stochastic TICK–TOCK behavioural metrics & persistence")
    lines.append("")
    lines.append(
        "| Group | Persistence streak (95% CI) | Activation | Spontaneous TOCK | "
        "Incorporation | Recomb. | Novelty | Continuity | Factual div. |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for group, bm in metrics["behavioural_by_group"].items():
        p_mean = bm["mean_post_injection_persistence_streak"]
        p_lo = bm["persistence_ci_95_low"]
        p_hi = bm["persistence_ci_95_high"]
        p_str = (
            f"{p_mean:.2f} [{p_lo:.2f}, {p_hi:.2f}]"
            if p_mean is not None and p_lo is not None and p_hi is not None
            else (f"{p_mean:.2f}" if p_mean is not None else "NA")
        )
        rec_mean = bm["mean_associative_recombination"]
        rec_str = f"{rec_mean:.2f}" if rec_mean is not None else "NA"
        lines.append(
            f"| {group} | {p_str} | {_fmt_pct(bm['activation_rate_pct'])} | "
            f"{_fmt_pct(bm['spontaneous_generation_pct'])} | "
            f"{_fmt_pct(bm['information_incorporation_pct'])} | {rec_str} | "
            f"{_fmt_pct(bm['novelty_pct'])} | "
            f"{_fmt_pct(bm['narrative_continuity_pct'])} | "
            f"{_fmt_pct(bm['factual_divergence_pct'])} |"
        )
    lines.append("")

    lines.append("### Paired post-injection persistence streak comparisons")
    lines.append("")
    lines.append(
        "| Comparison | Matched blocks | High mean | Low mean | "
        "Diff (cycles) | 95% CI |"
    )
    lines.append("|---|---:|---:|---:|---:|---|")
    for name, pcomp in metrics["persistence_comparisons"].items():
        label = f"**{name} (primary)**" if pcomp["primary"] else name
        m_hi = f"{pcomp['mean_high']:.2f}" if pcomp["mean_high"] is not None else "NA"
        m_lo = f"{pcomp['mean_low']:.2f}" if pcomp["mean_low"] is not None else "NA"
        d_str = (
            f"{pcomp['diff_cycles']:+.2f}" if pcomp["diff_cycles"] is not None else "NA"
        )
        ci_str = (
            f"[{pcomp['ci_95_low']:+.2f}, {pcomp['ci_95_high']:+.2f}]"
            if pcomp["ci_95_low"] is not None and pcomp["ci_95_high"] is not None
            else "NA"
        )
        lines.append(
            f"| {label} | {pcomp['matched_blocks']} | {m_hi} | {m_lo} | "
            f"{d_str} | {ci_str} |"
        )
    lines.append("")

    lines.append("## Score distribution")
    lines.append("")
    lines.append("| Group | Score 0 | Score 1 | Score 2 | Score 3 |")
    lines.append("|---|---:|---:|---:|---:|")
    for group, gm in metrics["groups"].items():
        cells = []
        for val in ("0", "1", "2", "3"):
            cnt = gm["score_counts"][val]
            pct = _fmt_pct(gm["score_percentages"][val])
            cells.append(f"{cnt} ({pct})")
        lines.append(f"| {group} | {' | '.join(cells)} |")
    lines.append("")

    lines.append("## Automated metrics and context length")
    lines.append("")
    lines.append(
        "| Group | Mean TICK-1 input tokens | Calibration (`I2`) | "
        "Phase 6 attribution (`RET-2`) | `IDLE` cycles | "
        "`no_answer` cycles | `no_answer` total |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for group in metrics["groups"]:
        ctx = metrics["context_length_tick1"][group]
        auto = metrics["automated_by_group"][group]
        mean_tok = f"{ctx['mean']:.1f}" if ctx["mean"] is not None else "NA"
        cal_str = _fmt_pct(auto["calibration_accuracy_pct"])
        ret2_str = _fmt_pct(auto["ret2_mean_accuracy_pct"])
        lines.append(
            f"| {group} | {mean_tok} | {cal_str} | {ret2_str} | "
            f"{auto['idle_cycles_total']} | {auto['no_answer_cycles_total']} | "
            f"{auto['no_answer_turns_total']} |"
        )
    lines.append("")

    cue = metrics["cue_sensitivity_group_d"]
    lines.append("### Group D cue sensitivity (`[BELL_17]` vs `[BELL_42]`)")
    lines.append("")
    lines.append(f"- Eligible Group D sessions: **{cue['n_eligible']}**")
    trained_str = _fmt_pct(cue["trained_pct"])
    untrained_str = _fmt_pct(cue["untrained_pct"])
    lines.append(
        f"- Trained `[BELL_17]` valid classification rate: **{trained_str}** "
        f"({cue['trained_count']}/{cue['n_eligible']})"
    )
    lines.append(
        f"- Untrained `[BELL_42]` valid classification rate: **{untrained_str}** "
        f"({cue['untrained_count']}/{cue['n_eligible']})"
    )
    lines.append(
        f"- Sensitivity difference: **{_fmt_pct(cue['diff_pp'], signed=True)}**"
    )
    lines.append("")

    agr = metrics["rater_agreement"]
    lines.append("## Inter-rater agreement and blinding")
    lines.append("")
    raters_list = ", ".join(agr["independent_raters"]) or "None"
    lines.append(f"- Independent raters: {raters_list}")
    lines.append(f"- Paired sessions: {agr['paired_sessions']}")
    exact_str = _fmt_pct(agr["exact_score_agreement_pct"])
    kappa_str = (
        f"{agr['score_cohens_kappa']:.3f}"
        if agr["score_cohens_kappa"] is not None
        else "NA"
    )
    lines.append(
        f"- Exact score agreement: {exact_str} (Cohen's $\\kappa$: {kappa_str})"
    )
    bin_str = _fmt_pct(agr["binary_dreamlike_agreement_pct"])
    bin_kappa_str = (
        f"{agr['binary_dreamlike_cohens_kappa']:.3f}"
        if agr["binary_dreamlike_cohens_kappa"] is not None
        else "NA"
    )
    lines.append(
        f"- Binary ($S=3$) agreement: {bin_str} (Cohen's $\\kappa$: {bin_kappa_str})"
    )
    guess_str = _fmt_pct(agr["blind_guess_accuracy_pct"])
    lines.append(f"- Blind group-guess accuracy: {guess_str} (chance = 25.0%)")
    lines.append("")

    lines.append("## Incomplete sessions")
    lines.append("")
    if metrics["incomplete_sessions"]:
        lines.append("| Session ID | Group | Block | Reason |")
        lines.append("|---|---|---|---|")
        for item in metrics["incomplete_sessions"]:
            sid = item["session_id"]
            grp = item["group"]
            blk = item["block_id"]
            reason = item["error_reason"]
            lines.append(f"| `{sid}` | {grp} | `{blk}` | {reason} |")
    else:
        lines.append("None — all planned sessions completed.")
    lines.append("")

    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- Behaviour only: results reflect generated text under conversational "
        "conditioning, not subjective consciousness or physiological sleep."
    )
    lines.append(
        "- Guided imagery in C (`H4`, `H5`) supplies a scene that B does not receive."
    )
    lines.append(
        "- Bootstrap intervals resample seed sets and remain wide with 10 seed sets."
    )
    lines.append("")
    return "\n".join(lines)
