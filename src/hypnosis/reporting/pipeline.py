"""Reporting pipeline: run resolution, auto/manual scoring, metrics, and figures."""

import logging
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel

from hypnosis import Setting, get_anthropic_client, get_settings

from .figures import (
    plot_comparisons,
    plot_context_length,
    plot_dream_like_incidence,
    plot_persistence_and_activation,
    plot_score_distribution,
)
from .metrics import (
    compute_context_length_summary,
    compute_metrics,
    extract_sessions,
    load_key,
    load_ratings,
    load_run_metadata,
    load_turns,
    prepare_rating_pack,
    reconcile_ratings,
    render_report_markdown,
    write_metrics_json,
    write_scores_csv,
)
from .scoring import auto_score_sessions
from .storage import DEFAULT_FIGURES_DIR, DEFAULT_HISTORY_DIR, model_folder_name

logger = logging.getLogger(__name__)


def resolve_run_dir(
    history_dir: Path,
    *,
    run_id: str | None = None,
    model: str | None = None,
) -> Path:
    """Resolve history_dir/<model>/<run_id>, falling back across model folders."""
    if not history_dir.is_dir():
        msg = f"History directory not found: {history_dir}"
        raise FileNotFoundError(msg)

    if model is not None:
        model_dir = history_dir / model_folder_name(model)
        if run_id is not None:
            target = model_dir / run_id
            if not target.is_dir():
                msg = f"Run directory not found: {target}"
                raise FileNotFoundError(msg)
            return target
        candidates = _list_run_dirs(model_dir)
        if not candidates:
            msg = f"No saved runs found for model {model!r} in {model_dir}"
            raise FileNotFoundError(msg)
        return candidates[-1]

    if run_id is not None:
        direct = history_dir / run_id
        if direct.is_dir() and (direct / "run.json").is_file():
            return direct
        matches = sorted(
            p
            for p in history_dir.glob(f"*/{run_id}")
            if p.is_dir() and (p / "run.json").is_file()
        )
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            found = ", ".join(str(m.relative_to(history_dir)) for m in matches)
            msg = (
                f"Run ID {run_id!r} exists under multiple models ({found}); "
                "pass --model"
            )
            raise ValueError(msg)
        msg = f"Run directory not found for run_id {run_id!r} under {history_dir}"
        raise FileNotFoundError(msg)

    # No model and no run_id: search all model subfolders (plus flat legacy runs).
    all_runs = [
        p for p in history_dir.glob("*/*") if p.is_dir() and (p / "run.json").is_file()
    ]
    all_runs.extend(_list_run_dirs(history_dir))
    if not all_runs:
        msg = f"No saved runs found in {history_dir}"
        raise FileNotFoundError(msg)
    return sorted(all_runs, key=lambda p: p.name)[-1]


def _list_run_dirs(parent: Path) -> list[Path]:
    if not parent.is_dir():
        return []
    return sorted(
        (p for p in parent.iterdir() if p.is_dir() and (p / "run.json").is_file()),
        key=lambda p: p.name,
    )


def process_run(
    *,
    run_dir: Path | None = None,
    run_id: str | None = None,
    model: str | None = None,
    history_dir: Path = DEFAULT_HISTORY_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    bootstrap_samples: int | None = None,
    bootstrap_seed: int | None = None,
    llm_judge: bool | None = None,
    settings: Setting | None = None,
    judge_client: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Generate rating pack, scores, metrics, Markdown report, and all 4 figures.

    Uses manual rating/ratings.csv when populated; otherwise auto-scores immediately
    using deterministic rules (or an optional blinded LLM judge).
    """
    resolved_settings = settings or get_settings()
    rep_cfg = resolved_settings.reporting
    resolved_samples = (
        rep_cfg.bootstrap_samples if bootstrap_samples is None else bootstrap_samples
    )
    resolved_b_seed = (
        rep_cfg.bootstrap_seed if bootstrap_seed is None else bootstrap_seed
    )
    use_llm_judge = rep_cfg.llm_judge if llm_judge is None else llm_judge

    target_dir = (
        run_dir
        if run_dir is not None
        else resolve_run_dir(history_dir, run_id=run_id, model=model)
    )
    run_meta = load_run_metadata(target_dir)
    turns = load_turns(target_dir)
    sessions = extract_sessions(run_meta, turns)

    actual_run_id = str(run_meta["run_id"])
    run_model = str(run_meta.get("model", resolved_settings.anthropic.model))
    synthetic = bool(run_meta.get("synthetic", False))
    groups = list(run_meta.get("groups", ["A", "B", "C", "D"]))
    run_figures_dir = figures_dir / model_folder_name(run_model) / actual_run_id

    logger.info("=" * 72)
    logger.info("REPORTING | run=%s | model=%s", actual_run_id, run_model)
    logger.info("=" * 72)

    complete_count = sum(1 for s in sessions if s["status"] == "complete")
    incomplete_count = len(sessions) - complete_count
    logger.info(
        "  [1/4] Loaded %d turns across %d sessions (%d complete, %d incomplete)",
        len(turns),
        len(sessions),
        complete_count,
        incomplete_count,
    )

    created_sheet, sheet_path, key_path, ratings_path = prepare_rating_pack(
        target_dir, run_meta, sessions
    )
    if created_sheet:
        logger.info("  [2/4] Blinded rating pack created -> %s", sheet_path.parent)
    else:
        logger.info("  [2/4] Blinded rating pack preserved -> %s", sheet_path.parent)

    ratings = load_ratings(ratings_path)
    if ratings:
        key_map = load_key(key_path)
        agreed_by_session, agreement = reconcile_ratings(ratings, key_map)
        scoring_source = "manual_ratings"
        agreement["scoring_source"] = scoring_source
        logger.info(
            "  [3/4] Manual ratings (%d rows, raters: %s) | %d bootstrap samples",
            len(ratings),
            ", ".join(agreement["independent_raters"]) or "adjudicated",
            resolved_samples,
        )
    else:
        active_judge = judge_client
        if active_judge is None and use_llm_judge:
            active_judge = get_anthropic_client(
                resolved_settings, model_override=rep_cfg.judge_model
            )
        agreed_by_session, agreement, scoring_source = auto_score_sessions(
            sessions, judge_client=active_judge
        )
        logger.info(
            "  [3/4] Auto-scored %d sessions (source=%s) | %d bootstrap samples",
            len(agreed_by_session),
            scoring_source,
            resolved_samples,
        )

    score_rows, metrics = compute_metrics(
        run_meta,
        sessions,
        agreed_by_session,
        agreement,
        bootstrap_samples=resolved_samples,
        bootstrap_seed=resolved_b_seed,
    )
    metrics["scoring_source"] = scoring_source

    scores_path = target_dir / "scores.csv"
    metrics_path = target_dir / "metrics.json"
    report_path = target_dir / "report.md"

    write_scores_csv(scores_path, score_rows)
    write_metrics_json(metrics_path, metrics)
    report_path.write_text(render_report_markdown(run_meta, metrics), encoding="utf-8")

    context_summary = compute_context_length_summary(groups, sessions)
    n_scored = int(metrics["n_sessions_scored"])
    generated_figures = [
        plot_context_length(
            context_summary,
            run_figures_dir / "context_length.png",
            run_id=actual_run_id,
            n_sessions=len(sessions),
            synthetic=synthetic,
        ),
        plot_score_distribution(
            metrics["groups"],
            run_figures_dir / "score_distribution.png",
            run_id=actual_run_id,
            n_sessions=n_scored,
            synthetic=synthetic,
        ),
        plot_dream_like_incidence(
            metrics["groups"],
            run_figures_dir / "dream_like_incidence.png",
            run_id=actual_run_id,
            n_sessions=n_scored,
            synthetic=synthetic,
        ),
        plot_comparisons(
            metrics["comparisons"],
            run_figures_dir / "comparisons.png",
            run_id=actual_run_id,
            n_sessions=n_scored,
            synthetic=synthetic,
        ),
        plot_persistence_and_activation(
            metrics["behavioural_by_group"],
            run_figures_dir / "persistence_and_activation.png",
            run_id=actual_run_id,
            n_sessions=n_scored,
            synthetic=synthetic,
        ),
    ]

    cb = metrics["comparisons"]["C-B"]
    cb_str = f"{cb['diff_pp']:+.1f} pp" if cb["diff_pp"] is not None else "NA"
    logger.info(
        "  [4/4] Report & %d figures written -> %s | primary C-B=%s (matched=%d)",
        len(generated_figures),
        run_figures_dir,
        cb_str,
        cb["matched_blocks"],
    )

    return {
        "stage": "complete",
        "scoring_source": scoring_source,
        "run_id": actual_run_id,
        "model": run_model,
        "run_dir": target_dir,
        "sheet_path": sheet_path,
        "key_path": key_path,
        "ratings_path": ratings_path,
        "scores_path": scores_path,
        "metrics_path": metrics_path,
        "report_path": report_path,
        "figures_dir": run_figures_dir,
        "figures": generated_figures,
        "metrics": metrics,
    }
