"""Offline reporting entry point (ADR 0003). Never imports hypnosis or calls a model."""

import argparse
import logging
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

import src as _logging_init  # noqa: F401
from reporting.figures import (
    plot_comparisons,
    plot_context_length,
    plot_dream_like_incidence,
    plot_score_distribution,
)
from reporting.metrics import (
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

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
DEFAULT_HISTORY_DIR = Path(__file__).resolve().parent / "history"
DEFAULT_FIGURES_DIR = Path(__file__).resolve().parent / "figures"


class ReportingConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    bootstrap_samples: int = Field(
        default=2000,
        ge=1,
        description="Number of seeded cluster bootstrap samples for 95% intervals",
    )
    bootstrap_seed: int | None = Field(
        default=None,
        description="Optional bootstrap seed override; null uses the run seed",
    )


class ReportingSetting(BaseSettings):
    model_config = SettingsConfigDict(
        yaml_file=CONFIG_PATH,
        env_nested_delimiter="_",
        env_nested_max_split=1,
        extra="ignore",
    )

    reporting: ReportingConfig = Field(
        default_factory=ReportingConfig,
        description="Offline reporting and bootstrap configuration",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            YamlConfigSettingsSource(settings_cls),
        )


@lru_cache
def get_reporting_settings() -> ReportingSetting:
    return ReportingSetting()


def resolve_run_dir(history_dir: Path, run_id: str | None = None) -> Path:
    """Resolve an explicit run_id or select the most recent saved run folder."""
    if run_id is not None:
        target = history_dir / run_id
        if not target.is_dir():
            msg = f"Run directory not found: {target}"
            raise FileNotFoundError(msg)
        return target

    if not history_dir.is_dir():
        msg = f"History directory not found: {history_dir}"
        raise FileNotFoundError(msg)

    candidates = sorted(
        (p for p in history_dir.iterdir() if p.is_dir() and (p / "run.json").is_file()),
        key=lambda p: p.name,
    )
    if not candidates:
        msg = f"No saved runs found in {history_dir}"
        raise FileNotFoundError(msg)
    return candidates[-1]


def process_run(
    *,
    run_id: str | None = None,
    history_dir: Path = DEFAULT_HISTORY_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    bootstrap_samples: int | None = None,
    bootstrap_seed: int | None = None,
    settings: ReportingSetting | None = None,
) -> dict[str, Any]:
    """Run Stage 1 (rating pack + context plot) and Stage 2 (report) when rated."""
    resolved_settings = settings or get_reporting_settings()
    resolved_samples = (
        resolved_settings.reporting.bootstrap_samples
        if bootstrap_samples is None
        else bootstrap_samples
    )
    resolved_b_seed = (
        resolved_settings.reporting.bootstrap_seed
        if bootstrap_seed is None
        else bootstrap_seed
    )

    run_dir = resolve_run_dir(history_dir, run_id)
    logger.info("Loading run from %s", run_dir)
    run_meta = load_run_metadata(run_dir)
    turns = load_turns(run_dir)
    sessions = extract_sessions(run_meta, turns)

    actual_run_id = str(run_meta["run_id"])
    synthetic = bool(run_meta.get("synthetic", False))
    groups = list(run_meta.get("groups", ["A", "B", "C", "D"]))
    run_figures_dir = figures_dir / actual_run_id

    complete_count = sum(1 for s in sessions if s["status"] == "complete")
    incomplete_count = len(sessions) - complete_count
    logger.info(
        "Run %s | format v%s | %d turns across %d sessions "
        "(%d complete, %d incomplete)",
        actual_run_id,
        run_meta["format_version"],
        len(turns),
        len(sessions),
        complete_count,
        incomplete_count,
    )

    created_sheet, sheet_path, key_path, ratings_path = prepare_rating_pack(
        run_dir, run_meta, sessions
    )
    if created_sheet:
        logger.info("Created blinded rating sheet at %s", sheet_path)
    else:
        logger.info("Preserving existing blinded rating pack in %s", sheet_path.parent)

    context_summary = compute_context_length_summary(groups, sessions)
    context_fig = plot_context_length(
        context_summary,
        run_figures_dir / "context_length.png",
        run_id=actual_run_id,
        n_sessions=len(sessions),
        synthetic=synthetic,
    )
    logger.info("Wrote context-length figure to %s", context_fig)

    ratings = load_ratings(ratings_path)
    if not ratings:
        logger.info(
            "Stage 1 complete for %s — ratings still missing in %s",
            actual_run_id,
            ratings_path,
        )
        return {
            "stage": "awaiting_ratings",
            "run_id": actual_run_id,
            "run_dir": run_dir,
            "created_sheet": created_sheet,
            "sheet_path": sheet_path,
            "key_path": key_path,
            "ratings_path": ratings_path,
            "figures": [context_fig],
        }

    logger.info("Loaded %d rating rows from %s", len(ratings), ratings_path)
    key_map = load_key(key_path)
    agreed_by_session, agreement = reconcile_ratings(ratings, key_map)
    logger.info(
        "Reconciled scores for %d sessions (raters: %s) — running %d bootstrap samples",
        len(agreed_by_session),
        ", ".join(agreement["independent_raters"]) or "adjudicated",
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

    scores_path = run_dir / "scores.csv"
    metrics_path = run_dir / "metrics.json"
    report_path = run_dir / "report.md"

    write_scores_csv(scores_path, score_rows)
    write_metrics_json(metrics_path, metrics)
    report_path.write_text(render_report_markdown(run_meta, metrics), encoding="utf-8")
    logger.info(
        "Wrote scores.csv, metrics.json, and report.md in %s",
        run_dir,
    )

    n_scored = int(metrics["n_sessions_scored"])
    generated_figures = [
        context_fig,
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
    ]

    cb = metrics["comparisons"]["C-B"]
    cb_str = f"{cb['diff_pp']:+.1f} pp" if cb["diff_pp"] is not None else "NA"
    logger.info(
        "Stage 2 complete for %s | primary C-B=%s (matched=%d) | "
        "wrote %d figures to %s",
        actual_run_id,
        cb_str,
        cb["matched_blocks"],
        len(generated_figures),
        run_figures_dir,
    )

    return {
        "stage": "complete",
        "run_id": actual_run_id,
        "run_dir": run_dir,
        "scores_path": scores_path,
        "metrics_path": metrics_path,
        "report_path": report_path,
        "figures": generated_figures,
        "metrics": metrics,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build blinded rating sheets, scores, reports, and figures offline "
            "(ADR 0003)."
        )
    )
    parser.add_argument(
        "run_id",
        nargs="?",
        default=None,
        help="Run ID under src/reporting/history/ (defaults to the most recent run).",
    )
    parser.add_argument(
        "--history-dir",
        type=Path,
        default=DEFAULT_HISTORY_DIR,
        help="Directory containing saved run folders.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Directory where generated charts are written.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=None,
        help="Override reporting.bootstrap_samples from src/config.yaml.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Override reporting.bootstrap_seed from src/config.yaml.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    result = process_run(
        run_id=args.run_id,
        history_dir=args.history_dir,
        figures_dir=args.figures_dir,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    if result["stage"] == "awaiting_ratings":
        print(
            f"Run {result['run_id']}: blinded rating sheet ready at "
            f"{result['sheet_path']}.\n"
            f"Context-length figure written to {result['figures'][0]}.\n"
            f"Ratings are still missing — fill in {result['ratings_path']} "
            "and re-run reporting."
        )
        return

    print(
        f"Run {result['run_id']}: scores, metrics, report, and "
        f"{len(result['figures'])} figures written.\n"
        f"Report: {result['report_path']}"
    )


if __name__ == "__main__":
    main()
