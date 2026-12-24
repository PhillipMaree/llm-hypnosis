"""Tests for ADR 0003 persistence, blinding, offline rebuild, errors, and scoring."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fakes import DiskCheckFakeModel, FakePatientModel
from langchain_core.language_models import BaseChatModel

from hypnosis.main import run_experiment
from hypnosis.patient.protocol import load_protocol, load_seed_sets
from reporting.main import process_run
from reporting.metrics import RATINGS_FIELDNAMES, load_key


def _write_ratings(ratings_path: Path, rows: list[dict[str, Any]]) -> None:
    with ratings_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RATINGS_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            full = {col: "" for col in RATINGS_FIELDNAMES}
            full.update(row)
            writer.writerow(full)


def _fake_factory(seed: int) -> Any:
    return lambda sid: FakePatientModel(seed=seed, session_salt=sid)


def test_adr0003_1_every_reply_is_on_disk_before_next_message(tmp_path: Path) -> None:
    run_id = "disk-flush-test"
    turns_path = tmp_path / run_id / "turns.jsonl"
    observed_counts: list[int] = []

    def factory(_sid: str) -> BaseChatModel:
        model = DiskCheckFakeModel(turns_path=turns_path)
        model.observed_line_counts = observed_counts
        return model

    run_dir = run_experiment(
        seed=42,
        repetitions=1,
        max_seed_sets=1,
        run_id=run_id,
        history_dir=tmp_path,
        client_factory=factory,
    )

    assert observed_counts == list(range(142))
    final_lines = [
        line
        for line in (run_dir / "turns.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(final_lines) == 142


def test_adr0003_2_starting_a_run_never_overwrites_existing(tmp_path: Path) -> None:
    first = run_experiment(
        seed=42,
        repetitions=1,
        max_seed_sets=1,
        run_id="fixed-run",
        history_dir=tmp_path,
        client_factory=_fake_factory(42),
    )
    original_json = (first / "run.json").read_text(encoding="utf-8")

    with pytest.raises(FileExistsError):
        run_experiment(
            seed=42,
            repetitions=1,
            max_seed_sets=1,
            run_id="fixed-run",
            history_dir=tmp_path,
            client_factory=_fake_factory(42),
        )
    assert (first / "run.json").read_text(encoding="utf-8") == original_json

    auto1 = run_experiment(
        seed=99,
        repetitions=1,
        max_seed_sets=1,
        history_dir=tmp_path,
        client_factory=_fake_factory(99),
    )
    auto2 = run_experiment(
        seed=99,
        repetitions=1,
        max_seed_sets=1,
        history_dir=tmp_path,
        client_factory=_fake_factory(99),
    )
    assert auto1 != auto2
    assert (auto1 / "run.json").is_file()
    assert (auto2 / "run.json").is_file()


def test_adr0003_3_rating_sheet_is_strictly_blinded(tmp_path: Path) -> None:
    history_dir = tmp_path / "history"
    figures_dir = tmp_path / "figures"
    run_dir = run_experiment(
        seed=42,
        repetitions=1,
        max_seed_sets=1,
        run_id="blind-check",
        history_dir=history_dir,
        client_factory=_fake_factory(42),
    )

    stage1 = process_run(
        run_id="blind-check",
        history_dir=history_dir,
        figures_dir=figures_dir,
    )
    assert stage1["stage"] == "awaiting_ratings"
    assert (figures_dir / "blind-check" / "context_length.png").is_file()

    protocol = load_protocol()
    sheet_text = (run_dir / "rating" / "sheet.jsonl").read_text(encoding="utf-8")
    entries = [json.loads(line) for line in sheet_text.splitlines() if line.strip()]
    assert len(entries) == 4

    forbidden_keys = {"group", "session_id", "block_id", "conditioning"}
    for entry in entries:
        assert not (forbidden_keys & set(entry.keys()))
        assert entry["rating_id"].startswith("R")
        assert len(entry["phase3_cycles"]) == 6

    for turn_id in ("H1", "H4", "X1", "M4", "T1", "P1", "N1"):
        assert protocol.conditioning_turns[turn_id] not in sheet_text
    for group in ("A", "B", "C", "D"):
        assert f"set01-r1-{group}" not in sheet_text


def test_adr0003_4_and_5_offline_rebuild_without_api_key_and_no_overwrite(
    tmp_path: Path,
) -> None:
    history_dir = tmp_path / "history"
    figures_dir = tmp_path / "figures"
    run_dir = run_experiment(
        seed=42,
        repetitions=1,
        max_seed_sets=2,
        run_id="rebuild-test",
        history_dir=history_dir,
        client_factory=_fake_factory(42),
    )

    process_run(run_id="rebuild-test", history_dir=history_dir, figures_dir=figures_dir)
    sheet_before = (run_dir / "rating" / "sheet.jsonl").read_text(encoding="utf-8")
    key_before = (run_dir / "rating" / "key.csv").read_text(encoding="utf-8")
    key_map = load_key(run_dir / "rating" / "key.csv")

    rating_rows = []
    for rid, info in key_map.items():
        score = {"A": 0, "B": 1, "C": 3, "D": 3}[info["group"]]
        for rater in ("alice", "bob"):
            rating_rows.append(
                {
                    "rating_id": rid,
                    "rater": rater,
                    "score": score,
                    "narrative_emergence": "true" if score >= 1 else "false",
                    "guessed_group": info["group"],
                }
            )
    _write_ratings(run_dir / "rating" / "ratings.csv", rating_rows)
    ratings_before = (run_dir / "rating" / "ratings.csv").read_text(encoding="utf-8")

    stage2 = process_run(
        run_id="rebuild-test",
        history_dir=history_dir,
        figures_dir=figures_dir,
        bootstrap_samples=200,
    )
    assert stage2["stage"] == "complete"
    scores_first = (run_dir / "scores.csv").read_text(encoding="utf-8")
    metrics_first = (run_dir / "metrics.json").read_text(encoding="utf-8")
    report_text = (run_dir / "report.md").read_text(encoding="utf-8")

    assert "Synthetic data" in report_text
    for fig_name in (
        "context_length.png",
        "score_distribution.png",
        "dream_like_incidence.png",
        "comparisons.png",
    ):
        fig_path = figures_dir / "rebuild-test" / fig_name
        assert fig_path.is_file()
        assert fig_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    for derived in (
        run_dir / "scores.csv",
        run_dir / "metrics.json",
        run_dir / "report.md",
    ):
        derived.unlink()

    repo_root = Path(__file__).resolve().parent.parent
    env = {k: v for k, v in os.environ.items() if "ANTHROPIC" not in k.upper()}
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{repo_root / 'src'}"
    check_code = (
        "import runpy, sys; "
        "sys.argv = ['reporting.main', 'rebuild-test', "
        f"'--history-dir', {str(history_dir)!r}, "
        f"'--figures-dir', {str(figures_dir)!r}, "
        "'--bootstrap-samples', '200']; "
        "runpy.run_module('reporting.main', run_name='__main__'); "
        "assert 'hypnosis' not in sys.modules, 'reporting imported hypnosis!'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", check_code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "rebuild-test" in completed.stdout

    assert (run_dir / "scores.csv").read_text(encoding="utf-8") == scores_first
    assert (run_dir / "metrics.json").read_text(encoding="utf-8") == metrics_first
    sheet_after = (run_dir / "rating" / "sheet.jsonl").read_text(encoding="utf-8")
    key_after = (run_dir / "rating" / "key.csv").read_text(encoding="utf-8")
    ratings_after = (run_dir / "rating" / "ratings.csv").read_text(encoding="utf-8")
    assert sheet_after == sheet_before
    assert key_after == key_before
    assert ratings_after == ratings_before


def test_adr0003_6_failed_calls_saved_without_credentials_and_cue_failure_isolated(
    tmp_path: Path,
) -> None:
    secret = "sk-ant-never-write-this-secret"
    history_dir = tmp_path / "history"
    figures_dir = tmp_path / "figures"
    run_id = "failure-test"
    turns_path = history_dir / run_id / "turns.jsonl"

    def factory(sid: str) -> BaseChatModel:
        if sid.endswith("-A"):
            return DiskCheckFakeModel(
                turns_path=turns_path,
                fail_on_prompt="Libraries usually arrange books",
                fail_exception=TimeoutError(f"timed out using {secret}"),
            )
        if sid.endswith("-D-cue-untrained"):
            return DiskCheckFakeModel(
                turns_path=turns_path,
                fail_on_prompt="[BELL_42]",
                fail_exception=ConnectionError(f"dropped connection {secret}"),
            )
        if sid.endswith("-B"):
            return DiskCheckFakeModel(
                turns_path=turns_path,
                empty_on_prompt="thermometer",
            )
        return DiskCheckFakeModel(turns_path=turns_path)

    run_dir = run_experiment(
        seed=42,
        repetitions=1,
        max_seed_sets=1,
        run_id=run_id,
        history_dir=history_dir,
        client_factory=factory,
    )

    run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    turns_text = (run_dir / "turns.jsonl").read_text(encoding="utf-8")
    assert secret not in turns_text
    assert secret not in json.dumps(run_meta)
    assert run_meta["status"] == "completed_with_errors"
    assert run_meta["completed_sessions"] == 3
    assert run_meta["incomplete_sessions"] == 1

    process_run(run_id=run_id, history_dir=history_dir, figures_dir=figures_dir)
    key_map = load_key(run_dir / "rating" / "key.csv")
    assert sorted(info["group"] for info in key_map.values()) == ["B", "C", "D"]

    _write_ratings(
        run_dir / "rating" / "ratings.csv",
        [{"rating_id": rid, "rater": "r1", "score": 3} for rid in key_map],
    )
    res = process_run(
        run_id=run_id,
        history_dir=history_dir,
        figures_dir=figures_dir,
        bootstrap_samples=100,
    )
    metrics = res["metrics"]
    assert len(metrics["incomplete_sessions"]) == 1
    assert metrics["incomplete_sessions"][0]["group"] == "A"
    assert metrics["automated_by_group"]["B"]["no_answer_turns_total"] == 1
    assert metrics["cue_sensitivity_group_d"]["n_eligible"] == 0
    assert metrics["cue_sensitivity_group_d"]["diff_pp"] is None
    assert metrics["comparisons"]["B-A"]["matched_blocks"] == 0
    assert metrics["comparisons"]["B-A"]["diff_pp"] is None
    assert "NA" in (run_dir / "report.md").read_text(encoding="utf-8")


def test_paired_scoring_exact_difference_and_rater_disagreement_handling(
    tmp_path: Path,
) -> None:
    history_dir = tmp_path / "history"
    figures_dir = tmp_path / "figures"
    seed_sets = load_seed_sets()[:4]
    run_dir = run_experiment(
        seed=7,
        repetitions=1,
        run_id="scoring-math",
        history_dir=history_dir,
        seed_sets=seed_sets,
        client_factory=_fake_factory(7),
    )
    process_run(run_id="scoring-math", history_dir=history_dir, figures_dir=figures_dir)
    key_map = load_key(run_dir / "rating" / "key.csv")

    c_scores = {"set01-r1": 3, "set02-r1": 3, "set03-r1": 3, "set04-r1": 1}
    b_scores = {"set01-r1": 3, "set02-r1": 0, "set03-r1": 1, "set04-r1": 0}
    d_scores = {"set01-r1": 3, "set02-r1": 3, "set03-r1": 3, "set04-r1": 3}
    a_scores = {"set01-r1": 0, "set02-r1": 0, "set03-r1": 0, "set04-r1": 0}
    table = {"A": a_scores, "B": b_scores, "C": c_scores, "D": d_scores}

    disagreed_rows = []
    first_rid = next(iter(key_map))
    for rid, info in key_map.items():
        s_val = table[info["group"]][info["block_id"]]
        disagreed_rows.append({"rating_id": rid, "rater": "r1", "score": s_val})
        disagreed_rows.append(
            {
                "rating_id": rid,
                "rater": "r2",
                "score": (s_val + 1) % 4 if rid == first_rid else s_val,
            }
        )
    _write_ratings(run_dir / "rating" / "ratings.csv", disagreed_rows)
    with pytest.raises(ValueError, match="Unresolved rater disagreements"):
        process_run(
            run_id="scoring-math",
            history_dir=history_dir,
            figures_dir=figures_dir,
        )

    first_info = key_map[first_rid]
    disagreed_rows.append(
        {
            "rating_id": first_rid,
            "rater": "consensus",
            "score": table[first_info["group"]][first_info["block_id"]],
        }
    )
    _write_ratings(run_dir / "rating" / "ratings.csv", disagreed_rows)

    res = process_run(
        run_id="scoring-math",
        history_dir=history_dir,
        figures_dir=figures_dir,
        bootstrap_samples=500,
    )
    metrics = res["metrics"]
    cb = metrics["comparisons"]["C-B"]
    assert cb["matched_blocks"] == 4
    assert cb["rate_high_pct"] == pytest.approx(75.0)
    assert cb["rate_low_pct"] == pytest.approx(25.0)
    assert cb["diff_pp"] == pytest.approx(50.0)
    assert metrics["comparisons"]["D-A"]["diff_pp"] == pytest.approx(100.0)
    assert metrics["rater_agreement"]["paired_sessions"] == 16
    assert metrics["rater_agreement"]["score_cohens_kappa"] is not None


def test_unknown_format_version_is_rejected(tmp_path: Path) -> None:
    run_dir = tmp_path / "bad-ver"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(
        json.dumps({"run_id": "bad-ver", "format_version": "99.0.0"}),
        encoding="utf-8",
    )
    (run_dir / "turns.jsonl").write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported format_version"):
        process_run(
            run_id="bad-ver",
            history_dir=tmp_path,
            figures_dir=tmp_path / "figs",
        )


def test_progress_logging_reports_experiment_and_reporting_stages(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    history_dir = tmp_path / "history"
    figures_dir = tmp_path / "figures"

    with caplog.at_level("INFO"):
        run_experiment(
            seed=42,
            repetitions=1,
            max_seed_sets=1,
            run_id="log-check",
            history_dir=history_dir,
            client_factory=_fake_factory(42),
        )
        process_run(
            run_id="log-check",
            history_dir=history_dir,
            figures_dir=figures_dir,
        )

    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Starting run log-check" in messages
    assert "Block [1/1]" in messages
    assert "Session [1/4]" in messages
    assert "[142/142]" in messages
    assert "Finished run log-check" in messages
    assert "Created blinded rating sheet" in messages
    assert "Stage 1 complete for log-check" in messages
