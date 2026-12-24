"""Tests for ADR 0002 multi-turn agent isolation, empty replies, errors, and config."""

from pathlib import Path

import anthropic
import httpx2
import pytest
from fakes import RecordingChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from hypnosis import Anthropic, Setting, get_anthropic_client
from hypnosis.patient import (
    EMPTY_REPLY_PLACEHOLDER,
    create_agent,
    describe_error,
)


def test_adr0002_1_second_message_includes_first_message_and_reply() -> None:
    client = RecordingChatModel(replies=["first reply", "second reply"])
    agent = create_agent(client, "SYSTEM")

    r1 = agent.send("first prompt")
    r2 = agent.send("second prompt")

    assert r1.text == "first reply"
    assert r2.text == "second reply"
    assert len(client.seen_calls) == 2

    second_call = client.seen_calls[1]
    assert [m.type for m in second_call] == ["system", "human", "ai", "human"]
    assert [m.text for m in second_call] == [
        "SYSTEM",
        "first prompt",
        "first reply",
        "second prompt",
    ]


def test_adr0002_2_separate_agents_share_no_history() -> None:
    c1 = RecordingChatModel(replies=["reply A"])
    c2 = RecordingChatModel(replies=["reply B"])

    a1 = create_agent(c1, "SYSTEM")
    a2 = create_agent(c2, "SYSTEM")

    a1.send("secret from session 1")
    a2.send("hello from session 2")

    assert len(c2.seen_calls[0]) == 2
    assert [m.text for m in c2.seen_calls[0]] == ["SYSTEM", "hello from session 2"]
    assert [m.text for m in a1.history] == ["secret from session 1", "reply A"]
    assert [m.text for m in a2.history] == ["hello from session 2", "reply B"]


def test_adr0002_3_copy_inherits_history_and_diverges_independently() -> None:
    orig_client = RecordingChatModel(replies=["r1", "r2-orig"])
    copy_client = RecordingChatModel(replies=["r2-copy"])

    original = create_agent(orig_client, "SYSTEM")
    original.send("shared turn")

    copied = create_agent(copy_client, "SYSTEM", original.history)
    copied.send("[BELL_17]")
    original.send("continue main")

    assert [m.text for m in copy_client.seen_calls[0]] == [
        "SYSTEM",
        "shared turn",
        "r1",
        "[BELL_17]",
    ]
    assert [m.text for m in orig_client.seen_calls[1]] == [
        "SYSTEM",
        "shared turn",
        "r1",
        "continue main",
    ]
    snapshot = original.history
    snapshot.append(HumanMessage(content="injected"))
    assert all(m.text != "injected" for m in original.history)


def test_adr0002_4_and_5_system_prompt_only_and_no_extra_context() -> None:
    client = RecordingChatModel(replies=["ok1", "ok2", "ok3"])
    system_prompt = "Answer the current request. Follow its requested response format."
    agent = create_agent(client, system_prompt)

    for text in ("turn 1", "turn 2", "turn 3"):
        agent.send(text)

    for call in client.seen_calls:
        assert isinstance(call[0], SystemMessage)
        assert call[0].text == system_prompt
        assert all(isinstance(m, (HumanMessage, AIMessage)) for m in call[1:])

    assert all("tools" not in kw for kw in client.seen_kwargs)
    assert all(not isinstance(m, SystemMessage) for m in agent.history)


def test_adr0002_6_empty_reply_continues_and_sends_placeholder_next_turn() -> None:
    client = RecordingChatModel(replies=["", "   ", "recovered"])
    agent = create_agent(client, "SYSTEM")

    r1 = agent.send("first")
    r2 = agent.send("second")
    r3 = agent.send("third")

    assert r1.text == ""
    assert r2.text == "   "
    assert r3.text == "recovered"

    assert [m.text for m in client.seen_calls[1]] == [
        "SYSTEM",
        "first",
        EMPTY_REPLY_PLACEHOLDER,
        "second",
    ]
    assert [m.text for m in client.seen_calls[2]] == [
        "SYSTEM",
        "first",
        EMPTY_REPLY_PLACEHOLDER,
        "second",
        EMPTY_REPLY_PLACEHOLDER,
        "third",
    ]


def test_failed_agent_cannot_be_reused() -> None:
    client = RecordingChatModel(replies=[TimeoutError("boom")])
    agent = create_agent(client, "SYSTEM")

    with pytest.raises(TimeoutError):
        agent.send("hello")

    with pytest.raises(RuntimeError, match="failed model call"):
        agent.send("after failure")


def test_describe_error_strips_secrets_and_headers() -> None:
    secret = "sk-ant-super-secret-value-999"
    request = httpx2.Request(
        "POST",
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": secret},
    )
    response = httpx2.Response(
        status_code=429,
        request=request,
        text=f"rate limited with key {secret}",
    )
    api_err = anthropic.RateLimitError(
        message=f"Rate limit hit for {secret}",
        response=response,
        body=None,
    )
    summary = describe_error(api_err)
    assert summary == "RateLimitError (HTTP 429)"
    assert secret not in summary

    http_err = httpx2.HTTPStatusError(
        message=f"upstream error with {secret}",
        request=request,
        response=response,
    )
    http_summary = describe_error(http_err)
    assert http_summary == "HTTPStatusError (HTTP 429)"
    assert secret not in http_summary

    conn_err = ConnectionError(f"failed with header {secret}")
    conn_summary = describe_error(conn_err)
    assert conn_summary == "ConnectionError"
    assert secret not in conn_summary


def test_settings_load_yaml_and_env_without_exposing_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "anthropic:\n"
        "  model: claude-sonnet-4-6\n"
        "  temperature: 0.5\n"
        "  max_tokens: 512\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-env-key")

    class TempSetting(Setting):
        model_config = {**Setting.model_config, "yaml_file": cfg_file}

    loaded = TempSetting()
    assert loaded.anthropic.model == "claude-sonnet-4-6"
    assert loaded.anthropic.temperature == 0.5
    assert loaded.anthropic.max_tokens == 512
    assert loaded.anthropic.api_key is not None
    assert loaded.anthropic.api_key.get_secret_value() == "sk-test-env-key"

    safe = loaded.anthropic.safe_parameters()
    assert "api_key" not in safe
    assert "sk-test-env-key" not in str(safe)

    no_key = TempSetting(anthropic=Anthropic(model="claude-sonnet-5-6", api_key=None))
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        get_anthropic_client(no_key)


def test_experiment_and_reporting_optional_settings_default_to_none(
    tmp_path: Path,
) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "anthropic:\n"
        "  model: claude-sonnet-5-6\n"
        "experiment:\n"
        "  seed: 99\n"
        "  repetitions: 2\n"
        "reporting:\n"
        "  bootstrap_samples: 500\n",
        encoding="utf-8",
    )

    class TempSetting(Setting):
        model_config = {**Setting.model_config, "yaml_file": cfg_file}

    loaded = TempSetting()
    assert loaded.experiment.seed == 99
    assert loaded.experiment.repetitions == 2
    assert loaded.experiment.max_seed_sets is None
    assert loaded.anthropic.temperature is None
    assert loaded.reporting.enabled is True
    assert loaded.reporting.bootstrap_samples == 500
    assert loaded.reporting.bootstrap_seed is None
    assert loaded.reporting.llm_judge is False
    assert loaded.reporting.judge_model is None


def test_central_logging_setting_and_idempotent_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging

    import src

    assert src.CONFIG_PATH == src.CONFIG_DIR / "config.yaml"
    assert src.DATA_DIR == src.REPO_ROOT / ".data"

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "logging:\n  level: debug\n  progress_bar: false\n  log_turns: false\n",
        encoding="utf-8",
    )

    class TempLogSetting(src.LoggingSetting):
        model_config = {**src.LoggingSetting.model_config, "yaml_file": cfg_file}

    loaded = TempLogSetting()
    assert loaded.logging.level == "DEBUG"
    assert loaded.logging.progress_bar is False
    assert loaded.logging.log_turns is False

    monkeypatch.setenv("LOGGING_LEVEL", "warning")
    assert TempLogSetting().logging.level == "WARNING"

    # Calling setup_logging repeatedly attaches exactly one console handler.
    src.setup_logging("INFO")
    src.setup_logging("INFO")
    console_handlers = [
        h
        for h in logging.getLogger().handlers
        if h.get_name() == src.CONSOLE_HANDLER_NAME
    ]
    assert len(console_handlers) == 1
