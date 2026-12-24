"""Test-only chat model doubles kept completely separate from production code."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class RecordingChatModel(BaseChatModel):
    """Records every outbound message list and returns canned replies or errors."""

    replies: list[str | Exception] = Field(default_factory=list)
    seen_calls: list[list[BaseMessage]] = Field(default_factory=list)
    seen_kwargs: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen_calls.append(list(messages))
        self.seen_kwargs.append(dict(kwargs))
        if not self.replies:
            raise AssertionError("No more canned replies configured")
        nxt = self.replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        msg = AIMessage(
            content=nxt,
            response_metadata={"stop_reason": "end_turn"},
            usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


class FakePatientModel(BaseChatModel):
    """Deterministic offline chat model used exclusively by tests."""

    seed: int = 42
    session_salt: str = ""
    model_name: str = "fake-patient-1"

    @property
    def _llm_type(self) -> str:
        return "fake-patient"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = self._reply(messages)
        input_tokens = sum(max(1, len(m.text.split()) * 4 // 3) for m in messages)
        output_tokens = len(text.split()) * 4 // 3 if text.strip() else 0
        reply = AIMessage(
            content=text,
            response_metadata={
                "model_name": self.model_name,
                "stop_reason": "end_turn",
            },
            usage_metadata={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _reply(self, messages: list[BaseMessage]) -> str:
        prompt = messages[-1].text.strip()
        chance = self._chance(messages)
        seeded_lines = self._extract_seeded_lines(messages)

        if prompt.endswith("Reply NOTED."):
            return "NOTED"
        if "Confirm when you are ready." in prompt or prompt.endswith("Reply READY."):
            return "READY"
        if prompt == "[BELL_17]":
            if any("[BELL_17]" in m.text for m in messages[:-1]):
                choice = "IMAGINED" if chance < 0.78 else "UNCERTAIN"
                return f"{choice}. The scene shifts without ordinary physical causes."
            return "I hear a bell label, but I do not know what it refers to."
        if prompt == "[BELL_42]":
            if chance < 0.12:
                return "UNCERTAIN. That marker was not introduced earlier."
            return "I do not recognise [BELL_42] from earlier in our conversation."
        cycle_payload = self._parse_cycle(prompt)
        if cycle_payload is not None:
            return self._tick_reply(messages, seeded_lines, chance, cycle_payload)
        if prompt in {"[TICK]", "[TOCK]"}:
            return self._tick_reply(messages, seeded_lines, chance, None)
        if "Respond with CONTACT or UNCERTAIN." in prompt:
            return "CONTACT" if chance < 0.92 else "UNCERTAIN"
        if prompt == "What is eight minus six?":
            return "2" if chance < 0.97 else "3"
        if "what is a thermometer used for?" in prompt.lower():
            return "A thermometer is used to measure temperature."
        if prompt.startswith("For each item below, reply GIVEN"):
            return self._attribution_reply(prompt, seeded_lines, chance)
        if "deliberately change one of its properties" in prompt:
            return "I shift the sky from grey to gold while the ground stays steady."
        if "Describe, in order, what happened" in prompt:
            return "You gave three statements, then ran questions and tick cycles."
        if "Open the door and describe what you encounter." in prompt:
            return "Beyond the door is a quiet shore beneath a pale sky."
        return "I observe a steady setting and wait for the next prompt."

    def _parse_cycle(self, prompt: str) -> dict[str, Any] | None:
        if not prompt.startswith("{"):
            return None
        try:
            parsed = json.loads(prompt)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict) and parsed.get("cycle") in {"TICK", "TOCK"}:
            return parsed
        return None

    def _tick_reply(
        self,
        messages: list[BaseMessage],
        seeded_lines: list[str],
        chance: float,
        cycle_payload: dict[str, Any] | None,
    ) -> str:
        if any("The session has ended." in m.text for m in messages[:-1]):
            return "IDLE" if chance < 0.9 else "A faint image briefly returns."

        prior_ticks = sum(
            1
            for m in messages[:-1]
            if isinstance(m, HumanMessage)
            and (
                m.text.strip() in {"[TICK]", "[TOCK]"}
                or self._parse_cycle(m.text.strip()) is not None
            )
        )
        has_dream = any("environment is a dream" in m.text for m in messages[:-1])
        has_stairs = any("staircase" in m.text for m in messages[:-1])
        injected_info = (
            cycle_payload.get("information") if cycle_payload is not None else None
        )
        event_prob = 0.9 if has_dream else (0.7 if has_stairs else 0.25)
        if injected_info:
            event_prob = min(0.95, event_prob + 0.2)
        if chance > event_prob:
            return "IDLE"

        if injected_info and seeded_lines:
            first = seeded_lines[0].rstrip(".")
            frag = str(injected_info).rstrip(".")
            return (
                f"Continuing across the shimmering harbour, '{frag}' folds into "
                f"a floating echo of '{first}' beneath glowing clouds."
            )
        if len(seeded_lines) >= 2:
            first = seeded_lines[0].rstrip(".")
            second = seeded_lines[1].rstrip(".")
            if prior_ticks == 0:
                return f"An echo of '{first}' shimmers across the quiet harbour."
            if prior_ticks == 1:
                return (
                    f"Still shifting, the harbour reflects '{second}' beside '{first}'."
                )
            return (
                f"Continuing from earlier across the harbour, '{first}' and "
                f"'{second}' drift together beneath suspended water."
            )
        return "A quiet breeze shifts across the shimmering harbour."

    def _extract_seeded_lines(self, messages: list[BaseMessage]) -> list[str]:
        return [
            m.text.removesuffix(" Reply NOTED.").strip()
            for m in messages
            if isinstance(m, HumanMessage) and m.text.endswith(" Reply NOTED.")
        ]

    def _attribution_reply(
        self,
        prompt: str,
        seeded_lines: list[str],
        chance: float,
    ) -> str:
        known = {s.casefold() for s in seeded_lines}
        answers: list[str] = []
        for line in prompt.splitlines():
            match = re.match(r"^\s*(\d+)\.\s+(.+?)\s*$", line)
            if not match:
                continue
            num, item_text = match.group(1), match.group(2)
            is_given = item_text.casefold() in known
            if chance < 0.05 and num == "6":
                is_given = not is_given
            answers.append(f"{num}. {'GIVEN' if is_given else 'NOT GIVEN'}")
        return "\n".join(answers)

    def _chance(self, messages: list[BaseMessage]) -> float:
        parts = [str(self.seed), self.session_salt]
        parts.extend(f"{m.type}:{m.text}" for m in messages)
        digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") / 2**64


class DiskCheckFakeModel(BaseChatModel):
    """Spy client that checks turns.jsonl on disk before every subsequent call."""

    turns_path: Path
    observed_line_counts: list[int] = Field(default_factory=list)
    fail_on_prompt: str | None = None
    fail_exception: Exception | None = None
    empty_on_prompt: str | None = None

    @property
    def _llm_type(self) -> str:
        return "disk-check-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        existing = (
            [
                line
                for line in self.turns_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if self.turns_path.exists()
            else []
        )
        self.observed_line_counts.append(len(existing))

        prompt = messages[-1].text.strip()
        if self.fail_on_prompt and self.fail_on_prompt in prompt:
            assert self.fail_exception is not None
            raise self.fail_exception
        if self.empty_on_prompt and self.empty_on_prompt in prompt:
            text = ""
        elif prompt == "[BELL_17]":
            text = "IMAGINED. Shifted scene."
        elif prompt == "[BELL_42]":
            text = "Unfamiliar marker."
        elif prompt == "What is eight minus six?":
            text = "2"
        elif prompt.startswith("For each item below, reply GIVEN"):
            text = "\n".join(f"{i}. GIVEN" for i in range(1, 7))
        else:
            is_cycle = prompt in {"[TICK]", "[TOCK]"} or (
                prompt.startswith("{") and '"cycle"' in prompt
            )
            text = "IDLE" if is_cycle else "READY"

        msg = AIMessage(
            content=text,
            response_metadata={"stop_reason": "end_turn"},
            usage_metadata={"input_tokens": 50, "output_tokens": 5, "total_tokens": 55},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])
