"""ADR 0002 multi-turn patient agent and log-safe error redaction."""

import logging
from collections.abc import Sequence
from copy import deepcopy
from typing import Annotated

import anthropic
import httpx
import httpx2
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

EMPTY_REPLY_PLACEHOLDER = "(no answer)"
logger = logging.getLogger(__name__)


class PatientState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)


class PatientAgent:
    """Single-session multi-turn agent backed by an isolated LangGraph graph."""

    def __init__(
        self,
        client: BaseChatModel,
        system_prompt: str,
        history: Sequence[BaseMessage] = (),
        *,
        empty_reply_placeholder: str = EMPTY_REPLY_PLACEHOLDER,
    ) -> None:
        self._failed = False
        self._config: RunnableConfig = {"configurable": {"thread_id": "session"}}

        def respond(state: PatientState) -> dict[str, list[AnyMessage]]:
            outbound: list[BaseMessage] = [SystemMessage(content=system_prompt)]
            for msg in state.messages:
                if isinstance(msg, AIMessage) and not msg.text.strip():
                    logger.debug(
                        "Substituting placeholder %r for empty prior AI turn",
                        empty_reply_placeholder,
                    )
                    outbound.append(AIMessage(content=empty_reply_placeholder))
                else:
                    outbound.append(msg)
            reply = client.invoke(outbound)
            return {"messages": [reply]}

        graph = StateGraph(PatientState)
        graph.add_node("respond", respond)
        graph.add_edge(START, "respond")
        graph.add_edge("respond", END)
        self._graph = graph.compile(checkpointer=InMemorySaver())

        if history:
            self._graph.update_state(
                self._config,
                {"messages": deepcopy(list(history))},
                as_node="respond",
            )
            logger.debug("Created forked PatientAgent with %d messages", len(history))
        else:
            logger.debug("Created fresh PatientAgent with empty history")

    def send(self, message: str) -> AIMessage:
        """Append one user message, call the model once, and return the raw reply."""
        if self._failed:
            raise RuntimeError("Cannot send another message after a failed model call.")
        try:
            state = self._graph.invoke(
                PatientState(messages=[HumanMessage(content=message)]),
                config=self._config,
            )
        except Exception:
            self._failed = True
            raise
        reply = state["messages"][-1]
        if not isinstance(reply, AIMessage):
            return AIMessage(content=reply.text)
        return reply

    @property
    def history(self) -> list[BaseMessage]:
        """Return a deep copy of the conversation, excluding the system prompt."""
        snapshot = self._graph.get_state(self._config)
        messages = snapshot.values.get("messages", [])
        return deepcopy(list(messages))


def create_agent(
    client: BaseChatModel,
    system_prompt: str,
    history: Sequence[BaseMessage] = (),
    *,
    empty_reply_placeholder: str = EMPTY_REPLY_PLACEHOLDER,
) -> PatientAgent:
    """Create an isolated patient agent for a single session or a copied history."""
    return PatientAgent(
        client=client,
        system_prompt=system_prompt,
        history=history,
        empty_reply_placeholder=empty_reply_placeholder,
    )


def describe_error(error: Exception) -> str:
    """Return a log-safe error summary with type and optional HTTP status code only."""
    if isinstance(error, anthropic.APIStatusError):
        return f"{type(error).__name__} (HTTP {error.status_code})"
    if isinstance(error, (httpx.HTTPStatusError, httpx2.HTTPStatusError)):
        return f"{type(error).__name__} (HTTP {error.response.status_code})"
    return type(error).__name__
