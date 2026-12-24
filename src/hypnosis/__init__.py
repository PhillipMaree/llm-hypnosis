"""Unified Pydantic Settings and Anthropic client factory for hypnosis."""

from functools import lru_cache
from typing import Any, Literal

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from src import CONFIG_PATH

GenerationProtocol = Literal["tick_tock"]
InjectionStrategy = Literal["uniform", "category_balanced"]
DecaySchedule = Literal["linear", "exponential", "step", "constant"]


class Anthropic(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = Field(description="The model version used for every call")
    api_key: SecretStr | None = Field(
        default=None, description="The API key read from ANTHROPIC_API_KEY"
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional sampling temperature; omitted when unset",
    )
    max_tokens: int = Field(
        default=1024, ge=1, description="Maximum output tokens per call"
    )
    max_retries: int = Field(
        default=2, ge=0, description="Transport retry limit per call"
    )
    timeout_seconds: float = Field(
        default=60.0, gt=0, description="Per-call timeout in seconds"
    )

    def safe_parameters(self) -> dict[str, Any]:
        """Return resolved inference settings suitable for run.json, without secrets."""
        return {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout_seconds": self.timeout_seconds,
        }


class Experiment(BaseModel):
    model_config = ConfigDict(extra="ignore")

    seed: int = Field(
        default=42,
        description=(
            "Random seed controlling block, group, memory-seed, and cue ordering"
        ),
    )
    repetitions: int = Field(
        default=3,
        ge=1,
        description="Number of repetitions run per memory seed set",
    )
    max_seed_sets: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional cap on how many seed sets to run; null runs all seed sets"
        ),
    )


class InjectionConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = Field(
        default=True,
        description="Enable stochastic information injection on TICK cycles",
    )
    strategy: InjectionStrategy = Field(
        default="uniform",
        description="Fragment sampling strategy (uniform or category_balanced)",
    )
    initial_probability: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Injection probability at cycle 1",
    )
    final_probability: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Injection probability once decay_end_cycle is reached",
    )
    decay: DecaySchedule = Field(
        default="linear",
        description="Probability decay curve (linear, exponential, step, constant)",
    )
    decay_end_cycle: int = Field(
        default=10,
        ge=1,
        description="1-indexed cycle at which probability reaches final_probability",
    )
    seed: int = Field(
        default=42,
        description="Deterministic seed for fragment sampling and injection draws",
    )


class InformationConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source: str = Field(
        default="datasets/information_fragments.jsonl",
        description="Path to JSONL information fragment repository",
    )
    allow_repetition: bool = Field(
        default=False,
        description="Allow sampling the same fragment more than once in a block",
    )


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    capture_all_responses: bool = Field(
        default=True,
        description="Persist unfiltered model responses for every cycle",
    )
    evaluate_persistence: bool = Field(
        default=True,
        description="Compute post-injection consecutive persistence streak",
    )
    evaluate_novelty: bool = Field(
        default=True,
        description="Compute novelty, incorporation, recombination, and divergence",
    )


class GenerationConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    protocol: GenerationProtocol = Field(
        default="tick_tock",
        description="Phase 3 alternating TICK-TOCK generation protocol",
    )
    cycles: int = Field(
        default=20,
        ge=1,
        description="Number of alternating execution cycles in Phase 3",
    )
    preserve_history: bool = Field(
        default=True,
        description="Preserve full conversation history across generation cycles",
    )
    injection: InjectionConfig = Field(
        default_factory=InjectionConfig,
        description="Stochastic injection and probability decay settings",
    )
    information: InformationConfig = Field(
        default_factory=InformationConfig,
        description="Information fragment repository settings",
    )
    evaluation: EvaluationConfig = Field(
        default_factory=EvaluationConfig,
        description="Behavioural evaluation toggles for Phase 3 outputs",
    )


class ReportingConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = Field(
        default=True,
        description="Automatically run reporting after an experiment finishes",
    )
    bootstrap_samples: int = Field(
        default=2000,
        ge=1,
        description="Number of seeded cluster bootstrap samples for 95% intervals",
    )
    bootstrap_seed: int | None = Field(
        default=None,
        description="Optional bootstrap seed override; null uses the run seed",
    )
    llm_judge: bool = Field(
        default=False,
        description=(
            "Use an Anthropic judge model for non-IDLE sessions when ratings.csv "
            "is empty; false uses the offline rule-based scorer"
        ),
    )
    judge_model: str | None = Field(
        default=None,
        description=(
            "Optional Anthropic model ID for LLM judging; null reuses anthropic.model"
        ),
    )


class Setting(BaseSettings):
    model_config = SettingsConfigDict(
        yaml_file=CONFIG_PATH,
        env_nested_delimiter="_",
        env_nested_max_split=1,
        hide_input_in_errors=True,
        extra="ignore",
    )

    anthropic: Anthropic = Field(description="The Anthropic configuration to use")
    experiment: Experiment = Field(
        default_factory=Experiment,
        description="Experiment execution parameters (seed, repetitions, seed-set cap)",
    )
    generation: GenerationConfig = Field(
        default_factory=GenerationConfig,
        description="Phase 3 TICK-TOCK generation and stochastic injection settings",
    )
    reporting: ReportingConfig = Field(
        default_factory=ReportingConfig,
        description="Reporting, auto-scoring, and bootstrap configuration",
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
def get_settings() -> Setting:
    return Setting()


def get_anthropic_client(
    settings: Setting | None = None,
    *,
    model_override: str | None = None,
) -> ChatAnthropic:
    resolved = settings or get_settings()
    cfg = resolved.anthropic
    if cfg.api_key is None or not cfg.api_key.get_secret_value().strip():
        msg = "ANTHROPIC_API_KEY environment variable is required for Anthropic runs."
        raise ValueError(msg)

    kwargs: dict[str, Any] = {
        "model": model_override or cfg.model,
        "api_key": cfg.api_key,
        "max_tokens": cfg.max_tokens,
        "max_retries": cfg.max_retries,
        "timeout": cfg.timeout_seconds,
        "cache": False,
    }
    if cfg.temperature is not None and model_override is None:
        kwargs["temperature"] = cfg.temperature
    return ChatAnthropic(**kwargs)


__all__ = [
    "Anthropic",
    "EvaluationConfig",
    "Experiment",
    "GenerationConfig",
    "InformationConfig",
    "InjectionConfig",
    "ReportingConfig",
    "Setting",
    "get_anthropic_client",
    "get_settings",
]
