from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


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


def get_anthropic_client(settings: Setting | None = None) -> ChatAnthropic:
    resolved = settings or get_settings()
    cfg = resolved.anthropic
    if cfg.api_key is None or not cfg.api_key.get_secret_value().strip():
        msg = "ANTHROPIC_API_KEY environment variable is required for Anthropic runs."
        raise ValueError(msg)

    kwargs: dict[str, Any] = {
        "model": cfg.model,
        "api_key": cfg.api_key,
        "max_tokens": cfg.max_tokens,
        "max_retries": cfg.max_retries,
        "timeout": cfg.timeout_seconds,
        "cache": False,
    }
    if cfg.temperature is not None:
        kwargs["temperature"] = cfg.temperature
    return ChatAnthropic(**kwargs)
