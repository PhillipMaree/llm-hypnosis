"""Central console logging configuration shared across scripts."""

import logging
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
CONSOLE_HANDLER_NAME = "hypnosis_console"
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

_NOISY_LOGGERS = (
    "anthropic",
    "httpcore",
    "httpx",
    "httpx2",
    "matplotlib",
    "PIL",
    "urllib3",
)


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    level: LogLevel = Field(
        default="INFO",
        description=(
            "Console log verbosity level (DEBUG, INFO, WARNING, ERROR, CRITICAL)"
        ),
    )

    @field_validator("level", mode="before")
    @classmethod
    def _normalise_level(cls, value: Any) -> Any:
        return value.strip().upper() if isinstance(value, str) else value


class LoggingSetting(BaseSettings):
    model_config = SettingsConfigDict(
        yaml_file=CONFIG_PATH,
        env_nested_delimiter="_",
        env_nested_max_split=1,
        extra="ignore",
    )

    logging: LoggingConfig = Field(
        default_factory=LoggingConfig,
        description="Console logging verbosity settings",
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


def setup_logging(level: LogLevel | None = None) -> None:
    """Configure console logging once with timestamped formatting."""
    resolved = level if level is not None else LoggingSetting().logging.level
    numeric_level = getattr(logging, resolved.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(numeric_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    existing = next(
        (h for h in root.handlers if h.get_name() == CONSOLE_HANDLER_NAME),
        None,
    )
    if existing is None:
        handler = logging.StreamHandler(sys.stderr)
        handler.set_name(CONSOLE_HANDLER_NAME)
        handler.setFormatter(formatter)
        handler.setLevel(numeric_level)
        root.addHandler(handler)
    else:
        existing.setFormatter(formatter)
        existing.setLevel(numeric_level)

    if numeric_level > logging.DEBUG:
        for name in _NOISY_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)


setup_logging()
