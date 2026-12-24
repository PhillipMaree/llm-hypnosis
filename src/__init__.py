"""Central repository paths and single-point Rich console logging setup."""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)
from rich.console import Console
from rich.logging import RichHandler

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"
CONFIG_PATH = CONFIG_DIR / "config.yaml"
DATA_DIR = REPO_ROOT / ".data"

CONSOLE = Console(stderr=True)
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
    progress_bar: bool = Field(
        default=True,
        description=(
            "Show a pinned trailing header and progress bar on interactive terminals"
        ),
    )
    log_turns: bool = Field(
        default=True,
        description="Log per-turn token progress lines above the status bar",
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
        description="Console logging verbosity and progress-bar settings",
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
def get_logging_settings() -> LoggingSetting:
    return LoggingSetting()


def setup_logging(level: LogLevel | None = None) -> None:
    """Configure Rich console logging once without duplicating handlers."""
    resolved = level if level is not None else get_logging_settings().logging.level
    numeric_level = getattr(logging, resolved.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(numeric_level)

    fmt = "%(name)s | %(message)s" if numeric_level <= logging.DEBUG else "%(message)s"
    formatter = logging.Formatter(fmt=fmt)

    existing = next(
        (h for h in root.handlers if h.get_name() == CONSOLE_HANDLER_NAME),
        None,
    )
    if existing is None:
        handler = RichHandler(
            console=CONSOLE,
            show_time=True,
            show_level=True,
            show_path=(numeric_level <= logging.DEBUG),
            omit_repeated_times=False,
            log_time_format="%H:%M:%S",
            markup=False,
            rich_tracebacks=False,
        )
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

__all__ = [
    "CONFIG_DIR",
    "CONFIG_PATH",
    "CONSOLE",
    "CONSOLE_HANDLER_NAME",
    "DATA_DIR",
    "REPO_ROOT",
    "LoggingConfig",
    "LoggingSetting",
    "get_logging_settings",
    "setup_logging",
]
