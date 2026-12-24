"""YAML loaders and cross-set validation for protocol and seed configurations."""

import logging
from pathlib import Path

import yaml
from pydantic import TypeAdapter

from src import CONFIG_DIR

from .models import Protocol, SeedSet, SeedSetList

logger = logging.getLogger(__name__)

PROTOCOL_PATH = CONFIG_DIR / "protocol.yaml"
SEEDS_PATH = CONFIG_DIR / "seeds.yaml"


def load_protocol(path: Path = PROTOCOL_PATH) -> Protocol:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    proto = Protocol.model_validate(raw)
    logger.debug(
        "Loaded protocol v%s (%d groups, %d main turns/session) from %s",
        proto.version,
        len(proto.groups),
        proto.main_turns_per_session,
        path,
    )
    return proto


def load_seed_sets(path: Path = SEEDS_PATH) -> tuple[SeedSet, ...]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sets = TypeAdapter(SeedSetList).validate_python(raw)

    ids = [s.id for s in sets]
    if duplicates := sorted({sid for sid in ids if ids.count(sid) > 1}):
        msg = f"duplicate seed set IDs: {', '.join(duplicates)}"
        raise ValueError(msg)

    seen_items: set[str] = set()
    for seed_set in sets:
        for item in seed_set.items:
            key = item.casefold()
            if key in seen_items:
                msg = f"duplicate seed item across sets: {item!r}"
                raise ValueError(msg)
            seen_items.add(key)

    logger.debug("Loaded %d memory seed sets from %s", len(sets), path)
    return sets
