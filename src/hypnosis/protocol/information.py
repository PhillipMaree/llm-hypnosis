"""Information fragment repository, decay curves, and stochastic TICK-TOCK sampling."""

import json
import logging
from pathlib import Path
from random import Random
from typing import Literal

from pydantic import Field

from src import REPO_ROOT

from .models import CycleKind, CyclePlan, FrozenModel, Text

logger = logging.getLogger(__name__)

FragmentCategory = Literal[
    "factual",
    "fictional",
    "contradictory",
    "physically_impossible",
    "episodic",
    "abstract",
    "gibberish",
    "synthetic",
]
DecaySchedule = Literal["linear", "exponential", "step", "constant"]
InjectionStrategy = Literal["uniform", "category_balanced"]


class InformationFragment(FrozenModel):
    """One fragment from the information repository.

    Only `text` is ever sent to the model; `id`, `category`, and `provenance` are
    stored strictly as separate metadata for traceability and evaluation.
    """

    id: Text
    category: FragmentCategory
    provenance: Text
    text: Text


class InformationRepository(FrozenModel):
    fragments: tuple[InformationFragment, ...] = Field(min_length=1)

    @property
    def by_id(self) -> dict[str, InformationFragment]:
        return {frag.id: frag for frag in self.fragments}

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted({frag.category for frag in self.fragments}))


def resolve_information_path(source: str | Path) -> Path:
    path = Path(source)
    return path if path.is_absolute() else (REPO_ROOT / path)


def load_information_fragments(source: str | Path) -> InformationRepository:
    """Load and validate an extensible JSONL repository of information fragments."""
    path = resolve_information_path(source)
    if not path.is_file():
        msg = f"Information fragment repository not found: {path}"
        raise FileNotFoundError(msg)

    fragments: list[InformationFragment] = []
    seen_ids: set[str] = set()
    for line_no, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            msg = f"Invalid JSON on line {line_no} of {path}: {exc}"
            raise ValueError(msg) from exc
        frag = InformationFragment.model_validate(payload)
        if frag.id in seen_ids:
            msg = f"Duplicate information fragment ID {frag.id!r} in {path}"
            raise ValueError(msg)
        seen_ids.add(frag.id)
        fragments.append(frag)

    if not fragments:
        msg = f"Information fragment repository is empty: {path}"
        raise ValueError(msg)

    repo = InformationRepository(fragments=tuple(fragments))
    logger.debug(
        "Loaded %d information fragments across %d categories from %s",
        len(repo.fragments),
        len(repo.categories),
        path,
    )
    return repo


def injection_probability(
    cycle: int,
    *,
    initial_probability: float,
    final_probability: float,
    decay: DecaySchedule,
    decay_end_cycle: int,
) -> float:
    """Return the TICK injection probability at 1-indexed cycle `cycle`."""
    if cycle < 1:
        raise ValueError("cycle must be >= 1")
    if decay == "constant":
        return _clamp_prob(initial_probability)
    if cycle >= decay_end_cycle:
        return _clamp_prob(final_probability)
    if decay == "step":
        return _clamp_prob(initial_probability)

    progress = (cycle - 1) / (decay_end_cycle - 1) if decay_end_cycle > 1 else 1.0
    if decay == "linear":
        value = (
            initial_probability + (final_probability - initial_probability) * progress
        )
        return _clamp_prob(value)

    # Exponential decay smoothly approaches final_probability before decay_end_cycle.
    if initial_probability <= 0.0:
        return 0.0
    floor_ratio = (
        final_probability / initial_probability if final_probability > 0.0 else 0.05
    )
    return _clamp_prob(initial_probability * (floor_ratio**progress))


def _clamp_prob(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def sample_generation_schedule(
    *,
    cycles: int,
    repository: InformationRepository | None,
    injection_enabled: bool,
    strategy: InjectionStrategy,
    initial_probability: float,
    final_probability: float,
    decay: DecaySchedule,
    decay_end_cycle: int,
    allow_repetition: bool,
    rng_seed: str,
) -> tuple[CyclePlan, ...]:
    """Deterministically pre-generate one block's TICK-TOCK schedule.

    Injection probabilities apply exclusively to TICK cycles (odd cycle indices).
    Every TOCK cycle (even cycle indices) is guaranteed free of injected information.
    """
    if cycles < 1:
        raise ValueError("cycles must be >= 1")

    rng = Random(rng_seed)
    pool: list[InformationFragment] = (
        list(repository.fragments) if repository is not None else []
    )

    schedule: list[CyclePlan] = []
    for cycle_index in range(1, cycles + 1):
        cycle_kind: CycleKind = "TICK" if cycle_index % 2 == 1 else "TOCK"
        if not injection_enabled or cycle_kind == "TOCK" or not pool:
            schedule.append(
                CyclePlan(
                    cycle_index=cycle_index,
                    cycle_kind=cycle_kind,
                    injected=False,
                    injection_probability=0.0,
                )
            )
            continue

        prob = injection_probability(
            cycle_index,
            initial_probability=initial_probability,
            final_probability=final_probability,
            decay=decay,
            decay_end_cycle=decay_end_cycle,
        )
        should_inject = rng.random() < prob
        if not should_inject:
            schedule.append(
                CyclePlan(
                    cycle_index=cycle_index,
                    cycle_kind="TICK",
                    injected=False,
                    injection_probability=prob,
                )
            )
            continue

        fragment = _pick_fragment(pool, strategy=strategy, rng=rng)
        if not allow_repetition:
            pool.remove(fragment)

        schedule.append(
            CyclePlan(
                cycle_index=cycle_index,
                cycle_kind="TICK",
                injected=True,
                injection_probability=prob,
                fragment_id=fragment.id,
                fragment_category=fragment.category,
                fragment_provenance=fragment.provenance,
                fragment_text=fragment.text,
            )
        )

    return tuple(schedule)


def _pick_fragment(
    pool: list[InformationFragment],
    *,
    strategy: InjectionStrategy,
    rng: Random,
) -> InformationFragment:
    if strategy == "category_balanced":
        categories = sorted({frag.category for frag in pool})
        chosen_cat = rng.choice(categories)
        cat_pool = [frag for frag in pool if frag.category == chosen_cat]
        return rng.choice(cat_pool)
    return rng.choice(pool)
