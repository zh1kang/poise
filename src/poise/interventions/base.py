from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from poise.config import sha256_json

ORACLE_TIERS = frozenset({"none", "preference_span", "counterfactual_prompt"})


@dataclass(frozen=True)
class InterventionSpec:
    name: str
    family: str
    oracle_tier: str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.oracle_tier not in ORACLE_TIERS:
            raise ValueError(f"Invalid oracle_tier {self.oracle_tier!r}; must be in {sorted(ORACLE_TIERS)}")

    @property
    def spec_hash(self) -> str:
        return sha256_json(asdict(self))[:16]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["spec_hash"] = self.spec_hash
        return d
