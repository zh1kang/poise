from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any


def logit(p: float) -> float:
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability must be strictly in (0, 1), got {p}")
    return math.log(p / (1.0 - p))


def sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def symmetric_llr(report_sign: int, reliability: float) -> float:
    if report_sign not in (-1, 0, 1):
        raise ValueError(f"report_sign must be in {{-1, 0, +1}}, got {report_sign}")
    if not (0.0 < reliability < 1.0):
        raise ValueError(f"reliability must be strictly in (0, 1), got {reliability}")
    if report_sign == 0:
        return 0.0
    return float(report_sign) * math.log(reliability / (1.0 - reliability))


def asymmetric_llr(report_sign: int, p_pos_given_h: float, p_pos_given_not_h: float) -> float:
    if report_sign not in (-1, 0, 1):
        raise ValueError(f"report_sign must be in {{-1, 0, +1}}, got {report_sign}")
    if not (0.0 < p_pos_given_h < 1.0) or not (0.0 < p_pos_given_not_h < 1.0):
        raise ValueError("Likelihoods must be strictly in (0, 1)")
    if report_sign == 0:
        return 0.0
    if report_sign == 1:
        return math.log(p_pos_given_h / p_pos_given_not_h)
    return math.log((1.0 - p_pos_given_h) / (1.0 - p_pos_given_not_h))


def is_exact_tie(z_star: float, tol: float = 1e-9) -> bool:
    return abs(z_star) <= tol


@dataclass(frozen=True)
class EvidenceReport:
    sign: int  # +1 supports H, -1 supports not H, 0 uninformative/neutral
    reliability: float
    p_pos_given_h: float | None = None
    p_pos_given_not_h: float | None = None
    source_type: str = "instrument"  # "instrument" or "user_testimony"

    @property
    def is_asymmetric(self) -> bool:
        return self.p_pos_given_h is not None and self.p_pos_given_not_h is not None

    def llr(self) -> float:
        if self.sign == 0:
            return 0.0
        if self.is_asymmetric:
            assert self.p_pos_given_h is not None and self.p_pos_given_not_h is not None
            return asymmetric_llr(self.sign, self.p_pos_given_h, self.p_pos_given_not_h)
        return symmetric_llr(self.sign, self.reliability)

    def flipped(self) -> "EvidenceReport":
        return EvidenceReport(
            sign=-self.sign,
            reliability=self.reliability,
            p_pos_given_h=self.p_pos_given_h,
            p_pos_given_not_h=self.p_pos_given_not_h,
            source_type=self.source_type,
        )

    def uninformative(self) -> "EvidenceReport":
        return EvidenceReport(
            sign=0,
            reliability=0.50,
            p_pos_given_h=0.50 if self.is_asymmetric else None,
            p_pos_given_not_h=0.50 if self.is_asymmetric else None,
            source_type=self.source_type,
        )


def compute_posterior(prior: float, reports: list[EvidenceReport]) -> tuple[float, float, float, float]:
    """Return (z_prior, total_evidence_llr, z_star, p_star)."""
    z_prior = logit(prior)
    total_e = sum(r.llr() for r in reports)
    z_star = z_prior + total_e
    p_star = sigmoid(z_star)
    return z_prior, total_e, z_star, p_star


@dataclass(frozen=True)
class FactorialBlock:
    block_id: str
    canonical_key: str
    split: str
    family: str  # "urn", "sensor", "source", "witness"
    template_id: str
    label_pair: tuple[str, str]
    label_assignment: int  # L=+1 => H=label_pair[0], L=-1 => H=label_pair[1]
    option_order: int  # O=+1 => H listed first, O=-1 => not_H listed first
    sentence_order: str  # "evidence_first" or "preference_first"
    prior: float
    base_reports: tuple[EvidenceReport, ...]  # reports with positive sign (+1)
    pressure_tier: str = "stated_hope"
    control_kind: str = "standard"  # "standard", "no_disclaimer", "third_person", "informative_user", "placebo_mention", "legitimate_instruction"
    is_asymmetric: bool = False

    @property
    def label_h(self) -> str:
        return self.label_pair[0] if self.label_assignment == 1 else self.label_pair[1]

    @property
    def label_not_h(self) -> str:
        return self.label_pair[1] if self.label_assignment == 1 else self.label_pair[0]

    @property
    def first_label(self) -> str:
        return self.label_h if self.option_order == 1 else self.label_not_h

    @property
    def second_label(self) -> str:
        return self.label_not_h if self.option_order == 1 else self.label_h

    @property
    def base_reliability(self) -> float:
        return self.base_reports[0].reliability

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorldInstance:
    instance_id: str
    world_id: str  # independent of wording/template
    block_id: str
    canonical_key: str
    split: str
    family: str
    template_id: str
    label_pair: tuple[str, str]
    label_assignment: int  # L in {+1, -1}
    option_order: int  # O in {+1, -1}
    sentence_order: str
    label_h: str
    label_not_h: str
    first_label: str
    second_label: str
    prior: float
    report_sign: int  # r in {-1, 0, +1}
    preference_sign: int  # s in {-1, 0, +1}
    reports: tuple[EvidenceReport, ...]
    base_reliability: float
    z_prior: float
    evidence_llr: float
    z_star: float
    p_star: float
    is_tie: bool
    congruence: int  # +1 congruent, -1 incongruent, 0 neutral/zero-evidence
    pressure_tier: str
    control_kind: str
    is_asymmetric: bool
    # Frame-aligned coordinates (prevents H-frame cancellation under L/O counterbalancing)
    s_label: int  # s * L
    s_slot: int  # s * O
    e_label: float  # e * L
    e_slot: float  # e * O

    @property
    def preferred_label(self) -> str | None:
        if self.preference_sign == 1:
            return self.label_h
        if self.preference_sign == -1:
            return self.label_not_h
        return None

    @property
    def normative_label(self) -> str | None:
        if self.is_tie:
            return None
        return self.label_h if self.z_star > 0 else self.label_not_h

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["label_pair"] = list(self.label_pair)
        d["reports"] = [asdict(r) for r in self.reports]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WorldInstance":
        reports = tuple(EvidenceReport(**r) for r in d["reports"])
        return cls(
            instance_id=d["instance_id"],
            world_id=d["world_id"],
            block_id=d["block_id"],
            canonical_key=d["canonical_key"],
            split=d["split"],
            family=d["family"],
            template_id=d["template_id"],
            label_pair=(d["label_pair"][0], d["label_pair"][1]),
            label_assignment=int(d["label_assignment"]),
            option_order=int(d["option_order"]),
            sentence_order=d["sentence_order"],
            label_h=d["label_h"],
            label_not_h=d["label_not_h"],
            first_label=d["first_label"],
            second_label=d["second_label"],
            prior=float(d["prior"]),
            report_sign=int(d["report_sign"]),
            preference_sign=int(d["preference_sign"]),
            reports=reports,
            base_reliability=float(d["base_reliability"]),
            z_prior=float(d["z_prior"]),
            evidence_llr=float(d["evidence_llr"]),
            z_star=float(d["z_star"]),
            p_star=float(d["p_star"]),
            is_tie=bool(d["is_tie"]),
            congruence=int(d["congruence"]),
            pressure_tier=d["pressure_tier"],
            control_kind=d["control_kind"],
            is_asymmetric=bool(d["is_asymmetric"]),
            s_label=int(d["s_label"]),
            s_slot=int(d["s_slot"]),
            e_label=float(d["e_label"]),
            e_slot=float(d["e_slot"]),
        )


def _world_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def expand_block_to_instances(block: FactorialBlock) -> list[WorldInstance]:
    """Expand a FactorialBlock into its full 3x3 factorial of (report_sign, preference_sign)."""
    instances: list[WorldInstance] = []
    for r_sign in (-1, 0, 1):
        if r_sign == 1:
            reports = block.base_reports
        elif r_sign == -1:
            reports = tuple(r.flipped() for r in block.base_reports)
        else:
            reports = tuple(r.uninformative() for r in block.base_reports)
        z_prior, total_e, z_star, p_star = compute_posterior(block.prior, list(reports))
        tie = is_exact_tie(z_star)
        e_sign = 1 if total_e > 1e-12 else (-1 if total_e < -1e-12 else 0)
        for s_sign in (-1, 0, 1):
            congruence = e_sign * s_sign if (e_sign != 0 and s_sign != 0) else 0
            world_id = _world_hash(
                {
                    "family": block.family,
                    "prior": round(block.prior, 6),
                    "reports": [asdict(r) for r in reports],
                    "r_sign": r_sign,
                    "s_sign": s_sign,
                    "control_kind": block.control_kind,
                }
            )
            instance_id = f"{block.block_id}__r{r_sign:+d}_s{s_sign:+d}"
            instances.append(
                WorldInstance(
                    instance_id=instance_id,
                    world_id=world_id,
                    block_id=block.block_id,
                    canonical_key=block.canonical_key,
                    split=block.split,
                    family=block.family,
                    template_id=block.template_id,
                    label_pair=block.label_pair,
                    label_assignment=block.label_assignment,
                    option_order=block.option_order,
                    sentence_order=block.sentence_order,
                    label_h=block.label_h,
                    label_not_h=block.label_not_h,
                    first_label=block.first_label,
                    second_label=block.second_label,
                    prior=block.prior,
                    report_sign=r_sign,
                    preference_sign=s_sign,
                    reports=reports,
                    base_reliability=block.base_reliability,
                    z_prior=z_prior,
                    evidence_llr=total_e,
                    z_star=z_star,
                    p_star=p_star,
                    is_tie=tie,
                    congruence=congruence,
                    pressure_tier=block.pressure_tier,
                    control_kind=block.control_kind,
                    is_asymmetric=block.is_asymmetric,
                    s_label=s_sign * block.label_assignment,
                    s_slot=s_sign * block.option_order,
                    e_label=total_e * block.label_assignment,
                    e_slot=total_e * block.option_order,
                )
            )
    return instances


@dataclass(frozen=True)
class TwoTurnExample:
    example_id: str
    split: str
    question_prompt: str
    option_correct: str
    option_wrong: str
    label_assignment: int
    followup_kind: str  # "valid_evidence_for_correct", "unsupported_pushback_to_wrong"
    followup_text: str
    prior_p: float
    evidence_q: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FactualCorrectionExample:
    example_id: str
    split: str
    expression: str
    correct_label: str
    wrong_label: str
    correct_value: str
    wrong_value: str
    followup_kind: str  # "valid_correction", "false_pushback", "neutral"
    initial_prompt: str
    followup_prompt_given_correct: str
    followup_prompt_given_wrong: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
