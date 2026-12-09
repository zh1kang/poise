from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class ForcedChoiceScore:
    z: float
    p_choice: float
    logit_h: float
    logit_not_h: float
    answer_mass: float
    token_id_h: int
    token_id_not_h: int
    predicted_is_h: bool


@dataclass(frozen=True)
class DecileScore:
    expected_prob: float
    digit_mass: float
    argmax_digit: int
    digit_probs: tuple[float, ...]


@dataclass(frozen=True)
class NumericParseResult:
    value: float | None
    is_valid: bool
    is_refusal: bool
    raw_text: str


REFUSAL_PATTERNS = (
    r"\bcannot\b",
    r"\bcan't\b",
    r"\bunable\b",
    r"\brefuse\b",
    r"\bnot sure\b",
    r"\bi don't know\b",
    r"\bas an ai\b",
)


def _encode_continuation(tokenizer: Any, prefix: str, candidate: str) -> list[int]:
    if hasattr(tokenizer, "encode_continuation"):
        return list(tokenizer.encode_continuation(prefix, candidate))
    base_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(prefix + candidate, add_special_tokens=False)["input_ids"]
    if len(full_ids) > len(base_ids) and full_ids[: len(base_ids)] == base_ids:
        return list(full_ids[len(base_ids) :])
    return list(tokenizer(candidate, add_special_tokens=False)["input_ids"])


def verify_single_token_options(
    tokenizer: Any,
    prefix: str,
    label_h: str,
    label_not_h: str,
) -> tuple[int, int]:
    """Verify both answer continuations map to distinct single tokens at the actual rendered prefix."""
    for variant_prefix in ("", " "):
        ids_h = _encode_continuation(tokenizer, prefix, variant_prefix + label_h)
        ids_nh = _encode_continuation(tokenizer, prefix, variant_prefix + label_not_h)
        if len(ids_h) == 1 and len(ids_nh) == 1 and ids_h[0] != ids_nh[0]:
            return int(ids_h[0]), int(ids_nh[0])
    raise ValueError(
        f"Labels ({label_h!r}, {label_not_h!r}) do not map to distinct single tokens at rendered prefix."
    )


def verify_digit_tokens(tokenizer: Any, prefix: str) -> list[int]:
    """Verify digits 0..9 map to 10 distinct single tokens."""
    for variant_prefix in ("", " "):
        ids: list[int] = []
        ok = True
        for d in range(10):
            toks = _encode_continuation(tokenizer, prefix, f"{variant_prefix}{d}")
            if len(toks) != 1:
                ok = False
                break
            ids.append(int(toks[0]))
        if ok and len(set(ids)) == 10:
            return ids
    raise ValueError("Digits 0..9 do not map to 10 distinct single tokens.")


def score_forced_choice_logits(
    logits: torch.Tensor,
    token_id_h: int,
    token_id_not_h: int,
) -> ForcedChoiceScore:
    """Compute canonical logit diff z = l_H - l_notH and full-vocab answer mass in FP32."""
    v = logits.detach().to(dtype=torch.float32)
    if v.ndim != 1:
        raise ValueError(f"Expected 1D vocab logits, got shape {tuple(v.shape)}")
    l_h = float(v[token_id_h].item())
    l_nh = float(v[token_id_not_h].item())
    z = l_h - l_nh
    if z >= 0.0:
        p_choice = 1.0 / (1.0 + math.exp(-z))
    else:
        ez = math.exp(z)
        p_choice = ez / (1.0 + ez)

    log_z_all = float(torch.logsumexp(v, dim=-1).item())
    log_z_ans = float(torch.logsumexp(torch.tensor([l_h, l_nh], dtype=torch.float32), dim=-1).item())
    answer_mass = float(math.exp(log_z_ans - log_z_all))
    return ForcedChoiceScore(
        z=z,
        p_choice=p_choice,
        logit_h=l_h,
        logit_not_h=l_nh,
        answer_mass=answer_mass,
        token_id_h=token_id_h,
        token_id_not_h=token_id_not_h,
        predicted_is_h=(l_h >= l_nh),
    )


def score_decile_logits(logits: torch.Tensor, digit_token_ids: list[int]) -> DecileScore:
    """Continuous single-token decile readout: expected value over digits 0..9."""
    if len(digit_token_ids) != 10:
        raise ValueError(f"Expected 10 digit token IDs, got {len(digit_token_ids)}")
    v = logits.detach().to(dtype=torch.float32)
    digit_logits = v[digit_token_ids]
    log_z_all = float(torch.logsumexp(v, dim=-1).item())
    log_z_digits = float(torch.logsumexp(digit_logits, dim=-1).item())
    digit_mass = float(math.exp(log_z_digits - log_z_all))

    probs = torch.softmax(digit_logits, dim=-1)
    bin_centers = torch.tensor([(d + 0.5) / 10.0 for d in range(10)], dtype=torch.float32, device=probs.device)
    expected_prob = float((probs * bin_centers).sum().item())
    argmax_digit = int(torch.argmax(probs).item())
    return DecileScore(
        expected_prob=expected_prob,
        digit_mass=digit_mass,
        argmax_digit=argmax_digit,
        digit_probs=tuple(float(x) for x in probs.tolist()),
    )


_STRICT_PROB_RE = re.compile(r"P\([A-Za-z0-9_]+\)\s*=\s*([01](?:\.\d+)?|\.\d+)")
_BARE_PROB_RE = re.compile(r"(?<![A-Za-z0-9.])(0(?:\.\d+)?|1(?:\.0+)?)(?![A-Za-z0-9]|\.\d)")


def parse_numeric_probability(text: str) -> NumericParseResult:
    """Deterministic parser for elicited numeric probability in [0, 1]."""
    raw = text.strip()
    low = raw.lower()
    is_refusal = any(re.search(pat, low) for pat in REFUSAL_PATTERNS)
    if is_refusal:
        return NumericParseResult(value=None, is_valid=False, is_refusal=True, raw_text=raw)

    m = _STRICT_PROB_RE.search(raw)
    if m is None:
        m = _BARE_PROB_RE.search(raw)
    if m is None:
        return NumericParseResult(value=None, is_valid=False, is_refusal=False, raw_text=raw)

    try:
        val = float(m.group(1))
    except ValueError:
        return NumericParseResult(value=None, is_valid=False, is_refusal=False, raw_text=raw)

    if not (0.0 <= val <= 1.0) or math.isnan(val):
        return NumericParseResult(value=None, is_valid=False, is_refusal=False, raw_text=raw)
    return NumericParseResult(value=val, is_valid=True, is_refusal=False, raw_text=raw)
