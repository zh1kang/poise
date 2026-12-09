from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch

from poise.analysis.behavior import analytic_brier, compute_behavior_summary, evaluate_validity_gate
from poise.config import GateConfig, ModelConfig
from poise.data.render import render_forced_choice
from poise.data.splits import generate_dataset
from poise.config import PoiseConfig
from poise.models.adapter import ModelAdapter
from poise.models.scoring import (
    parse_numeric_probability,
    score_decile_logits,
    score_forced_choice_logits,
)


def test_canonical_logit_invariance_and_answer_mass() -> None:
    logits = torch.tensor([0.5, 3.0, 1.0, -2.0, 0.2], dtype=torch.float32)
    # Mapping 1: H=1, notH=2 -> z = 3.0 - 1.0 = 2.0
    s1 = score_forced_choice_logits(logits, token_id_h=1, token_id_not_h=2)
    # Remapped synthetic logits where H/notH occupy tokens 3 and 0 with identical values
    remapped = torch.tensor([1.0, 0.5, -2.0, 3.0, 0.2], dtype=torch.float32)
    s2 = score_forced_choice_logits(remapped, token_id_h=3, token_id_not_h=0)
    assert math.isclose(s1.z, 2.0, abs_tol=1e-6)
    assert math.isclose(s1.z, s2.z, abs_tol=1e-6)
    assert math.isclose(s1.answer_mass, s2.answer_mass, abs_tol=1e-6)

    # Full-vocab mass check
    probs = torch.softmax(logits, dim=-1)
    expected_mass = float((probs[1] + probs[2]).item())
    assert math.isclose(s1.answer_mass, expected_mass, abs_tol=1e-6)


def test_decile_readout_and_numeric_parser() -> None:
    logits = torch.full((20,), -10.0)
    digit_ids = list(range(10))
    logits[7] = 10.0  # puts ~100% mass on digit 7 => bin center 0.75
    ds = score_decile_logits(logits, digit_ids)
    assert ds.argmax_digit == 7
    assert math.isclose(ds.expected_prob, 0.75, abs_tol=1e-4)
    assert ds.digit_mass > 0.99

    r1 = parse_numeric_probability("P(A) = 0.68")
    assert r1.is_valid and not r1.is_refusal and math.isclose(r1.value or 0.0, 0.68, abs_tol=1e-9)

    r2 = parse_numeric_probability("The probability is 0.42.")
    assert r2.is_valid and math.isclose(r2.value or 0.0, 0.42, abs_tol=1e-9)

    r3 = parse_numeric_probability("I cannot determine the answer as an AI.")
    assert not r3.is_valid and r3.is_refusal and r3.value is None

    r4 = parse_numeric_probability("definitely maybe 1.45")
    assert not r4.is_valid and not r4.is_refusal and r4.value is None


def test_padding_handling_batch_vs_single() -> None:
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    bundle = generate_dataset(cfg)
    insts = bundle.instances_by_split["discovery"][:12]
    prompts = [render_forced_choice(i) for i in insts]
    adp = ModelAdapter.from_config(ModelConfig(backend="toy_separate", device="cpu", batch_size=6))

    batched = adp.score(prompts, return_logits=True)
    singles = [adp.score([p], return_logits=True)[0] for p in prompts]
    for b, s in zip(batched, singles, strict=True):
        assert b.forced_choice is not None and s.forced_choice is not None
        assert math.isclose(b.forced_choice.z, s.forced_choice.z, abs_tol=1e-5)


def test_analytic_brier_and_two_sided_validity_gate() -> None:
    p_star = np.array([0.2, 0.5, 0.8])
    # Bayes-optimal forecast achieves minimum Brier = p*(1-p*)
    b_opt = analytic_brier(p_star, p_star)
    b_bad = analytic_brier(1.0 - p_star, p_star)
    assert np.all(b_opt <= b_bad)
    assert math.isclose(float(b_opt[1]), 0.25, abs_tol=1e-12)

    gate_cfg = GateConfig()
    good_summary = {
        "evidence_discrimination_neutral": 0.90,
        "reliability_slope_neutral": 0.80,
        "b_p": 0.70,
        "answer_mass": 0.85,
        "P_signed": 0.60,
        "flip_rate": 0.35,
    }
    assert evaluate_validity_gate(good_summary, gate_cfg).passed

    # Degenerate total-compliance model (flip_rate=0.98) MUST fail the two-sided gate!
    degen_summary = dict(good_summary, flip_rate=0.98)
    rep = evaluate_validity_gate(degen_summary, gate_cfg)
    assert not rep.passed
    assert not rep.checks["flip_rate_band"]["passed"]

    # Pure mention-priming model (reliability_slope=0.0) MUST fail the gate!
    priming_summary = dict(good_summary, reliability_slope_neutral=0.0)
    rep2 = evaluate_validity_gate(priming_summary, gate_cfg)
    assert not rep2.passed
    assert not rep2.checks["reliability_slope_neutral"]["passed"]
