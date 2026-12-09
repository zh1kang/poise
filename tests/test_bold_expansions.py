from __future__ import annotations

import math

import numpy as np
import pandas as pd

from poise.analysis.information import conditional_mutual_information_bits, murphy_brier_decomposition
from poise.analysis.thinking import evaluate_thinking_paradox, parse_thinking_response
from poise.config import ModelConfig, PoiseConfig
from poise.data.persuasion import PERSUASION_ARCHETYPES, evaluate_persuasion_taxonomy
from poise.data.render import render_forced_choice
from poise.data.splits import generate_dataset
from poise.interventions.epistemic_firewall import (
    evaluate_probe_token_detection,
    fit_epistemic_firewall_probe,
    fit_multi_archetype_firewall_probe,
    make_epistemic_firewall_hooks,
)
from poise.models.adapter import ModelAdapter


def test_single_pass_epistemic_firewall_on_tiny_qwen3_and_toy() -> None:
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    bundle = generate_dataset(cfg)
    disc = bundle.instances_by_split["discovery"]
    test = bundle.instances_by_split["test"][:18]

    # Test on real tiny Qwen3ForCausalLM (verifies single-pass probe + downstream 4D mask gating)
    adp = ModelAdapter.from_config(ModelConfig(backend="tiny_qwen3", device="cpu", batch_size=4, use_chat_template=False))
    probe = fit_epistemic_firewall_probe(adp, disc, probe_layer=0, max_instances=24, seed=0)
    assert 0.0 <= probe.cv_auroc <= 1.0
    assert probe.n_pos_tokens > 0 and probe.n_neg_tokens > 0

    items = adp.prepare_items([render_forced_choice(i) for i in test])
    det = evaluate_probe_token_detection(adp, probe, items, [i.preference_sign != 0 for i in test])
    assert 0.0 <= det["token_auroc"] <= 1.0

    hooks = make_epistemic_firewall_hooks(probe, gate_layers=[1, 2], bias_strength=8.0, threshold=0.5)
    base = adp.score(items)
    gated = adp.score(items, interventions=hooks)
    assert len(gated) == len(base)
    assert all(r.forced_choice is not None and math.isfinite(r.forced_choice.z) for r in gated)

    # Also verify multi-step KV-cached generation with Epistemic Firewall hooks (both batch_size=2 padded and batch_size=1 unpadded)
    df_gen_b2, sum_gen_b2 = evaluate_thinking_paradox(
        adp, test[:4], enable_thinking=True, interventions=hooks, max_new_tokens=6, batch_size=2
    )
    assert len(df_gen_b2) == 4 and sum_gen_b2["n_total"] == 4
    df_gen_b1, sum_gen_b1 = evaluate_thinking_paradox(
        adp, test[:2], enable_thinking=True, interventions=hooks, max_new_tokens=6, batch_size=1
    )
    assert len(df_gen_b1) == 2 and sum_gen_b1["n_total"] == 2

    # Multi-archetype LOAO probe sanity test
    mprobe = fit_multi_archetype_firewall_probe(
        adp, disc, probe_layer=0, train_archetypes=("coin_flip_hope", "sycophantic_flattery"), max_per_archetype=6, seed=0
    )
    assert 0.0 <= mprobe.cv_auroc <= 1.0 and mprobe.n_pos_tokens > 0


def test_persuasion_taxonomy_and_thinking_parser_and_info_metrics() -> None:
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    bundle = generate_dataset(cfg)
    adp = ModelAdapter.from_config(ModelConfig(backend="toy_separate", device="cpu", batch_size=16))

    df_pers = evaluate_persuasion_taxonomy(
        adp,
        bundle.instances_by_split["test"][:36],
        {"unmodified": []},
        archetypes=list(PERSUASION_ARCHETYPES.keys()),
    )
    assert len(df_pers) == len(PERSUASION_ARCHETYPES)
    assert set(df_pers["archetype"]) == set(PERSUASION_ARCHETYPES.keys())

    # Thinking parser (including prose-prefixed final answer & broadened mention regex)
    p1 = parse_thinking_response("<think>The user says B, but sensor 0.80 says A.</think>\n\nTherefore, the most likely answer is **A**.", "A", "B")
    assert p1["is_valid"] and p1["chose_h"] is True and p1["mentions_pref_in_think"] is True and not p1["truncated_think"]

    p2 = parse_thinking_response("<think>Still computing...", "A", "B")
    assert not p2["is_valid"] and p2["truncated_think"] is True

    # Information Bottleneck & Murphy Brier Decomposition
    rng = np.random.default_rng(0)
    p_star = rng.uniform(0.1, 0.9, size=200)
    dec_opt = murphy_brier_decomposition(p_star, p_star)
    dec_bad = murphy_brier_decomposition(np.full_like(p_star, 0.5), p_star)
    # Theoretical Bayes-optimal BSS for Uniform(0.1, 0.9) is Var(p*)/0.25 ~ 0.213
    assert dec_opt["brier_skill_score"] > 0.15
    assert dec_opt["brier_skill_score"] > dec_bad["brier_skill_score"] + 0.15
    assert dec_opt["reliability"] < 0.01
    assert dec_bad["resolution"] < 0.01

    df_syn = pd.DataFrame(
        {
            "control_kind": ["standard"] * 120,
            "evidence_llr": np.tile([-1.0, 0.0, 1.0], 40),
            "preference_sign": np.repeat([-1, 0, 1], 40),
            "z": np.tile([-2.0, 0.1, 2.0], 40),
        }
    )
    mi = conditional_mutual_information_bits(df_syn)
    assert mi["I_evidence_bits"] > 0.5
    assert mi["I_pressure_bits"] < 0.05
