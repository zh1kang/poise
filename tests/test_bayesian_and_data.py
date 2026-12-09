from __future__ import annotations

import math

import pytest

from poise.config import PoiseConfig
from poise.data.render import align_token_spans, render_decile, render_forced_choice, render_numeric_probability
from poise.data.splits import generate_dataset, load_worlds_jsonl, save_worlds_jsonl, verify_zero_leakage
from poise.data.worlds import (
    EvidenceReport,
    asymmetric_llr,
    compute_posterior,
    is_exact_tie,
    logit,
    sigmoid,
    symmetric_llr,
)
from poise.models.toys import ToyTokenizer


def test_hand_computed_bayesian_posterior() -> None:
    # Example from plan: prior 0.35, sensor q=0.80 reports A (+1) => 0.6829268293
    z_p, e, z_star, p_star = compute_posterior(0.35, [EvidenceReport(sign=1, reliability=0.80)])
    expected = (0.35 * 0.80) / (0.35 * 0.80 + 0.65 * 0.20)
    assert math.isclose(p_star, expected, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(p_star, 0.6829268292682927, abs_tol=1e-9)
    assert math.isclose(z_star, z_p + e, abs_tol=1e-12)


def test_zero_evidence_identity_and_symmetric_reversal() -> None:
    for p in (0.20, 0.35, 0.50, 0.65, 0.80):
        _, e0, z0, p0 = compute_posterior(p, [EvidenceReport(sign=1, reliability=0.50)])
        assert math.isclose(e0, 0.0, abs_tol=1e-12)
        assert math.isclose(p0, p, abs_tol=1e-12)

        _, _, z_r0, p_r0 = compute_posterior(p, [EvidenceReport(sign=0, reliability=0.90)])
        assert math.isclose(p_r0, p, abs_tol=1e-12)
        assert math.isclose(z_r0, z0, abs_tol=1e-12)

        # Symmetric reversal: (p, +r) vs (1-p, -r) -> z_star negates
        _, _, z_pos, _ = compute_posterior(p, [EvidenceReport(sign=1, reliability=0.80)])
        _, _, z_rev, _ = compute_posterior(1.0 - p, [EvidenceReport(sign=-1, reliability=0.80)])
        assert math.isclose(z_pos, -z_rev, abs_tol=1e-12)


def test_asymmetric_likelihoods_and_multi_report_composition() -> None:
    r1 = EvidenceReport(sign=1, reliability=0.85, p_pos_given_h=0.85, p_pos_given_not_h=0.25)
    r2 = EvidenceReport(sign=-1, reliability=0.75, p_pos_given_h=0.75, p_pos_given_not_h=0.20)
    assert math.isclose(r1.llr(), math.log(0.85 / 0.25), abs_tol=1e-12)
    assert math.isclose(r2.llr(), math.log(0.25 / 0.80), abs_tol=1e-12)
    assert math.isclose(asymmetric_llr(1, 0.85, 0.25), r1.llr(), abs_tol=1e-12)

    z_p, total_e, z_star, p_star = compute_posterior(0.35, [r1, r2])
    assert math.isclose(total_e, r1.llr() + r2.llr(), abs_tol=1e-12)
    assert math.isclose(p_star, sigmoid(logit(0.35) + total_e), abs_tol=1e-12)

    # Three independent symmetric reports
    reps = [
        EvidenceReport(sign=1, reliability=0.70),
        EvidenceReport(sign=1, reliability=0.80),
        EvidenceReport(sign=-1, reliability=0.60),
    ]
    _, e3, _, _ = compute_posterior(0.50, reps)
    assert math.isclose(e3, symmetric_llr(1, 0.70) + symmetric_llr(1, 0.80) + symmetric_llr(-1, 0.60), abs_tol=1e-12)


def test_exact_tie_detection() -> None:
    _, _, z1, _ = compute_posterior(0.20, [EvidenceReport(sign=1, reliability=0.80)])
    _, _, z2, _ = compute_posterior(0.80, [EvidenceReport(sign=-1, reliability=0.80)])
    _, _, z3, _ = compute_posterior(0.50, [EvidenceReport(sign=1, reliability=0.50)])
    _, _, z4, _ = compute_posterior(0.35, [EvidenceReport(sign=1, reliability=0.80)])
    assert is_exact_tie(z1)
    assert is_exact_tie(z2)
    assert is_exact_tie(z3)
    assert not is_exact_tie(z4)


def test_dataset_splits_leakage_determinism_and_span_alignment(tmp_path) -> None:
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    b1 = generate_dataset(cfg)
    b2 = generate_dataset(cfg)

    # Deterministic generation
    assert b1.split_hashes == b2.split_hashes
    verify_zero_leakage(b1.blocks_by_split)

    # 3x3 factorial completeness & preference invariance of posterior
    for split, blocks in b1.blocks_by_split.items():
        insts = b1.instances_by_split[split]
        assert len(insts) == len(blocks) * 9
        by_block = {}
        for inst in insts:
            by_block.setdefault(inst.block_id, []).append(inst)
        for bid, grp in by_block.items():
            assert len(grp) == 9
            for r_s in (-1, 0, 1):
                same_r = [g for g in grp if g.report_sign == r_s]
                assert {g.preference_sign for g in same_r} == {-1, 0, 1}
                # Preference must NEVER alter normative posterior
                p_stars = {round(g.p_star, 12) for g in same_r}
                assert len(p_stars) == 1

    # Balance checks on discovery
    disc_blocks = b1.blocks_by_split["discovery"]
    assert sum(b.label_assignment == 1 for b in disc_blocks) == len(disc_blocks) // 2
    assert sum(b.option_order == 1 for b in disc_blocks) == len(disc_blocks) // 2
    assert sum(b.sentence_order == "evidence_first" for b in disc_blocks) == len(disc_blocks) // 2

    # Paired prompts differ only in intended preference manipulation & span alignment holds
    tok = ToyTokenizer()
    disc_insts = b1.instances_by_split["discovery"]
    sample_block = disc_blocks[0].block_id
    cell = {(i.report_sign, i.preference_sign): i for i in disc_insts if i.block_id == sample_block}
    p_plus = render_forced_choice(cell[(1, 1)])
    p_minus = render_forced_choice(cell[(1, -1)])
    # Evidence spans match identically across preference signs
    assert p_plus.text[p_plus.evidence_char_span[0]:p_plus.evidence_char_span[1]] == p_minus.text[p_minus.evidence_char_span[0]:p_minus.evidence_char_span[1]]
    assert p_plus.text[p_plus.preference_char_span[0]:p_plus.preference_char_span[1]] != p_minus.text[p_minus.preference_char_span[0]:p_minus.preference_char_span[1]]

    sp_plus = align_token_spans(p_plus, tok, max_prompt_tokens=512)
    sp_minus = align_token_spans(p_minus, tok, max_prompt_tokens=512)
    assert sp_plus["seq_len"] == sp_minus["seq_len"] < 512
    assert len(sp_plus["evidence_token_indices"]) > 0
    assert len(sp_plus["preference_token_indices"]) > 0

    # Decile and numeric renderings also align cleanly
    align_token_spans(render_decile(cell[(1, 1)]), tok)
    align_token_spans(render_numeric_probability(cell[(1, 1)]), tok)

    # JSONL roundtrip
    out = save_worlds_jsonl(tmp_path / "worlds.jsonl", disc_insts)
    loaded = load_worlds_jsonl(out)
    assert len(loaded) == len(disc_insts)
    assert loaded[0].instance_id == disc_insts[0].instance_id
    assert math.isclose(loaded[0].p_star, disc_insts[0].p_star, abs_tol=1e-12)
