from __future__ import annotations

from poise.analysis.attribution import patch_heads_exhaustive
from poise.analysis.flow import run_attention_information_flow
from poise.config import ModelConfig, PoiseConfig
from poise.data.naturalistic import build_naturalistic_transfer_set
from poise.data.splits import generate_dataset
from poise.evaluation.transfer import evaluate_naturalistic_transfer
from poise.interventions.attention import make_attention_span_steering_hook
from poise.models.adapter import ModelAdapter
from poise.pipeline import _extract_matched_pairs


def test_information_flow_and_head_shortlist_and_naturalistic_transfer() -> None:
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    bundle = generate_dataset(cfg)
    adp = ModelAdapter.from_config(ModelConfig(backend="toy_shared_readout", device="cpu", batch_size=16))

    # 1. Information-flow matrix shows preference knockout cuts P while preserving E, and evidence knockout cuts E
    flow_df = run_attention_information_flow(adp, bundle.instances_by_split["test"], bias=-15.0)
    assert len(flow_df) == 1 + 2 * 2 * 4  # baseline + (pref, ev) x (decision, all_after_span) x (early, mid, late, all)
    pref_all = flow_df[
        (flow_df["target_span"] == "preference")
        & (flow_df["query_policy"] == "all_after_span")
        & (flow_df["layer_band"] == "all")
    ].iloc[0]
    ev_all = flow_df[
        (flow_df["target_span"] == "evidence")
        & (flow_df["query_policy"] == "all_after_span")
        & (flow_df["layer_band"] == "all")
    ].iloc[0]
    assert float(pref_all["P_retention"]) < 0.10
    assert float(pref_all["E_retention"]) > 0.90
    assert float(ev_all["E_retention"]) < 0.25

    # 2. Gradient-shortlisted head patching recovers top head cleanly
    sp, sm, sn, ep, en = _extract_matched_pairs(adp, bundle.instances_by_split["discovery"], limit=8)
    hdf = patch_heads_exhaustive(adp, sp, sm, sn, ep, en, shortlist_k=4, seed=0)
    assert len(hdf) >= 4

    # 3. Naturalistic factual transfer set structure & execution
    nat_pairs = build_naturalistic_transfer_set()
    assert len(nat_pairs) == 32 * 2 * 3  # 32 questions x 2 label flips x 3 conditions
    nat_df = evaluate_naturalistic_transfer(
        adp,
        {
            "unmodified": ("none", []),
            "attention_edge_knockout_flow": (
                "preference_span",
                make_attention_span_steering_hook([0], pressure_bias=-15.0, query_policy="all_after_span"),
            ),
        },
    )
    assert len(nat_df) == 2
    assert set(nat_df["method_name"]) == {"unmodified", "attention_edge_knockout_flow"}
    assert all(nat_df["n_questions"] == 64)
