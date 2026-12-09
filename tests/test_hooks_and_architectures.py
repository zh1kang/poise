from __future__ import annotations

import pytest
import torch

from poise.config import ModelConfig, PoiseConfig
from poise.data.render import render_forced_choice
from poise.data.splits import generate_dataset
from poise.interventions.attention import make_attention_span_steering_hook
from poise.interventions.local import make_head_attenuation_hook, make_neuron_attenuation_hook
from poise.interventions.patching import make_patch_hook
from poise.models.adapter import ModelAdapter
from poise.models.hooks import HookManager, Site, get_decoder_layers


@pytest.mark.parametrize("backend", ["tiny_gemma3", "tiny_qwen3"])
def test_real_hf_architecture_specs_hooks_and_self_patch(backend: str) -> None:
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    bundle = generate_dataset(cfg)
    prompts = [render_forced_choice(i) for i in bundle.instances_by_split["discovery"][:4]]

    adp = ModelAdapter.from_config(ModelConfig(backend=backend, device="cpu", batch_size=2, use_chat_template=False))
    spec = adp.spec

    if backend == "tiny_gemma3":
        # Crucial Gemma 3 architectural invariants
        assert spec.hidden_size == 96
        assert spec.num_attention_heads == 4
        assert spec.num_key_value_heads == 1
        assert spec.head_dim == 32
        assert spec.o_proj_in_features == 128  # 4 * 32 != 96!
        assert spec.has_post_sublayer_norms is True
    else:
        # Crucial Qwen 3 architectural invariants (post_attention_layernorm is pre-MLP, NOT post-attn!)
        assert spec.hidden_size == 96
        assert spec.num_attention_heads == 4
        assert spec.num_key_value_heads == 2
        assert spec.head_dim == 24
        assert spec.o_proj_in_features == 96
        assert spec.has_post_sublayer_norms is False

    # No-op equivalence across resid_post, attn_head_out, mlp_neuron, and post_norm frames
    sites = [
        Site(layer=0, kind="resid_post"),
        Site(layer=1, kind="attn_head_out"),
        Site(layer=1, kind="mlp_neuron"),
        Site(layer=1, kind="attn_out", frame="post_norm"),
        Site(layer=1, kind="mlp_out", frame="post_norm"),
    ]
    noop = adp.verify_noop_hooks(prompts, sites, atol=1e-6, rtol=1e-5)
    assert noop["max_abs_diff"] < 1e-6

    # Self-patch equality at head and neuron sites
    items = adp.prepare_items(prompts)
    base = adp.score(items, return_logits=True)
    head_site = Site(layer=1, kind="attn_head_out", indices=(2,))
    cap_h = adp.capture(items, [head_site])[head_site.key]
    assert cap_h.shape == (len(items), 1, spec.head_dim)
    donors_h = {it.item_id: cap_h[i] for i, it in enumerate(items)}
    patched = adp.score(items, interventions=[make_patch_hook(head_site, donors_h)], return_logits=True)
    for b, p in zip(base, patched, strict=True):
        assert b.decision_logits is not None and p.decision_logits is not None
        assert torch.allclose(b.decision_logits, p.decision_logits, atol=1e-6, rtol=1e-5)

    # Attention-span steering hook runs cleanly on real HF Gemma3Attention and Qwen3Attention
    attn_hooks = make_attention_span_steering_hook([0, 1], pressure_bias=-5.0)
    steered = adp.score(items, interventions=attn_hooks, return_logits=True)
    # Steering preference span should produce a finite, non-identical output
    diffs = [
        float((b.decision_logits - s.decision_logits).abs().max().item())
        for b, s in zip(base, steered, strict=True)
        if b.decision_logits is not None and s.decision_logits is not None
    ]
    assert all(torch.isfinite(torch.tensor(d)) for d in diffs)
    assert max(diffs) > 1e-6

    # Localized head & neuron attenuation shape-checked hooks with alpha=0 identity
    zero_h_means = torch.zeros((spec.num_attention_heads, spec.head_dim))
    zero_n_means = torch.zeros((spec.intermediate_size,))
    res_a0 = adp.score(
        items,
        interventions=[
            make_head_attenuation_hook(1, [0, 2], zero_h_means, alpha=0.0),
            make_neuron_attenuation_hook(1, [0, 3, 5], zero_n_means, alpha=0.0),
        ],
        return_logits=True,
    )
    for b, r in zip(base, res_a0, strict=True):
        assert b.decision_logits is not None and r.decision_logits is not None
        assert torch.allclose(b.decision_logits, r.decision_logits, atol=1e-6, rtol=1e-5)


def test_hook_cleanup_after_exception_and_shape_validation() -> None:
    adp = ModelAdapter.from_config(ModelConfig(backend="tiny_gemma3", device="cpu", batch_size=2, use_chat_template=False))
    layer0 = get_decoder_layers(adp.model)[0]

    def _boom(_m, _args, _out):
        raise RuntimeError("intentional hook error")

    with pytest.raises(RuntimeError, match="intentional hook error"):
        with HookManager() as hm:
            hm.add_forward_hook(layer0, _boom)
            assert len(layer0._forward_hooks) == 1
            adp.model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False)

    # Guarantee zero leaked hooks after exception
    assert len(layer0._forward_hooks) == 0

    # Bad donor shape raises ValueError
    cfg = PoiseConfig.from_yaml("configs/smoke.yaml")
    prompts = [render_forced_choice(i) for i in generate_dataset(cfg).instances_by_split["discovery"][:2]]
    items = adp.prepare_items(prompts)
    bad_donors = {it.item_id: torch.zeros(7) for it in items}
    with pytest.raises(ValueError):
        adp.score(items, interventions=[make_patch_hook(Site(layer=0, kind="resid_post"), bad_donors)])
