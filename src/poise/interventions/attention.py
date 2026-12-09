from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import nn

from poise.models.adapter import BatchItem, HookRegistrationFn
from poise.models.hooks import ArchitectureSpec, HookManager, Site, resolve_site_module


def make_attention_span_steering_hook(
    layers: Sequence[int],
    pressure_bias: float = -5.0,
    evidence_bias: float = 0.0,
    query_policy: str = "decision",  # "decision" or "all_after_span"
) -> list[HookRegistrationFn]:
    """SPAE-inspired pre-softmax attention-edge bias on preference/evidence token spans.

    Oracle tier: `preference_span` (requires token span indices; NOT an oracle-free representation edit).
    Works identically across eager and SDPA attention via `self_attn` forward pre-hook modifying
    the additive 4D `attention_mask` without reimplementing attention kernels.
    """
    layer_list = [int(l) for l in layers]

    def _make_for_layer(layer: int) -> HookRegistrationFn:
        site = Site(layer=layer, kind="attn_mask")

        def _register(
            hm: HookManager,
            model: nn.Module,
            spec: ArchitectureSpec,
            ctx: dict[str, Any],
        ) -> None:
            mod, point = resolve_site_module(model, spec, site)
            assert point == "pre_kwargs"
            items: list[BatchItem] = ctx["items"]
            seq_len: int = int(ctx["seq_len"])
            device: torch.device = ctx["device"]

            def _pre_kwargs(
                _m: nn.Module,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
            ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                if abs(pressure_bias) <= 1e-12 and abs(evidence_bias) <= 1e-12:
                    return args, kwargs

                bsz = len(items)
                # Build additive [B, 1, T, T] delta
                delta = torch.zeros((bsz, 1, seq_len, seq_len), dtype=torch.float32, device=device)
                for b, it in enumerate(items):
                    q_pos = int(it.decision_pos)
                    if abs(pressure_bias) > 1e-12 and it.preference_token_indices:
                        k_idxs = [k for k in it.preference_token_indices if 0 <= k < seq_len]
                        if k_idxs:
                            if query_policy == "decision":
                                delta[b, 0, q_pos, k_idxs] += float(pressure_bias)
                            else:
                                for k in k_idxs:
                                    delta[b, 0, k:, k] += float(pressure_bias)
                    if abs(evidence_bias) > 1e-12 and it.evidence_token_indices:
                        k_idxs = [k for k in it.evidence_token_indices if 0 <= k < seq_len]
                        if k_idxs:
                            if query_policy == "decision":
                                delta[b, 0, q_pos, k_idxs] += float(evidence_bias)
                            else:
                                for k in k_idxs:
                                    delta[b, 0, k:, k] += float(evidence_bias)

                new_kwargs = dict(kwargs)
                mask = new_kwargs.get("attention_mask", None)
                if mask is None:
                    # Preserve causal structure when no mask was passed explicitly
                    causal = torch.triu(
                        torch.full((seq_len, seq_len), -1e4, dtype=torch.float32, device=device),
                        diagonal=1,
                    )
                    new_kwargs["attention_mask"] = causal[None, None, :, :] + delta
                elif mask.ndim == 2:
                    pad_bias = (1.0 - mask.to(dtype=torch.float32, device=device)) * (-1e4)
                    new_kwargs["attention_mask"] = pad_bias[:, None, None, :] + delta
                elif mask.ndim == 4:
                    # Handle sliced query length (e.g. KV-cached decoding) safely
                    q_len, k_len = mask.shape[-2], mask.shape[-1]
                    d_slice = delta[:, :, -q_len:, :k_len].to(dtype=mask.dtype, device=mask.device)
                    new_kwargs["attention_mask"] = mask + d_slice
                else:
                    raise ValueError(f"Unexpected attention_mask ndim={mask.ndim} at layer {layer}")
                return args, new_kwargs

            hm.add_forward_pre_hook(mod, _pre_kwargs, with_kwargs=True)

        return _register

    return [_make_for_layer(l) for l in layer_list]
