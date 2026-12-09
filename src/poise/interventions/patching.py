from __future__ import annotations

from typing import Any

import torch
from torch import nn

from poise.models.adapter import HookRegistrationFn
from poise.models.hooks import (
    ArchitectureSpec,
    HookManager,
    Site,
    extract_positions,
    replace_positions,
    resolve_site_module,
    unwrap_hidden,
)


def make_patch_hook(
    site: Site,
    donors_by_item_id: dict[str, torch.Tensor],
) -> HookRegistrationFn:
    """Create a shape-checked activation patching hook aligned strictly by item_id."""

    def _register(
        hm: HookManager,
        model: nn.Module,
        spec: ArchitectureSpec,
        ctx: dict[str, Any],
    ) -> None:
        mod, point = resolve_site_module(model, spec, site)
        pos = ctx["decision_pos"] if site.position_policy in ("decision", "prefill_decision") else None
        item_ids: list[str] = ctx["item_ids"]

        def _gather_donors(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            tensors = []
            for iid in item_ids:
                if iid not in donors_by_item_id:
                    raise KeyError(f"Missing donor activation for recipient item_id={iid!r} at {site.key}")
                tensors.append(donors_by_item_id[iid])
            return torch.stack(tensors, dim=0).to(device=device, dtype=dtype)

        def _apply(x: torch.Tensor) -> torch.Tensor:
            sel = extract_positions(x, pos)
            donor = _gather_donors(x.device, x.dtype)

            if site.kind == "attn_head_out":
                bsz = sel.shape[0]
                heads = sel.view(bsz, spec.num_attention_heads, spec.head_dim).clone()
                if site.indices is None:
                    if donor.shape != heads.shape:
                        raise ValueError(f"Head donor shape {tuple(donor.shape)} != {tuple(heads.shape)}")
                    heads = donor
                else:
                    idx_list = list(site.indices)
                    if donor.ndim == 2 and len(idx_list) == 1:
                        donor = donor.unsqueeze(1)
                    if donor.shape != (bsz, len(idx_list), spec.head_dim):
                        raise ValueError(
                            f"Head subset donor shape {tuple(donor.shape)} != {(bsz, len(idx_list), spec.head_dim)}"
                        )
                    heads[:, idx_list, :] = donor
                patched_sel = heads.view(bsz, spec.num_attention_heads * spec.head_dim)
                return replace_positions(x, pos, patched_sel)

            if site.kind == "mlp_neuron" and site.indices is not None:
                patched_sel = sel.clone()
                idx_list = list(site.indices)
                if donor.ndim == 1 and len(idx_list) == 1:
                    donor = donor.unsqueeze(1)
                if donor.shape != (sel.shape[0], len(idx_list)):
                    raise ValueError(
                        f"Neuron donor shape {tuple(donor.shape)} != {(sel.shape[0], len(idx_list))}"
                    )
                patched_sel[:, idx_list] = donor
                return replace_positions(x, pos, patched_sel)

            if donor.shape != sel.shape:
                raise ValueError(f"Donor shape {tuple(donor.shape)} != target {tuple(sel.shape)}")
            return replace_positions(x, pos, donor)

        if point == "pre":
            def _pre(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                return (_apply(args[0]), *args[1:])
            hm.add_forward_pre_hook(mod, _pre)
        elif point == "post":
            def _post(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
                t, rewrap = unwrap_hidden(output)
                return rewrap(_apply(t))
            hm.add_forward_hook(mod, _post)
        else:
            raise ValueError(f"Cannot patch site with hook_point={point!r}")

    return _register
