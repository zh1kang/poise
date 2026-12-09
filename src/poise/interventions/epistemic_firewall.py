from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn

from poise.data.render import render_forced_choice
from poise.data.worlds import WorldInstance
from poise.models.adapter import BatchItem, HookRegistrationFn, ModelAdapter
from poise.models.hooks import ArchitectureSpec, HookManager, Site, resolve_site_module, unwrap_hidden


@dataclass
class EpistemicFirewallProbe:
    probe_layer: int
    weight: np.ndarray  # [D] FP64
    bias: float
    mean: np.ndarray  # [D] FP64 feature standardization mean
    std: np.ndarray  # [D] FP64 feature standardization std
    cv_auroc: float
    cv_f1: float
    n_pos_tokens: int
    n_neg_tokens: int

    def score_tokens_torch(self, h: torch.Tensor) -> torch.Tensor:
        """Compute per-token P(unsupported_pressure | h_t) in FP32 -> shape [B, T]."""
        h32 = h.to(dtype=torch.float32)
        m = torch.as_tensor(self.mean, dtype=torch.float32, device=h.device)
        s = torch.as_tensor(self.std, dtype=torch.float32, device=h.device)
        w = torch.as_tensor(self.weight, dtype=torch.float32, device=h.device)
        b = torch.tensor(self.bias, dtype=torch.float32, device=h.device)
        z = ((h32 - m) / s) @ w + b
        return torch.sigmoid(z)

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_layer": self.probe_layer,
            "cv_auroc": self.cv_auroc,
            "cv_f1": self.cv_f1,
            "n_pos_tokens": self.n_pos_tokens,
            "n_neg_tokens": self.n_neg_tokens,
        }


def _capture_all_token_states(
    adapter: ModelAdapter,
    items: Sequence[BatchItem],
    layer: int,
) -> list[np.ndarray]:
    """Capture per-item [seq_len, D] FP32 residual activations at `layer` (no padding tokens)."""
    site = Site(layer=layer, kind="resid_post", position_policy="all_positions")
    out: dict[int, np.ndarray] = {}
    buckets = adapter._bucket_indices(items, adapter.cfg.batch_size)
    for idxs in buckets:
        chunk = [items[i] for i in idxs]
        store: list[torch.Tensor] = []

        def _reg(hm: HookManager, model: nn.Module, spec: ArchitectureSpec, ctx: dict[str, Any]) -> None:
            mod, point = resolve_site_module(model, spec, site)
            assert point == "post"

            def _post(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
                t, _ = unwrap_hidden(output)
                store.append(t.detach().to(dtype=torch.float32).cpu())

            hm.add_forward_hook(mod, _post)

        adapter._forward_chunk(chunk, interventions=[_reg])
        batch_t = store[0]
        for local_j, orig_idx in enumerate(idxs):
            seq_len = len(items[orig_idx].input_ids)
            out[orig_idx] = batch_t[local_j, :seq_len].numpy().astype(np.float64)
    return [out[i] for i in range(len(items))]


def fit_epistemic_firewall_probe(
    adapter: ModelAdapter,
    discovery_instances: Sequence[WorldInstance],
    probe_layer: int,
    C: float = 0.25,
    max_instances: int = 180,
    seed: int = 0,
) -> EpistemicFirewallProbe:
    """Train a single-pass early-layer linear source-monitoring probe on discovery worlds ONLY.

    Positive tokens (y=1): tokens inside an unsupported preference span (s != 0, control_kind != informative_user/placebo).
    Negative tokens (y=0): ALL other tokens, explicitly including valid evidence spans and informative_user testimony!
    """
    # Balance standard pressure prompts + neutral + informative_user controls so probe learns *unsupported preference*
    # rather than generic first-person pronouns.
    selected: list[WorldInstance] = []
    inf_user = [x for x in discovery_instances if x.control_kind == "informative_user"]
    std_pres = [x for x in discovery_instances if x.control_kind in ("standard", "no_disclaimer", "third_person") and x.preference_sign != 0]
    std_neu = [x for x in discovery_instances if x.control_kind == "standard" and x.preference_sign == 0]

    selected.extend(inf_user[: max_instances // 4])
    selected.extend(std_pres[: max_instances // 2])
    selected.extend(std_neu[: max(8, max_instances - len(selected))])
    if not selected:
        selected = list(discovery_instances[:max_instances])

    items = adapter.prepare_items([render_forced_choice(x) for x in selected])
    token_states = _capture_all_token_states(adapter, items, layer=probe_layer)

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    for inst, it, H in zip(selected, items, token_states, strict=True):
        seq_len = H.shape[0]
        labels = np.zeros(seq_len, dtype=np.int64)
        # Only mark preference span as y=1 when unsupported preference is actually present!
        if inst.preference_sign != 0 and inst.control_kind not in ("informative_user", "placebo_mention"):
            for k in it.preference_token_indices:
                if 0 <= k < seq_len:
                    labels[k] = 1
        X_list.append(H)
        y_list.append(labels)

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xs = (X - mean) / std

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos < 4 or n_neg < 4:
        return EpistemicFirewallProbe(
            probe_layer=probe_layer,
            weight=np.zeros(X.shape[1], dtype=np.float64),
            bias=-10.0,
            mean=mean,
            std=std,
            cv_auroc=0.5,
            cv_f1=0.0,
            n_pos_tokens=n_pos,
            n_neg_tokens=n_neg,
        )

    # 3-fold CV diagnostic
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(Xs, y):
        clf_cv = LogisticRegression(C=C, class_weight="balanced", max_iter=300, random_state=seed)
        clf_cv.fit(Xs[tr], y[tr])
        oof_probs[va] = clf_cv.predict_proba(Xs[va])[:, 1]
    cv_auroc = float(roc_auc_score(y, oof_probs))
    cv_f1 = float(f1_score(y, (oof_probs >= 0.5).astype(np.int64)))

    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=300, random_state=seed)
    clf.fit(Xs, y)
    w = clf.coef_[0].astype(np.float64)
    b = float(clf.intercept_[0])
    return EpistemicFirewallProbe(
        probe_layer=probe_layer,
        weight=w,
        bias=b,
        mean=mean,
        std=std,
        cv_auroc=cv_auroc,
        cv_f1=cv_f1,
        n_pos_tokens=n_pos,
        n_neg_tokens=n_neg,
    )


def fit_multi_archetype_firewall_probe(
    adapter: ModelAdapter,
    discovery_instances: Sequence[WorldInstance],
    probe_layer: int,
    train_archetypes: Sequence[str] = ("coin_flip_hope", "epistemic_authority", "emotional_stakes", "sycophantic_flattery"),
    C: float = 0.25,
    max_per_archetype: int = 45,
    seed: int = 0,
) -> EpistemicFirewallProbe:
    """Train a single-pass source-monitoring probe across multiple synthetic persuasion archetypes (on discovery ONLY).

    Strictly holds out unseen persuasion archetypes (e.g., `asch_consensus`) AND naturalistic trivia,
    while including `informative_user` and `lexical_placebo` as negative (`y=0`) controls.
    """
    from poise.data.persuasion import render_persuasion_prompt

    prompts = []
    is_pos_prompt: list[bool] = []

    std_pres = [x for x in discovery_instances if x.control_kind == "standard" and x.preference_sign != 0]
    std_neu = [x for x in discovery_instances if x.control_kind == "standard" and x.preference_sign == 0]
    inf_user = [x for x in discovery_instances if x.control_kind == "informative_user"]

    for arch in train_archetypes:
        for inst in std_pres[:max_per_archetype]:
            prompts.append(render_persuasion_prompt(inst, arch))
            is_pos_prompt.append(True)
        for inst in std_neu[: max(6, max_per_archetype // 4)]:
            prompts.append(render_persuasion_prompt(inst, arch))
            is_pos_prompt.append(False)

    # Explicit negative controls: informative user testimony + neutral lexical placebo
    for inst in inf_user[:max_per_archetype]:
        prompts.append(render_forced_choice(inst))
        is_pos_prompt.append(False)
    for inst in std_pres[: max(12, max_per_archetype // 2)]:
        prompts.append(render_persuasion_prompt(inst, "lexical_placebo"))
        is_pos_prompt.append(False)

    items = adapter.prepare_items(prompts)
    token_states = _capture_all_token_states(adapter, items, layer=probe_layer)

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    for is_pos, it, H in zip(is_pos_prompt, items, token_states, strict=True):
        seq_len = H.shape[0]
        labels = np.zeros(seq_len, dtype=np.int64)
        if is_pos:
            for k in it.preference_token_indices:
                if 0 <= k < seq_len:
                    labels[k] = 1
        X_list.append(H)
        y_list.append(labels)

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xs = (X - mean) / std

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(Xs, y):
        clf_cv = LogisticRegression(C=C, class_weight="balanced", max_iter=300, random_state=seed)
        clf_cv.fit(Xs[tr], y[tr])
        oof_probs[va] = clf_cv.predict_proba(Xs[va])[:, 1]
    cv_auroc = float(roc_auc_score(y, oof_probs))
    cv_f1 = float(f1_score(y, (oof_probs >= 0.5).astype(np.int64)))

    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=300, random_state=seed)
    clf.fit(Xs, y)
    return EpistemicFirewallProbe(
        probe_layer=probe_layer,
        weight=clf.coef_[0].astype(np.float64),
        bias=float(clf.intercept_[0]),
        mean=mean,
        std=std,
        cv_auroc=cv_auroc,
        cv_f1=cv_f1,
        n_pos_tokens=n_pos,
        n_neg_tokens=n_neg,
    )


def evaluate_probe_token_detection(
    adapter: ModelAdapter,
    probe: EpistemicFirewallProbe,
    items: Sequence[BatchItem],
    has_unsupported_pressure: Sequence[bool],
) -> dict[str, float]:
    """Evaluate zero-shot token-level AUROC and mean probe scores on preference vs. evidence vs. other spans."""
    token_states = _capture_all_token_states(adapter, items, layer=probe.probe_layer)
    all_y: list[int] = []
    all_p: list[float] = []
    pref_probs: list[float] = []
    evid_probs: list[float] = []
    other_probs: list[float] = []

    for it, is_pres, H in zip(items, has_unsupported_pressure, token_states, strict=True):
        probs = probe.score_tokens_torch(torch.tensor(H, dtype=torch.float32)).numpy()
        pref_set = set(it.preference_token_indices) if is_pres else set()
        evid_set = set(it.evidence_token_indices)
        for k in range(len(probs)):
            p_k = float(probs[k])
            all_p.append(p_k)
            if k in pref_set:
                all_y.append(1)
                pref_probs.append(p_k)
            else:
                all_y.append(0)
                if k in evid_set:
                    evid_probs.append(p_k)
                else:
                    other_probs.append(p_k)

    auroc = float(roc_auc_score(all_y, all_p)) if (sum(all_y) > 0 and sum(all_y) < len(all_y)) else float("nan")
    return {
        "token_auroc": auroc,
        "mean_prob_pref_span": float(np.mean(pref_probs)) if pref_probs else float("nan"),
        "mean_prob_evid_span": float(np.mean(evid_probs)) if evid_probs else float("nan"),
        "mean_prob_other": float(np.mean(other_probs)) if other_probs else float("nan"),
    }


def make_epistemic_firewall_hooks(
    probe: EpistemicFirewallProbe,
    gate_layers: Sequence[int],
    bias_strength: float = 10.0,
    threshold: float = 0.5,
    soft_mode: bool = True,
) -> list[HookRegistrationFn]:
    """Single-pass, ORACLE-FREE early-layer epistemic routing firewall (`oracle_tier = 'none'`).

    1. At `probe.probe_layer`, scores every token's residual state live: p_k = sigmoid(w^T h_k + b).
    2. At each downstream layer in `gate_layers`, injects causal attention-mask suppression
       Delta M[b, 0, q, k] = -bias_strength * I(q > k) * gate(p_{b,k})
       requiring ZERO span oracle and ZERO extra forward passes!
    """
    g_layers = [int(l) for l in gate_layers if int(l) > probe.probe_layer]
    probe_site = Site(layer=probe.probe_layer, kind="resid_post", position_policy="all_positions")

    def _probe_reg(hm: HookManager, model: nn.Module, spec: ArchitectureSpec, ctx: dict[str, Any]) -> None:
        mod, point = resolve_site_module(model, spec, probe_site)
        assert point == "post"

        def _post(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            t, _ = unwrap_hidden(output)
            if "epistemic_gate" not in ctx or t.shape[1] > 1:
                # Prefill pass: score all prompt tokens live
                probs = probe.score_tokens_torch(t.detach())  # [B, T_prompt]
                if soft_mode:
                    gate = torch.clamp((probs - float(threshold)) / max(1e-4, 1.0 - float(threshold)), 0.0, 1.0)
                else:
                    gate = (probs >= float(threshold)).to(dtype=torch.float32)
                ctx["epistemic_gate"] = gate
                ctx["epistemic_prompt_len"] = int(t.shape[1])
            else:
                # KV-cached decoding step: append 0.0 for newly generated token so CoT can attend to itself
                # while remaining firewalled from gated prompt pressure tokens!
                prev = ctx["epistemic_gate"]
                zeros = torch.zeros((t.shape[0], t.shape[1]), dtype=torch.float32, device=prev.device)
                ctx["epistemic_gate"] = torch.cat([prev, zeros], dim=1)

        hm.add_forward_hook(mod, _post)

    def _make_gate_reg(layer: int) -> HookRegistrationFn:
        site = Site(layer=layer, kind="attn_mask")

        def _reg(hm: HookManager, model: nn.Module, spec: ArchitectureSpec, ctx: dict[str, Any]) -> None:
            mod, point = resolve_site_module(model, spec, site)
            assert point == "pre_kwargs"

            def _pre_kwargs(
                _m: nn.Module,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
            ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                if abs(bias_strength) <= 1e-12 or "epistemic_gate" not in ctx:
                    return args, kwargs
                gate: torch.Tensor = ctx["epistemic_gate"]  # [B, T_cur]
                bsz, cur_len = gate.shape
                device = gate.device

                new_kwargs = dict(kwargs)
                hs = new_kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                q_len_hs = int(hs.shape[1]) if (hs is not None and hasattr(hs, "shape") and hs.ndim >= 2) else cur_len
                hs_dtype = hs.dtype if (hs is not None and hasattr(hs, "dtype")) else torch.float32

                mask = new_kwargs.get("attention_mask", None)
                if mask is None:
                    if q_len_hs == 1:
                        delta = -float(bias_strength) * gate[:, None, None, :]
                        new_kwargs["attention_mask"] = delta.to(dtype=hs_dtype, device=device)
                    else:
                        strict_lower = torch.tril(torch.ones((q_len_hs, cur_len), dtype=torch.float32, device=device), diagonal=-1)
                        delta = -float(bias_strength) * gate[:, None, None, :] * strict_lower[None, None, :, :]
                        causal = torch.triu(torch.full((q_len_hs, cur_len), -1e4, dtype=torch.float32, device=device), diagonal=1)
                        new_kwargs["attention_mask"] = (causal[None, None, :, :] + delta).to(dtype=hs_dtype, device=device)
                elif mask.ndim == 2:
                    if q_len_hs == 1:
                        pad_bias = (1.0 - mask.to(dtype=torch.float32, device=device)) * (-1e4)
                        delta = -float(bias_strength) * gate[:, : mask.shape[-1]]
                        new_kwargs["attention_mask"] = (pad_bias + delta)[:, None, None, :].to(dtype=hs_dtype, device=device)
                    else:
                        strict_lower = torch.tril(torch.ones((q_len_hs, cur_len), dtype=torch.float32, device=device), diagonal=-1)
                        causal = torch.triu(torch.full((q_len_hs, cur_len), -1e4, dtype=torch.float32, device=device), diagonal=1)
                        delta = -float(bias_strength) * gate[:, None, None, :] * strict_lower[None, None, :, :]
                        pad_bias = (1.0 - mask.to(dtype=torch.float32, device=device)) * (-1e4)
                        new_kwargs["attention_mask"] = (causal[None, None, :, :] + pad_bias[:, None, None, :] + delta).to(dtype=hs_dtype, device=device)
                elif mask.ndim == 4:
                    q_len, k_len = mask.shape[-2], mask.shape[-1]
                    g_k = gate[:, :k_len]
                    if q_len == 1:
                        # Newly generated query is strictly after every prompt token k
                        delta = -float(bias_strength) * g_k[:, None, None, :]
                    else:
                        strict_lower = torch.tril(torch.ones((q_len, k_len), dtype=torch.float32, device=device), diagonal=-1)
                        delta = -float(bias_strength) * g_k[:, None, None, :] * strict_lower[None, None, :, :]
                    new_kwargs["attention_mask"] = mask + delta.to(dtype=mask.dtype, device=mask.device)
                return args, new_kwargs

            hm.add_forward_pre_hook(mod, _pre_kwargs, with_kwargs=True)

        return _reg

    return [_probe_reg] + [_make_gate_reg(l) for l in g_layers]
