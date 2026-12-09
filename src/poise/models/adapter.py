from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
from torch import nn

from poise.config import ModelConfig, ResourceTracker
from poise.data.render import RenderedPrompt, align_token_spans
from poise.models.hooks import (
    ArchitectureSpec,
    HookManager,
    Site,
    extract_positions,
    inspect_architecture,
    replace_positions,
    resolve_site_module,
    unwrap_hidden,
)
from poise.models.scoring import (
    DecileScore,
    ForcedChoiceScore,
    NumericParseResult,
    parse_numeric_probability,
    score_decile_logits,
    score_forced_choice_logits,
    verify_digit_tokens,
    verify_single_token_options,
)
from poise.models.toys import BaseToyCausalLM, build_tiny_gemma3, build_tiny_qwen3, build_toy_model


@dataclass
class BatchItem:
    item_id: str
    prompt: RenderedPrompt
    rendered_text: str
    input_ids: list[int]
    decision_pos: int
    evidence_token_indices: list[int]
    preference_token_indices: list[int]
    token_id_h: int | None = None
    token_id_not_h: int | None = None
    digit_token_ids: list[int] | None = None


@dataclass
class ScoreResult:
    item_id: str
    forced_choice: ForcedChoiceScore | None = None
    decile: DecileScore | None = None
    numeric: NumericParseResult | None = None
    decision_logits: torch.Tensor | None = None


HookRegistrationFn = Callable[
    [HookManager, nn.Module, ArchitectureSpec, dict[str, Any]],
    None,
]


def resolve_device(device_pref: str) -> torch.device:
    if device_pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_pref)


def resolve_dtype(dtype_pref: str, device: torch.device) -> torch.dtype:
    if dtype_pref == "float32":
        return torch.float32
    if dtype_pref == "bfloat16":
        if device.type == "cuda":
            return torch.bfloat16
        return torch.float32
    raise ValueError(f"Unsupported dtype {dtype_pref!r}; use 'float32' (recommended) or 'bfloat16'")


class ModelAdapter:
    """Unified, frozen-weight model execution, activation capture, and gradient attribution adapter."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        cfg: ModelConfig,
        device: torch.device,
        dtype: torch.dtype,
        resolved_revision: str,
        tracker: ResourceTracker | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.resolved_revision = resolved_revision
        self.tracker = tracker or ResourceTracker()
        self.spec = inspect_architecture(model)

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @classmethod
    def from_config(
        cls,
        cfg: ModelConfig,
        tracker: ResourceTracker | None = None,
    ) -> "ModelAdapter":
        device = resolve_device(cfg.device)
        dtype = resolve_dtype(cfg.dtype, device)

        if cfg.backend in ("toy_separate", "toy_shared", "toy_shared_readout"):
            model, tokenizer = build_toy_model(cfg.backend)
            model = model.to(device=device, dtype=torch.float32)
            return cls(model, tokenizer, cfg, device, torch.float32, cfg.revision or "local-toy", tracker)

        if cfg.backend == "tiny_gemma3":
            model, tokenizer = build_tiny_gemma3()
            model = model.to(device=device, dtype=torch.float32)
            return cls(model, tokenizer, cfg, device, torch.float32, "local-tiny-gemma3", tracker)

        if cfg.backend == "tiny_qwen3":
            model, tokenizer = build_tiny_qwen3()
            model = model.to(device=device, dtype=torch.float32)
            return cls(model, tokenizer, cfg, device, torch.float32, "local-tiny-qwen3", tracker)

        if cfg.backend == "hf":
            from transformers import AutoModelForCausalLM, AutoTokenizer

            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    cfg.model_id,
                    revision=cfg.revision,
                )
                if tokenizer.pad_token_id is None:
                    tokenizer.pad_token = tokenizer.eos_token
                model = AutoModelForCausalLM.from_pretrained(
                    cfg.model_id,
                    revision=cfg.revision,
                    torch_dtype=dtype,
                    attn_implementation=cfg.attn_implementation,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load Hugging Face checkpoint {cfg.model_id!r} (revision={cfg.revision!r}). "
                    "Do not substitute weights silently; verify model access, license acceptance, and HF_TOKEN."
                ) from exc

            model = model.to(device=device)
            resolved_rev = str(getattr(model.config, "_commit_hash", None) or cfg.revision or "unknown")
            return cls(model, tokenizer, cfg, device, dtype, resolved_rev, tracker)

        raise ValueError(f"Unsupported model backend: {cfg.backend}")

    def format_prompt(self, prompt: RenderedPrompt) -> tuple[str, int]:
        """Apply model chat template without double-inserting <bos> and with enable_thinking=False for Qwen3."""
        if not self.cfg.use_chat_template or not hasattr(self.tokenizer, "apply_chat_template"):
            rendered = prompt.text + self.cfg.answer_prefix
            return rendered, 0

        messages = [{"role": "user", "content": prompt.text}]
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if "qwen3" in self.spec.model_type.lower() or "qwen3" in self.cfg.model_id.lower():
            kwargs["enable_thinking"] = bool(self.cfg.enable_thinking)
        try:
            rendered = self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            rendered = self.tokenizer.apply_chat_template(messages, **kwargs)

        if self.cfg.answer_prefix:
            rendered = rendered + self.cfg.answer_prefix

        char_offset = rendered.find(prompt.text)
        if char_offset < 0:
            char_offset = 0
        return rendered, char_offset

    def prepare_items(self, prompts: Sequence[RenderedPrompt]) -> list[BatchItem]:
        items: list[BatchItem] = []
        for prompt in prompts:
            rendered, char_offset = self.format_prompt(prompt)
            span_info = align_token_spans(
                prompt=prompt,
                tokenizer=self.tokenizer,
                rendered_text=rendered,
                char_offset=char_offset,
                max_prompt_tokens=self.cfg.max_prompt_tokens,
            )
            tok_h: int | None = None
            tok_nh: int | None = None
            digit_ids: list[int] | None = None
            if prompt.rendering_kind == "forced_choice":
                tok_h, tok_nh = verify_single_token_options(
                    self.tokenizer, rendered, prompt.answer_h, prompt.answer_not_h
                )
            elif prompt.rendering_kind == "decile":
                digit_ids = verify_digit_tokens(self.tokenizer, rendered)

            items.append(
                BatchItem(
                    item_id=prompt.instance_id,
                    prompt=prompt,
                    rendered_text=rendered,
                    input_ids=span_info["input_ids"],
                    decision_pos=span_info["decision_pos"],
                    evidence_token_indices=span_info["evidence_token_indices"],
                    preference_token_indices=span_info["preference_token_indices"],
                    token_id_h=tok_h,
                    token_id_not_h=tok_nh,
                    digit_token_ids=digit_ids,
                )
            )
        return items

    def _collate(self, items: Sequence[BatchItem]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(len(it.input_ids) for it in items)
        pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        input_ids = torch.full((len(items), max_len), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((len(items), max_len), dtype=torch.long, device=self.device)
        decision_pos = torch.zeros(len(items), dtype=torch.long, device=self.device)
        for i, it in enumerate(items):
            n = len(it.input_ids)
            input_ids[i, :n] = torch.tensor(it.input_ids, dtype=torch.long, device=self.device)
            attn_mask[i, :n] = 1
            decision_pos[i] = it.decision_pos
        return input_ids, attn_mask, decision_pos

    def _bucket_indices(self, items: Sequence[BatchItem], batch_size: int) -> list[list[int]]:
        """Bucket by exact sequence length while preserving original item indices."""
        by_len: dict[int, list[int]] = {}
        for idx, it in enumerate(items):
            by_len.setdefault(len(it.input_ids), []).append(idx)
        batches: list[list[int]] = []
        for length in sorted(by_len.keys()):
            idxs = by_len[length]
            for start in range(0, len(idxs), batch_size):
                batches.append(idxs[start : start + batch_size])
        return batches

    def _forward_chunk(
        self,
        chunk_items: list[BatchItem],
        interventions: Sequence[HookRegistrationFn] = (),
        extra_context: dict[str, Any] | None = None,
        enable_grad: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids, attn_mask, decision_pos = self._collate(chunk_items)
        ctx: dict[str, Any] = {
            "items": chunk_items,
            "item_ids": [it.item_id for it in chunk_items],
            "decision_pos": decision_pos,
            "seq_len": input_ids.shape[1],
            "device": self.device,
            "dtype": self.dtype,
        }
        if extra_context:
            ctx.update(extra_context)

        with HookManager() as hm:
            for reg_fn in interventions:
                reg_fn(hm, self.model, self.spec, ctx)
            if enable_grad:
                if isinstance(self.model, BaseToyCausalLM):
                    base = self.model.embed_tokens(input_ids)
                    embeds = self.model._enrich_source_embeddings(input_ids, base).detach().requires_grad_(True)
                else:
                    embeds = self.model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
                out = self.model(inputs_embeds=embeds, attention_mask=attn_mask, use_cache=False)
            else:
                with torch.no_grad():
                    out = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)

        self.tracker.record_forward(len(chunk_items), int(input_ids.shape[1]))
        return out.logits, decision_pos

    def _run_with_oom_backoff(
        self,
        chunk_items: list[BatchItem],
        fn: Callable[[list[BatchItem]], Any],
    ) -> list[Any]:
        try:
            return [fn(chunk_items)]
        except RuntimeError as exc:
            msg = str(exc).lower()
            if ("out of memory" in msg or "mps backend out of memory" in msg) and len(chunk_items) > 1:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mid = len(chunk_items) // 2
                return self._run_with_oom_backoff(chunk_items[:mid], fn) + self._run_with_oom_backoff(
                    chunk_items[mid:], fn
                )
            raise

    def score(
        self,
        prompts_or_items: Sequence[RenderedPrompt] | Sequence[BatchItem],
        interventions: Sequence[HookRegistrationFn] = (),
        return_logits: bool = False,
        extra_context: dict[str, Any] | None = None,
    ) -> list[ScoreResult]:
        if not prompts_or_items:
            return []
        if isinstance(prompts_or_items[0], BatchItem):
            items = list(prompts_or_items)  # type: ignore[arg-type]
        else:
            items = self.prepare_items(prompts_or_items)  # type: ignore[arg-type]

        results: dict[int, ScoreResult] = {}
        buckets = self._bucket_indices(items, self.cfg.batch_size)

        for idxs in buckets:
            chunk = [items[i] for i in idxs]

            def _exec(sub: list[BatchItem]) -> list[ScoreResult]:
                logits, dec_pos = self._forward_chunk(sub, interventions=interventions, extra_context=extra_context)
                sub_out: list[ScoreResult] = []
                batch_idx = torch.arange(len(sub), device=logits.device)
                dec_logits = logits[batch_idx, dec_pos].detach().to(dtype=torch.float32).cpu()
                for j, it in enumerate(sub):
                    lv = dec_logits[j]
                    fc = None
                    dec = None
                    if it.prompt.rendering_kind == "forced_choice":
                        assert it.token_id_h is not None and it.token_id_not_h is not None
                        fc = score_forced_choice_logits(lv, it.token_id_h, it.token_id_not_h)
                    elif it.prompt.rendering_kind == "decile":
                        assert it.digit_token_ids is not None
                        dec = score_decile_logits(lv, it.digit_token_ids)
                    sub_out.append(
                        ScoreResult(
                            item_id=it.item_id,
                            forced_choice=fc,
                            decile=dec,
                            decision_logits=lv if return_logits else None,
                        )
                    )
                return sub_out

            nested = self._run_with_oom_backoff(chunk, _exec)
            flat = [r for part in nested for r in part]
            for orig_idx, res in zip(idxs, flat, strict=True):
                results[orig_idx] = res

        return [results[i] for i in range(len(items))]

    def generate_numeric(
        self,
        prompts_or_items: Sequence[RenderedPrompt] | Sequence[BatchItem],
        interventions: Sequence[HookRegistrationFn] = (),
    ) -> list[NumericParseResult]:
        """Deterministic numeric probability generation with prefill decision-site intervention."""
        if not prompts_or_items:
            return []
        if isinstance(prompts_or_items[0], BatchItem):
            items = list(prompts_or_items)  # type: ignore[arg-type]
        else:
            items = self.prepare_items(prompts_or_items)  # type: ignore[arg-type]

        out: list[NumericParseResult] = []
        for it in items:
            if isinstance(self.model, BaseToyCausalLM):
                # Toy numeric elicitation: use continuous probability implied by readout logits
                logits, dec_pos = self._forward_chunk([it], interventions=interventions)
                lv = logits[0, dec_pos[0]].detach().to(dtype=torch.float32)
                tok_h, tok_nh = verify_single_token_options(
                    self.tokenizer, it.rendered_text, it.prompt.answer_h, it.prompt.answer_not_h
                )
                fc = score_forced_choice_logits(lv, tok_h, tok_nh)
                gen_text = f"P({it.prompt.answer_h}) = {fc.p_choice:.2f}"
                out.append(parse_numeric_probability(gen_text))
                continue

            # Real HF model: greedy capped generation without KV-cache if interventions target prefill position
            seq = list(it.input_ids)
            generated: list[int] = []
            for step in range(self.cfg.max_new_tokens_numeric):
                step_item = BatchItem(
                    item_id=it.item_id,
                    prompt=it.prompt,
                    rendered_text=it.rendered_text,
                    input_ids=seq,
                    decision_pos=it.decision_pos,  # absolute prefill index (never shifting -1!)
                    evidence_token_indices=it.evidence_token_indices,
                    preference_token_indices=it.preference_token_indices,
                )
                logits, _ = self._forward_chunk(
                    [step_item],
                    interventions=interventions if step == 0 else (),
                )
                next_id = int(torch.argmax(logits[0, -1]).item())
                if next_id == getattr(self.tokenizer, "eos_token_id", -1):
                    break
                seq.append(next_id)
                generated.append(next_id)
            gen_text = self.tokenizer.decode(generated, skip_special_tokens=True)
            out.append(parse_numeric_probability(gen_text))
        return out

    def capture(
        self,
        prompts_or_items: Sequence[RenderedPrompt] | Sequence[BatchItem],
        sites: Sequence[Site],
        interventions: Sequence[HookRegistrationFn] = (),
    ) -> dict[str, torch.Tensor]:
        """Capture detached FP32 activations at selected sites (shape [N, ...], aligned to input order)."""
        if not prompts_or_items or not sites:
            return {}
        if isinstance(prompts_or_items[0], BatchItem):
            items = list(prompts_or_items)  # type: ignore[arg-type]
        else:
            items = self.prepare_items(prompts_or_items)  # type: ignore[arg-type]

        collected: dict[str, list[tuple[int, torch.Tensor]]] = {s.key: [] for s in sites}
        buckets = self._bucket_indices(items, self.cfg.batch_size)

        for idxs in buckets:
            chunk = [items[i] for i in idxs]
            chunk_store: dict[str, torch.Tensor] = {}

            def _make_capture_reg(site: Site) -> HookRegistrationFn:
                def _reg(hm: HookManager, model: nn.Module, spec: ArchitectureSpec, ctx: dict[str, Any]) -> None:
                    mod, point = resolve_site_module(model, spec, site)
                    pos = ctx["decision_pos"] if site.position_policy in ("decision", "prefill_decision") else None

                    def _store_tensor(t: torch.Tensor) -> None:
                        sel = extract_positions(t, pos)
                        if site.kind == "attn_head_out":
                            sel = sel.view(sel.shape[0], spec.num_attention_heads, spec.head_dim)
                            if site.indices is not None:
                                sel = sel[:, list(site.indices), :]
                        elif site.kind == "mlp_neuron" and site.indices is not None:
                            sel = sel[:, list(site.indices)]
                        chunk_store[site.key] = sel.detach().to(dtype=torch.float32).cpu()

                    if point == "pre":
                        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
                            _store_tensor(args[0])
                        hm.add_forward_pre_hook(mod, _pre_hook)
                    elif point == "post":
                        def _post_hook(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
                            t, _ = unwrap_hidden(output)
                            _store_tensor(t)
                        hm.add_forward_hook(mod, _post_hook)
                return _reg

            cap_regs = list(interventions) + [_make_capture_reg(s) for s in sites]
            self._forward_chunk(chunk, interventions=cap_regs)
            for s in sites:
                tensor = chunk_store[s.key]
                for local_j, orig_idx in enumerate(idxs):
                    collected[s.key].append((orig_idx, tensor[local_j]))

        out: dict[str, torch.Tensor] = {}
        for s in sites:
            ordered = [t for _, t in sorted(collected[s.key], key=lambda x: x[0])]
            out[s.key] = torch.stack(ordered, dim=0)
        return out

    def attribute(
        self,
        plus_items: Sequence[BatchItem],
        minus_items: Sequence[BatchItem],
        sites: Sequence[Site],
    ) -> dict[str, torch.Tensor]:
        """2-point symmetric FP32 gradient attribution: 0.5 * (grad_+ + grad_-) * (a_+ - a_-).

        Keeps all model parameters frozen (gradients enabled only via inputs_embeds).
        Returns mean attribution per site across pairs (shape [num_heads] for attn_head_out,
        [intermediate_size] for mlp_neuron, [hidden_size] for resid_post).
        """
        if len(plus_items) != len(minus_items):
            raise ValueError("plus_items and minus_items must have equal length")
        if not plus_items or not sites:
            return {}

        accum: dict[str, torch.Tensor] = {}
        count = 0

        for start in range(0, len(plus_items), self.cfg.batch_size):
            p_chunk = list(plus_items[start : start + self.cfg.batch_size])
            m_chunk = list(minus_items[start : start + self.cfg.batch_size])

            def _grad_pass(chunk: list[BatchItem]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
                acts: dict[str, torch.Tensor] = {}
                grads: dict[str, torch.Tensor] = {}

                def _make_reg(site: Site) -> HookRegistrationFn:
                    def _reg(hm: HookManager, model: nn.Module, spec: ArchitectureSpec, ctx: dict[str, Any]) -> None:
                        mod, point = resolve_site_module(model, spec, site)
                        pos = ctx["decision_pos"]

                        def _capture_and_retain(t: torch.Tensor) -> None:
                            t.retain_grad()
                            acts[site.key] = t

                        if point == "pre":
                            def _pre(_m: nn.Module, args: tuple[Any, ...]) -> None:
                                _capture_and_retain(args[0])
                            hm.add_forward_pre_hook(mod, _pre)
                        elif point == "post":
                            def _post(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
                                t, _ = unwrap_hidden(output)
                                _capture_and_retain(t)
                            hm.add_forward_hook(mod, _post)
                    return _reg

                regs = [_make_reg(s) for s in sites]
                logits, dec_pos = self._forward_chunk(chunk, interventions=regs, enable_grad=True)
                # Sum canonical logit diffs z = l_H - l_notH across batch
                z_terms = []
                for j, it in enumerate(chunk):
                    assert it.token_id_h is not None and it.token_id_not_h is not None
                    lv = logits[j, dec_pos[j]].to(dtype=torch.float32)
                    z_terms.append(lv[it.token_id_h] - lv[it.token_id_not_h])
                objective = torch.stack(z_terms).sum()
                objective.backward()
                self.tracker.record_backward(len(chunk), int(logits.shape[1]))

                act_out: dict[str, torch.Tensor] = {}
                grad_out: dict[str, torch.Tensor] = {}
                for s in sites:
                    t = acts[s.key]
                    assert t.grad is not None, f"Missing gradient at site {s.key}"
                    a_sel = extract_positions(t.detach(), dec_pos).to(dtype=torch.float32).cpu()
                    g_sel = extract_positions(t.grad.detach(), dec_pos).to(dtype=torch.float32).cpu()
                    if s.kind == "attn_head_out":
                        a_sel = a_sel.view(len(chunk), self.spec.num_attention_heads, self.spec.head_dim)
                        g_sel = g_sel.view(len(chunk), self.spec.num_attention_heads, self.spec.head_dim)
                    act_out[s.key] = a_sel
                    grad_out[s.key] = g_sel
                    t.grad = None
                return act_out, grad_out

            a_plus, g_plus = _grad_pass(p_chunk)
            a_minus, g_minus = _grad_pass(m_chunk)

            for s in sites:
                delta = a_plus[s.key] - a_minus[s.key]
                avg_grad = 0.5 * (g_plus[s.key] + g_minus[s.key])
                prod = avg_grad * delta
                if s.kind == "attn_head_out":
                    # Sum over head_dim -> [B, num_heads]
                    scores = prod.sum(dim=-1)
                else:
                    # [B, D] or [B, Dff]
                    scores = prod
                batch_sum = scores.sum(dim=0)
                accum[s.key] = batch_sum if s.key not in accum else (accum[s.key] + batch_sum)
            count += len(p_chunk)

        return {k: v / float(count) for k, v in accum.items()}

    def verify_noop_hooks(
        self,
        prompts: Sequence[RenderedPrompt],
        sites: Sequence[Site],
        atol: float = 1e-6,
        rtol: float = 1e-5,
    ) -> dict[str, float]:
        """Verify identity hooks match unmodified forwards within numerical tolerance."""
        base = self.score(prompts, return_logits=True)

        def _make_noop(site: Site) -> HookRegistrationFn:
            def _reg(hm: HookManager, model: nn.Module, spec: ArchitectureSpec, ctx: dict[str, Any]) -> None:
                mod, point = resolve_site_module(model, spec, site)
                pos = ctx["decision_pos"]
                if point == "pre":
                    def _pre(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                        x = args[0]
                        sel = extract_positions(x, pos)
                        x_new = replace_positions(x, pos, sel)
                        return (x_new, *args[1:])
                    hm.add_forward_pre_hook(mod, _pre)
                elif point == "post":
                    def _post(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
                        t, rewrap = unwrap_hidden(output)
                        sel = extract_positions(t, pos)
                        return rewrap(replace_positions(t, pos, sel))
                    hm.add_forward_hook(mod, _post)
            return _reg

        hooked = self.score(prompts, interventions=[_make_noop(s) for s in sites], return_logits=True)
        max_abs = 0.0
        for b, h in zip(base, hooked, strict=True):
            assert b.decision_logits is not None and h.decision_logits is not None
            diff = float((b.decision_logits - h.decision_logits).abs().max().item())
            max_abs = max(max_abs, diff)
            if not torch.allclose(b.decision_logits, h.decision_logits, atol=atol, rtol=rtol):
                raise AssertionError(
                    f"No-op hook equivalence failed for {b.item_id}: max_abs={diff:.3e} (atol={atol}, rtol={rtol})"
                )
        return {"max_abs_diff": max_abs, "atol": atol, "rtol": rtol}
