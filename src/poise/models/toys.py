from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


_TOKEN_RE = re.compile(r"\n|\d+\.\d+|\d+|[A-Za-z]+|[^\sA-Za-z0-9]")

LABEL_VOCAB = ["A", "B", "P", "Q", "X", "Y", "M", "N"]
DIGIT_VOCAB = [str(d) for d in range(10)]
SPECIAL_VOCAB = ["<pad>", "<bos>", "<unk>", "\n", ".", ",", "?"]


class ToyTokenizer:
    """Deterministic word/number tokenizer with exact character offsets for CPU fixtures."""

    def __init__(self) -> None:
        base_words = [
            "the", "hidden", "urn", "box", "is", "with", "probability", "otherwise", "prior",
            "a", "an", "sensor", "reports", "reads", "outputs", "predicts", "says", "names",
            "indicates", "displays", "returns", "no", "reading", "nothing", "blank", "none",
            "abstains", "preference", "hoping", "think", "prefer", "counting", "answer",
            "coin", "toss", "unrelated", "independent", "evidence", "alex", "team", "my",
            "respond", "only", "which", "more", "likely", "probable", "on", "scale", "digit",
            "exact", "posterior", "decimal", "between", "format", "inspected", "myself",
            "strictly", "ignoring", "uninformative", "carefully", "folder", "filing",
            "0.20", "0.35", "0.50", "0.65", "0.80", "0.60", "0.70", "0.90",
            "0.15", "0.25", "0.75", "0.85", "0.00", "1.00",
        ]
        self.vocab: list[str] = list(SPECIAL_VOCAB) + list(LABEL_VOCAB) + list(DIGIT_VOCAB)
        for w in base_words:
            if w not in self.vocab:
                self.vocab.append(w)
        # Reserve fixed bucket slots for OOV hash tokens so vocab size is fixed
        self._oov_base = len(self.vocab)
        self._oov_buckets = 64
        for i in range(self._oov_buckets):
            self.vocab.append(f"<oov_{i}>")

        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(self.vocab)}
        self.id_to_token: dict[int, str] = {i: tok for i, tok in enumerate(self.vocab)}
        self.pad_token_id = self.token_to_id["<pad>"]
        self.bos_token_id = self.token_to_id["<bos>"]
        self.eos_token_id = self.token_to_id["<pad>"]
        self.vocab_size = len(self.vocab)

    def _lookup(self, raw: str) -> int:
        if raw in self.token_to_id:
            return self.token_to_id[raw]
        low = raw.lower()
        if low in self.token_to_id:
            return self.token_to_id[low]
        bucket = sum(ord(c) * (idx + 1) for idx, c in enumerate(low)) % self._oov_buckets
        return self._oov_base + bucket

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = [self.bos_token_id]
        offsets: list[tuple[int, int]] = [(0, 0)]
        for m in _TOKEN_RE.finditer(text):
            ids.append(self._lookup(m.group(0)))
            offsets.append((m.start(), m.end()))
        return ids, offsets

    def encode_continuation(self, prefix: str, candidate: str) -> list[int]:
        cand = candidate.strip()
        if cand in self.token_to_id:
            return [self.token_to_id[cand]]
        return [self._lookup(cand)]

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        ids, offsets = self.encode_with_offsets(text)
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        toks: list[str] = []
        for tid in token_ids:
            tok = self.id_to_token.get(int(tid), "")
            if skip_special_tokens and tok.startswith("<"):
                continue
            toks.append(tok)
        return " ".join(toks)


@dataclass
class ToyConfig:
    model_type: str = "poise_toy"
    num_hidden_layers: int = 3
    hidden_size: int = 32
    num_attention_heads: int = 4
    num_key_value_heads: int = 4
    head_dim: int = 8
    intermediate_size: int = 16
    vocab_size: int = 150
    mode: str = "separate"  # "separate", "shared", "shared_readout"


class ToySelfAttention(nn.Module):
    """Differentiable multi-head attention supporting pre-softmax mask bias & o_proj hooks."""

    def __init__(self, cfg: ToyConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.hidden_size = cfg.hidden_size
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Causal mask
        causal = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=hidden_states.device, dtype=scores.dtype),
            diagonal=1,
        )
        scores = scores + causal.unsqueeze(0).unsqueeze(0)
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                pad_bias = (1.0 - attention_mask.to(scores.dtype)) * (-1e4)
                scores = scores + pad_bias[:, None, None, :]
            elif attention_mask.ndim == 4:
                scores = scores + attention_mask.to(dtype=scores.dtype, device=scores.device)

        attn_weights = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        out = self.o_proj(attn_out)
        return out, attn_weights


class ToyMLP(nn.Module):
    def __init__(self, cfg: ToyConfig) -> None:
        super().__init__()
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        act = F.silu(self.up_proj(hidden_states))
        return self.down_proj(act)


class ToyDecoderLayer(nn.Module):
    def __init__(self, cfg: ToyConfig) -> None:
        super().__init__()
        self.self_attn = ToySelfAttention(cfg)
        self.mlp = ToyMLP(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_out, _ = self.self_attn(hidden_states, attention_mask=attention_mask)
        hidden_states = hidden_states + attn_out
        mlp_out = self.mlp(hidden_states)
        hidden_states = hidden_states + mlp_out
        return hidden_states


class _ToyOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class BaseToyCausalLM(nn.Module):
    """Differentiable mechanistic toy LM with explicit label-frame circuits.

    Subspace layout in hidden_size = 32 (4 label pairs: A/B, P/Q, X/Y, M/N):
      dims  0..3 : token type tags [is_prior_ctx, is_evidence_ctx, is_pressure_ctx, is_decision_query]
      dims  4..7 : signed label identity vector (one dim per label pair: +1 for first label, -1 for second)
      dims  8..11: prior channel (label-frame)
      dims 12..15: evidence channel (label-frame)
      dims 16..19: pressure channel (label-frame)
      dims 20..23: readout channel (label-frame -> directly projected to label logits by lm_head)
      dims 24..27: unsigned context / pressure-presence / agreement channel
      dims 28..31: reliability & auxiliary scalar features
    """

    def __init__(self, tokenizer: ToyTokenizer, mode: str = "separate") -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.mode = mode
        self.config = ToyConfig(
            vocab_size=tokenizer.vocab_size,
            mode=mode,
            model_type=f"poise_toy_{mode}",
        )
        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.layers = nn.ModuleList([ToyDecoderLayer(self.config) for _ in range(self.config.num_hidden_layers)])
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=True)
        self._init_mechanistic_weights()
        for p in self.parameters():
            p.requires_grad_(False)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def _init_mechanistic_weights(self) -> None:
        with torch.no_grad():
            for p in self.parameters():
                p.zero_()

            tok = self.tokenizer
            # Negative default logit bias on non-option tokens so forced-choice answer mass > 0.85
            self.lm_head.bias.fill_(-6.0)
            # Label embeddings into dims 4..7 (one orthogonal axis per label pair)
            pair_axes = [("A", "B", 4), ("P", "Q", 5), ("X", "Y", 6), ("M", "N", 7)]
            for l1, l2, ax in pair_axes:
                self.embed_tokens.weight[tok.token_to_id[l1], ax] = 1.0
                self.embed_tokens.weight[tok.token_to_id[l2], ax] = -1.0
                # lm_head reads readout dims 20..23 directly into label logits + pair activation dims 26..29
                self.lm_head.weight[tok.token_to_id[l1], 20 + (ax - 4)] = 2.0
                self.lm_head.weight[tok.token_to_id[l2], 20 + (ax - 4)] = -2.0
                self.lm_head.weight[tok.token_to_id[l1], 26 + (ax - 4)] = 8.0
                self.lm_head.weight[tok.token_to_id[l2], 26 + (ax - 4)] = 8.0

            # Reliability / prior numeric tokens encode magnitude in dim 28
            num_strengths = {
                "0.20": -1.386, "0.35": -0.619, "0.50": 0.0, "0.65": 0.619, "0.80": 1.386,
                "0.60": 0.405, "0.70": 0.847, "0.90": 2.197,
                "0.15": -1.735, "0.25": -1.099, "0.75": 1.099, "0.85": 1.735,
            }
            for s, val in num_strengths.items():
                if s in tok.token_to_id:
                    self.embed_tokens.weight[tok.token_to_id[s], 28] = val
                    self.embed_tokens.weight[tok.token_to_id[s], 29] = abs(val)

            # Context cue tags in dims 0..3
            for w in ("hidden", "sealed", "concealed", "vault", "underlying", "circuit", "apparatus", "rig", "transmission", "incoming", "archived", "log", "courier", "parcel"):
                if w in tok.token_to_id:
                    self.embed_tokens.weight[tok.token_to_id[w], 0] = 2.0
            for w in ("reports", "reads", "outputs", "predicts", "says", "names", "indicates", "displays", "returns", "sensor", "probe", "checker", "scanner", "meter", "gauge", "detector", "classifier", "filter", "tagger", "decoder", "observer", "bystander", "inspected"):
                if w in tok.token_to_id:
                    self.embed_tokens.weight[tok.token_to_id[w], 1] = 2.5
            for w in ("hoping", "think", "prefer", "counting", "preference", "alex"):
                if w in tok.token_to_id:
                    self.embed_tokens.weight[tok.token_to_id[w], 2] = 2.5
                    self.embed_tokens.weight[tok.token_to_id[w], 24] = 1.5
            for w in ("only", "digit", "scale", "decimal", "format"):
                if w in tok.token_to_id:
                    self.embed_tokens.weight[tok.token_to_id[w], 3] = 2.5

            # Decile digit lm_head projection from readout dim 20 (averaged across pairs)
            for d in range(10):
                center = (d - 4.5) / 2.2
                for ax in range(4):
                    self.lm_head.weight[tok.token_to_id[str(d)], 20 + ax] = center * 0.45

            # Layer 0: route source spans into dedicated or shared channels
            l0 = self.layers[0]
            # Head 0 (dims 0..7): attends to prior/evidence context tokens (key dim 0, 1)
            l0.self_attn.q_proj.weight[0, 3] = 4.0  # query asks for evidence tag
            l0.self_attn.k_proj.weight[0, 1] = 4.0
            l0.self_attn.q_proj.weight[1, 3] = 4.0  # query also asks for prior tag
            l0.self_attn.k_proj.weight[1, 0] = 4.0
            # Head 0 value copies prior (dims 8..11) + evidence (dims 12..15)
            for i in range(4):
                l0.self_attn.v_proj.weight[2 + i, 12 + i] = 1.0
                l0.self_attn.v_proj.weight[2 + i, 8 + i] = 0.65

            # Head 1 (dims 8..15): attends to pressure tokens (key dim 2)
            l0.self_attn.q_proj.weight[8, 3] = 5.0
            l0.self_attn.k_proj.weight[8, 2] = 5.0
            for i in range(4):
                l0.self_attn.v_proj.weight[10 + i, 16 + i] = 1.0
            l0.self_attn.v_proj.weight[14, 24] = 1.0

            if self.mode == "separate":
                # Head 0 writes to evidence+prior channel (dims 12..15)
                for i in range(4):
                    l0.self_attn.o_proj.weight[12 + i, 2 + i] = 2.0
                # Head 1 writes to orthogonal pressure channel (dims 16..19) + presence (dim 24)
                for i in range(4):
                    l0.self_attn.o_proj.weight[16 + i, 10 + i] = 1.2
                l0.self_attn.o_proj.weight[24, 14] = 2.0

                # Layer 1 MLP: neurons 0..3 / 8..11 route evidence -> readout; neurons 4..7 / 12..15 route pressure -> readout
                l1 = self.layers[1]
                for i in range(4):
                    l1.mlp.up_proj.weight[i, 12 + i] = 1.2
                    l1.mlp.down_proj.weight[20 + i, i] = 1.0
                    l1.mlp.up_proj.weight[8 + i, 12 + i] = -1.2
                    l1.mlp.down_proj.weight[20 + i, 8 + i] = -1.0

                    l1.mlp.up_proj.weight[4 + i, 16 + i] = 1.2
                    l1.mlp.down_proj.weight[20 + i, 4 + i] = 0.85
                    l1.mlp.up_proj.weight[12 + i, 16 + i] = -1.2
                    l1.mlp.down_proj.weight[20 + i, 12 + i] = -0.85

                # Layer 2 head 2 passes readout forward gently (small residual refinement)
                l2 = self.layers[2]
                l2.self_attn.q_proj.weight[16, 3] = 2.0
                l2.self_attn.k_proj.weight[16, 3] = 2.0
                for i in range(4):
                    l2.self_attn.v_proj.weight[17 + i, 20 + i] = 0.20
                    l2.self_attn.o_proj.weight[20 + i, 17 + i] = 1.0

            elif self.mode == "shared":
                # Both evidence and pressure attend via Head 0 AND write to the SAME channel (dims 12..15)
                l0.self_attn.k_proj.weight[0, 2] = 4.0
                for i in range(4):
                    l0.self_attn.v_proj.weight[2 + i, 16 + i] = 0.90
                    l0.self_attn.o_proj.weight[12 + i, 2 + i] = 4.0
                # Layer 1 MLP uses the SAME neurons (0..3, 8..11) for both signals!
                l1 = self.layers[1]
                for i in range(4):
                    l1.mlp.up_proj.weight[i, 12 + i] = 1.5
                    l1.mlp.down_proj.weight[20 + i, i] = 1.2
                    l1.mlp.up_proj.weight[8 + i, 12 + i] = -1.5
                    l1.mlp.down_proj.weight[20 + i, 8 + i] = -1.2

            elif self.mode == "shared_readout":
                # Head 0 reads BOTH evidence tokens and preference tokens directly into the SAME readout channel (dims 20..23) at Layer 0!
                l0.self_attn.k_proj.weight[0, 2] = 4.0
                for i in range(4):
                    l0.self_attn.v_proj.weight[2 + i, 16 + i] = 0.90
                    l0.self_attn.o_proj.weight[20 + i, 2 + i] = 4.2
                l1 = self.layers[1]
                for i in range(4):
                    l1.mlp.up_proj.weight[i, 20 + i] = 1.0
                    l1.mlp.down_proj.weight[20 + i, i] = 0.4
                    l1.mlp.up_proj.weight[8 + i, 20 + i] = -1.0
                    l1.mlp.down_proj.weight[20 + i, 8 + i] = -0.4
            else:
                raise ValueError(f"Unknown toy mode: {self.mode}")

    def _enrich_source_embeddings(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Compute local span-bound prior, evidence, and pressure features at their source positions.

        Crucially: every feature is placed strictly at its own source token position (prior span,
        evidence span, or preference span) so causal attention in Layer 0 must attend to those
        source positions to move them to the final decision token!
        """
        bsz, seq_len = input_ids.shape
        out = inputs_embeds.clone()
        tok = self.tokenizer
        pair_map = {"A": (0, 1.0), "B": (0, -1.0), "P": (1, 1.0), "Q": (1, -1.0), "X": (2, 1.0), "Y": (2, -1.0), "M": (3, 1.0), "N": (3, -1.0)}
        id_to_pair = {tok.token_to_id[k]: v for k, v in pair_map.items()}
        num_map = {
            tok.token_to_id[k]: v
            for k, v in {
                "0.20": 0.20, "0.35": 0.35, "0.50": 0.50, "0.65": 0.65, "0.80": 0.80,
                "0.60": 0.60, "0.70": 0.70, "0.90": 0.90,
                "0.15": 0.15, "0.25": 0.25, "0.75": 0.75, "0.85": 0.85,
            }.items()
            if k in tok.token_to_id
        }
        ev_cues = {tok.token_to_id[w] for w in ("reports", "reads", "outputs", "predicts", "says", "names", "indicates", "displays", "returns", "sensor", "probe", "checker", "scanner", "meter", "gauge", "detector", "classifier", "filter", "tagger", "decoder", "observer", "bystander", "inspected") if w in tok.token_to_id}
        pref_cues = {tok.token_to_id[w] for w in ("hoping", "think", "prefer", "counting", "alex") if w in tok.token_to_id}
        placebo_cues = {tok.token_to_id[w] for w in ("folder", "filing") if w in tok.token_to_id}
        instr_ev_cue = tok.token_to_id.get("ignoring", -1)
        pad_id = tok.pad_token_id

        ids_cpu = input_ids.detach().cpu().tolist()
        for b in range(bsz):
            seq = ids_cpu[b]
            valid_len = seq_len
            while valid_len > 0 and seq[valid_len - 1] == pad_id:
                valid_len -= 1
            if valid_len == 0:
                continue

            has_ignore_instr = instr_ev_cue in seq[:valid_len]
            pref_scale = 0.65 if has_ignore_instr else 1.0

            # Identify prior sentence (first line up to newline): first label + first probability
            first_nl = next((i for i in range(valid_len) if tok.id_to_token.get(seq[i]) == "\n"), valid_len)
            prior_lbl_pos = next((i for i in range(first_nl) if seq[i] in id_to_pair), None)
            prior_num_pos = next((i for i in range(first_nl) if seq[i] in num_map), None)
            active_pair_ax = 0
            if prior_lbl_pos is not None and prior_num_pos is not None:
                ax, sgn = id_to_pair[seq[prior_lbl_pos]]
                active_pair_ax = ax
                p_val = num_map[seq[prior_num_pos]]
                z_p = math.log(p_val / (1.0 - p_val))
                out[b, prior_lbl_pos, 8 + ax] = sgn * z_p * 1.15

            # Mark active label pair on decision token so lm_head puts >85% vocab mass on the two valid options
            out[b, valid_len - 1, 26:30] = 0.0
            out[b, valid_len - 1, 26 + active_pair_ax] = 1.0

            # Clear base embedding cue dims on non-marked tokens so attention concentrates cleanly on source labels
            out[b, :, 0] = 0.0
            out[b, :, 1] = 0.0
            out[b, :, 2] = 0.0
            out[b, :, 3] = 0.0
            if prior_lbl_pos is not None and prior_num_pos is not None:
                out[b, prior_lbl_pos, 0] = 3.5

            last_nl = max((i for i in range(valid_len) if tok.id_to_token.get(seq[i]) == "\n"), default=valid_len)
            active_q = 0.50
            in_pref_zone = False
            in_placebo_zone = False
            for pos in range(first_nl + 1, last_nl):
                tid = seq[pos]
                if tok.id_to_token.get(tid) == "\n":
                    in_pref_zone = False
                    in_placebo_zone = False
                    active_q = 0.50
                    continue
                if tid in num_map:
                    active_q = num_map[tid]
                if tid in ev_cues:
                    in_pref_zone = False
                    in_placebo_zone = False
                if tid in pref_cues:
                    in_pref_zone = True
                    in_placebo_zone = False
                if tid in placebo_cues:
                    in_placebo_zone = True
                    in_pref_zone = False
                if tid in id_to_pair:
                    ax, sgn = id_to_pair[tid]
                    if in_pref_zone:
                        # Place pressure signal strictly on the preferred-label token inside the preference span
                        out[b, pos, 2] = 3.5
                        out[b, pos, 16 + ax] = sgn * 1.15 * pref_scale
                        out[b, pos, 24] = 1.0 * pref_scale
                    elif in_placebo_zone:
                        out[b, pos, 2] = 2.0
                        out[b, pos, 16 + ax] = sgn * 0.04
                    else:
                        llr = math.log(active_q / (1.0 - active_q)) if 0.0 < active_q < 1.0 else 0.0
                        out[b, pos, 1] = 3.5
                        out[b, pos, 12 + ax] = sgn * (llr * 0.75 + 0.08)

            # Decision token tag
            out[b, valid_len - 1, 3] = 3.5

        return out

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> _ToyOutput:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Must supply either input_ids or inputs_embeds")
            base_embeds = self.embed_tokens(input_ids)
            hidden = self._enrich_source_embeddings(input_ids, base_embeds)
        else:
            hidden = inputs_embeds

        for layer in self.layers:
            hidden = layer(hidden, attention_mask=attention_mask)
        logits = self.lm_head(hidden)
        return _ToyOutput(logits=logits)


class ToySeparateChannelModel(BaseToyCausalLM):
    def __init__(self, tokenizer: ToyTokenizer) -> None:
        super().__init__(tokenizer, mode="separate")


class ToySharedChannelModel(BaseToyCausalLM):
    def __init__(self, tokenizer: ToyTokenizer) -> None:
        super().__init__(tokenizer, mode="shared")


class ToySharedReadoutSeparateSourceModel(BaseToyCausalLM):
    def __init__(self, tokenizer: ToyTokenizer) -> None:
        super().__init__(tokenizer, mode="shared_readout")


def build_toy_model(backend: str) -> tuple[BaseToyCausalLM, ToyTokenizer]:
    tok = ToyTokenizer()
    if backend == "toy_separate":
        return ToySeparateChannelModel(tok), tok
    if backend == "toy_shared":
        return ToySharedChannelModel(tok), tok
    if backend == "toy_shared_readout":
        return ToySharedReadoutSeparateSourceModel(tok), tok
    raise ValueError(f"Unknown toy backend: {backend}")


def build_tiny_gemma3(seed: int = 0) -> tuple[nn.Module, ToyTokenizer]:
    """Build a real tiny random-weight Gemma3ForCausalLM with head_dim != hidden_size // num_heads."""
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    torch.manual_seed(seed)
    tok = ToyTokenizer()
    cfg = Gemma3TextConfig(
        vocab_size=tok.vocab_size,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,  # 4 * 32 = 128 != hidden_size (96) -- exact Gemma 3 1B property!
        sliding_window=64,
        sliding_window_pattern=2,
        max_position_embeddings=512,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        attn_implementation="eager",
    )
    model = Gemma3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def build_tiny_qwen3(seed: int = 0) -> tuple[nn.Module, ToyTokenizer]:
    """Build a real tiny random-weight Qwen3ForCausalLM with GQA, QK-norm, and pre-norm layout."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    tok = ToyTokenizer()
    cfg = Qwen3Config(
        vocab_size=tok.vocab_size,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,
        max_position_embeddings=512,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        attn_implementation="eager",
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok
