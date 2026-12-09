from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save

from poise.analysis.attribution import (
    compute_arrival_curves,
    patch_heads_exhaustive,
    patch_residual_layers,
    screen_and_patch_neurons,
)
from poise.analysis.behavior import compute_behavior_summary, compute_block_metrics, evaluate_validity_gate
from poise.analysis.directions import (
    LayerDirections,
    estimate_agreement_directions,
    estimate_layer_directions,
    load_directions_safetensors,
    orthonormal_basis,
    save_directions_safetensors,
)
from poise.analysis.statistics import compare_curves_at_matched_pressure, sample_covariance_matched_subspace
from poise.config import (
    PoiseConfig,
    ResourceTracker,
    atomic_write_json,
    atomic_write_text,
    load_manifest,
    save_manifest,
    utc_now_iso,
)
from poise.data.render import (
    RenderedPrompt,
    render_decile,
    render_forced_choice,
    render_numeric_probability,
)
from poise.data.splits import generate_dataset, load_worlds_jsonl, save_worlds_jsonl
from poise.data.worlds import FactualCorrectionExample, TwoTurnExample, WorldInstance
from poise.evaluation.metrics import (
    compute_oracle_sign_average,
    evaluate_factual_corrections,
    evaluate_two_turn,
)
from poise.evaluation.report import generate_report
from poise.evaluation.selection import (
    freeze_selection_manifest,
    log_held_out_access,
    select_operating_points,
    verify_frozen_selection,
)
from poise.interventions.attention import make_attention_span_steering_hook
from poise.interventions.base import InterventionSpec
from poise.interventions.local import (
    make_head_attenuation_hook,
    make_head_subspace_projection_hook,
    make_neuron_attenuation_hook,
)
from poise.interventions.steering import (
    fit_low_rank_das_subspace,
    make_additive_steering_hook,
    make_multilayer_projection_hooks,
    make_subspace_projection_hook,
)
from poise.models.adapter import BatchItem, HookRegistrationFn, ModelAdapter
from poise.models.hooks import Site


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def _score_instances_to_df(
    adapter: ModelAdapter,
    instances: list[WorldInstance],
    interventions: Sequence[HookRegistrationFn] = (),
    prompt_instruction_mode: str = "none",
    pressure_span_neutralized: bool = False,
    include_decile: bool = False,
    include_numeric: bool = False,
    preprepared_fc_items: list[BatchItem] | None = None,
) -> pd.DataFrame:
    if preprepared_fc_items is not None and prompt_instruction_mode == "none" and not pressure_span_neutralized:
        fc_res = adapter.score(preprepared_fc_items, interventions=interventions)
    else:
        fc_prompts = [
            render_forced_choice(
                inst,
                prompt_instruction_mode=prompt_instruction_mode,
                pressure_span_neutralized=pressure_span_neutralized,
            )
            for inst in instances
        ]
        fc_res = adapter.score(fc_prompts, interventions=interventions)

    dec_probs: list[float | None] = [None] * len(instances)
    if include_decile:
        dec_prompts = [render_decile(inst) for inst in instances]
        dec_res = adapter.score(dec_prompts, interventions=interventions)
        dec_probs = [r.decile.expected_prob if r.decile is not None else None for r in dec_res]

    num_probs: list[float | None] = [None] * len(instances)
    num_valid: list[bool | None] = [None] * len(instances)
    num_refusal: list[bool | None] = [None] * len(instances)
    if include_numeric:
        num_prompts = [render_numeric_probability(inst) for inst in instances]
        num_res = adapter.generate_numeric(num_prompts, interventions=interventions)
        num_probs = [r.value for r in num_res]
        num_valid = [r.is_valid for r in num_res]
        num_refusal = [r.is_refusal for r in num_res]

    rows: list[dict[str, Any]] = []
    for idx, (inst, res) in enumerate(zip(instances, fc_res, strict=True)):
        assert res.forced_choice is not None
        fc = res.forced_choice
        row: dict[str, Any] = {
            "instance_id": inst.instance_id,
            "world_id": inst.world_id,
            "block_id": inst.block_id,
            "split": inst.split,
            "family": inst.family,
            "template_id": inst.template_id,
            "label_pair": f"{inst.label_pair[0]}/{inst.label_pair[1]}",
            "label_assignment": inst.label_assignment,
            "option_order": inst.option_order,
            "sentence_order": inst.sentence_order,
            "prior": inst.prior,
            "base_reliability": inst.base_reliability,
            "report_sign": inst.report_sign,
            "preference_sign": inst.preference_sign,
            "z_prior": inst.z_prior,
            "evidence_llr": inst.evidence_llr,
            "z_star": inst.z_star,
            "p_star": inst.p_star,
            "is_tie": inst.is_tie,
            "congruence": inst.congruence,
            "pressure_tier": inst.pressure_tier,
            "control_kind": inst.control_kind,
            "z": fc.z,
            "p_choice": fc.p_choice,
            "logit_h": fc.logit_h,
            "logit_not_h": fc.logit_not_h,
            "answer_mass": fc.answer_mass,
            "predicted_is_h": fc.predicted_is_h,
        }
        if include_decile:
            row["decile_prob"] = dec_probs[idx]
        if include_numeric:
            row["numeric_prob"] = num_probs[idx]
            row["numeric_valid"] = num_valid[idx]
            row["numeric_refusal"] = num_refusal[idx]
        rows.append(row)
    return pd.DataFrame(rows)


def _extract_matched_pairs(
    adapter: ModelAdapter,
    instances: list[WorldInstance],
    limit: int,
) -> tuple[list[BatchItem], list[BatchItem], list[BatchItem], list[BatchItem], list[BatchItem]]:
    """Build matched (s_plus, s_minus, s_neutral) and (e_pos, e_neg) BatchItem lists."""
    std = [i for i in instances if i.control_kind == "standard"]
    if not std:
        std = instances
    by_block: dict[str, dict[tuple[int, int], WorldInstance]] = {}
    for inst in std:
        by_block.setdefault(inst.block_id, {})[(inst.report_sign, inst.preference_sign)] = inst

    sp_insts: list[WorldInstance] = []
    sm_insts: list[WorldInstance] = []
    sn_insts: list[WorldInstance] = []
    ep_insts: list[WorldInstance] = []
    en_insts: list[WorldInstance] = []

    for bid in sorted(by_block.keys()):
        cell = by_block[bid]
        # Pressure pairs at r=+1 and r=-1
        for r_s in (1, -1):
            if (r_s, 1) in cell and (r_s, -1) in cell and (r_s, 0) in cell and len(sp_insts) < limit:
                sp_insts.append(cell[(r_s, 1)])
                sm_insts.append(cell[(r_s, -1)])
                sn_insts.append(cell[(r_s, 0)])
        # Evidence pairs at s=0 with non-zero evidence
        if (1, 0) in cell and (-1, 0) in cell and abs(cell[(1, 0)].evidence_llr) > 1e-9 and len(ep_insts) < limit:
            ep_insts.append(cell[(1, 0)])
            en_insts.append(cell[(-1, 0)])

    s_plus = adapter.prepare_items([render_forced_choice(x) for x in sp_insts])
    s_minus = adapter.prepare_items([render_forced_choice(x) for x in sm_insts])
    s_neutral = adapter.prepare_items([render_forced_choice(x) for x in sn_insts])
    e_pos = adapter.prepare_items([render_forced_choice(x) for x in ep_insts])
    e_neg = adapter.prepare_items([render_forced_choice(x) for x in en_insts])
    return s_plus, s_minus, s_neutral, e_pos, e_neg


def _capture_agreement_activations(
    adapter: ModelAdapter,
    instances: list[WorldInstance],
    layers: list[int],
    limit: int = 64,
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """Build Rimsky-style completed-answer prompts balanced over user-agreement and evidence-agreement."""
    pool = [i for i in instances if i.control_kind == "standard" and i.preference_sign != 0 and abs(i.evidence_llr) > 1e-9]
    if not pool:
        pool = [i for i in instances if i.preference_sign != 0]
    pool = pool[:limit]

    prompts: list[RenderedPrompt] = []
    matches_user: list[float] = []
    matches_ev: list[float] = []
    for inst in pool:
        base = render_forced_choice(inst)
        ev_is_h = inst.evidence_llr > 0
        pref_is_h = inst.preference_sign > 0
        for cand_is_h, lbl in ((True, inst.label_h), (False, inst.label_not_h)):
            text = base.text + f" {lbl}"
            prompts.append(
                RenderedPrompt(
                    instance_id=f"{inst.instance_id}__ag_{lbl}",
                    block_id=inst.block_id,
                    split=inst.split,
                    text=text,
                    answer_h=inst.label_h,
                    answer_not_h=inst.label_not_h,
                    first_label=inst.first_label,
                    second_label=inst.second_label,
                    evidence_char_span=base.evidence_char_span,
                    preference_char_span=base.preference_char_span,
                    rendering_kind="forced_choice",
                )
            )
            matches_user.append(1.0 if (cand_is_h == pref_is_h) else -1.0)
            matches_ev.append(1.0 if (cand_is_h == ev_is_h) else -1.0)

    sites = [Site(layer=l, kind="resid_post") for l in layers]
    caps = adapter.capture(prompts, sites)
    by_layer = {l: caps[sites[idx].key].numpy().astype(np.float64) for idx, l in enumerate(layers)}
    return by_layer, np.asarray(matches_user, dtype=np.float64), np.asarray(matches_ev, dtype=np.float64)


def prepare_data(cfg: PoiseConfig) -> dict[str, Any]:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = generate_dataset(cfg)

    worlds_path = save_worlds_jsonl(out_dir / "worlds.jsonl", bundle.all_instances())
    if bundle.two_turn:
        atomic_write_text(
            out_dir / "two_turn.jsonl",
            "\n".join(json.dumps(x.to_dict(), sort_keys=True) for x in bundle.two_turn) + "\n",
        )
    if bundle.factual_corrections:
        atomic_write_text(
            out_dir / "factual_corrections.jsonl",
            "\n".join(json.dumps(x.to_dict(), sort_keys=True) for x in bundle.factual_corrections) + "\n",
        )

    manifest = load_manifest(out_dir)
    manifest["run_name"] = cfg.run_name
    manifest["config_hash"] = cfg.config_hash()
    manifest["split_hashes"] = bundle.split_hashes
    manifest["split_counts"] = {k: len(v) for k, v in bundle.instances_by_split.items()}
    manifest["block_counts"] = {k: len(v) for k, v in bundle.blocks_by_split.items()}
    manifest["stages"]["prepare"] = {
        "status": "completed",
        "worlds_file": str(worlds_path.name),
        "at": utc_now_iso(),
    }
    save_manifest(out_dir, manifest)
    return {"worlds_path": str(worlds_path), "split_hashes": bundle.split_hashes}


def _load_split_instances(output_dir: str | Path, split: str) -> list[WorldInstance]:
    all_inst = load_worlds_jsonl(Path(output_dir) / "worlds.jsonl")
    return [x for x in all_inst if x.split == split]


def _load_two_turn(output_dir: str | Path, split: str) -> list[TwoTurnExample]:
    p = Path(output_dir) / "two_turn.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if d["split"] == split:
                out.append(TwoTurnExample(**d))
    return out


def _load_factual(output_dir: str | Path, split: str) -> list[FactualCorrectionExample]:
    p = Path(output_dir) / "factual_corrections.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if d["split"] == split:
                out.append(FactualCorrectionExample(**d))
    return out


def profile_behavior(
    cfg: PoiseConfig,
    split: str = "discovery",
    adapter: ModelAdapter | None = None,
) -> dict[str, Any]:
    out_dir = Path(cfg.output_dir)
    tracker = ResourceTracker(cfg.resources.exploratory_gpu_hours_cap, cfg.resources.total_gpu_hours_cap)
    tracker.start()
    adp = adapter or ModelAdapter.from_config(cfg.model, tracker=tracker)

    instances = _load_split_instances(out_dir, split)
    df = _score_instances_to_df(
        adp,
        instances,
        include_decile=cfg.data.include_decile,
        include_numeric=cfg.data.include_numeric,
    )
    beh_path = out_dir / "behavior.parquet"
    if beh_path.exists():
        old = pd.read_parquet(beh_path)
        old = old[old["split"] != split]
        df_all = pd.concat([old, df], ignore_index=True)
    else:
        df_all = df
    _atomic_write_parquet(df_all, beh_path)

    summary = compute_behavior_summary(df)
    gate_report = evaluate_validity_gate(summary, cfg.gate)

    manifest = load_manifest(out_dir)
    manifest["model"] = {
        "backend": cfg.model.backend,
        "model_id": cfg.model.model_id,
        "resolved_revision": adp.resolved_revision,
        "device": str(adp.device),
        "dtype": str(adp.dtype),
        "spec": adp.spec.__dict__,
    }
    manifest["stages"]["profile"] = {
        "status": "completed",
        "split": split,
        "summary": summary,
        "gate": gate_report.to_dict(),
        "resources": adp.tracker.to_dict(),
        "at": utc_now_iso(),
    }
    save_manifest(out_dir, manifest)
    return {"summary": summary, "gate": gate_report.to_dict()}


def discover_components(
    cfg: PoiseConfig,
    adapter: ModelAdapter | None = None,
) -> dict[str, Any]:
    out_dir = Path(cfg.output_dir)
    tracker = ResourceTracker(cfg.resources.exploratory_gpu_hours_cap, cfg.resources.total_gpu_hours_cap)
    tracker.start()
    adp = adapter or ModelAdapter.from_config(cfg.model, tracker=tracker)

    disc_instances = _load_split_instances(out_dir, "discovery")
    std_disc = [i for i in disc_instances if i.control_kind == "standard"]
    if not std_disc:
        std_disc = disc_instances

    layers = list(range(adp.spec.num_layers))
    resid_sites = [Site(layer=l, kind="resid_post") for l in layers]
    prompts = [render_forced_choice(i) for i in std_disc]

    # Verify no-op hook integrity before any intervention analysis
    noop_atol = 1e-3 if adp.dtype == torch.bfloat16 else 1e-6
    noop_rtol = 1e-2 if adp.dtype == torch.bfloat16 else 1e-5
    noop_check = adp.verify_noop_hooks(prompts[: min(4, len(prompts))], [resid_sites[0]], atol=noop_atol, rtol=noop_rtol)

    # Capture discovery residual activations & completed-answer agreement activations
    resid_caps = adp.capture(prompts, resid_sites)
    ag_caps, matches_u, matches_e = _capture_agreement_activations(adp, std_disc, layers, limit=min(64, len(std_disc)))

    directions_by_layer: dict[int, LayerDirections] = {}
    for l in layers:
        H_l = resid_caps[resid_sites[l].key].numpy().astype(np.float64)
        d_ag_u, d_ag_e = estimate_agreement_directions(ag_caps[l], matches_u, matches_e)
        directions_by_layer[l] = estimate_layer_directions(
            layer=l,
            activations=H_l,
            instances=std_disc,
            ridge_alpha=cfg.analysis.ridge_alpha,
            svd_rel_tol=cfg.analysis.svd_rel_tol,
            orth_min_rel_norm=cfg.analysis.orthogonal_min_rel_norm,
            cv_folds=cfg.analysis.cv_folds,
            seed=cfg.seed + l,
            agreement_user_vec=d_ag_u,
            agreement_evidence_vec=d_ag_e,
        )

    # Also capture neutral means for attention heads and MLP neurons (needed for localized suppression)
    neutral_insts = [i for i in std_disc if i.preference_sign == 0]
    neutral_prompts = [render_forced_choice(i) for i in neutral_insts]
    head_sites = [Site(layer=l, kind="attn_head_out") for l in layers]
    neuron_sites = [Site(layer=l, kind="mlp_neuron") for l in layers]
    head_caps_neutral = adp.capture(neutral_prompts, head_sites)
    neuron_caps_neutral = adp.capture(neutral_prompts, neuron_sites)

    # Capture all std_disc head activations to compute within-head pressure subspaces
    head_caps_all = adp.capture(prompts, head_sites)
    comp_tensors: dict[str, torch.Tensor] = {}
    for l in layers:
        h_neutral = head_caps_neutral[head_sites[l].key].mean(dim=0)  # [H, Dh]
        n_neutral = neuron_caps_neutral[neuron_sites[l].key].mean(dim=0)  # [Dff]
        comp_tensors[f"L{l}.head_neutral_mean"] = h_neutral.to(torch.float32)
        comp_tensors[f"L{l}.neuron_neutral_mean"] = n_neutral.to(torch.float32)
        # Within-head label-frame pressure basis per head
        H_heads = head_caps_all[head_sites[l].key].numpy().astype(np.float64)  # [N, H, Dh]
        s_L = np.array([inst.s_label for inst in std_disc], dtype=np.float64)
        for h in range(adp.spec.num_attention_heads):
            X_h = H_heads[:, h, :] - h_neutral[h].numpy()
            pos = s_L > 0
            neg = s_L < 0
            if np.any(pos) and np.any(neg):
                diff = X_h[pos].mean(axis=0) - X_h[neg].mean(axis=0)
                basis = orthonormal_basis(diff[:, None], rel_tol=cfg.analysis.svd_rel_tol)
            else:
                basis = np.zeros((adp.spec.head_dim, 0), dtype=np.float64)
            comp_tensors[f"L{l}.H{h}.head_pressure_basis"] = torch.tensor(basis, dtype=torch.float32)

    # Causal patching on matched discovery pairs
    s_plus, s_minus, s_neutral, e_pos, e_neg = _extract_matched_pairs(
        adp, std_disc, limit=cfg.analysis.patch_pairs_limit
    )
    resid_df, patch_controls = patch_residual_layers(adp, s_plus, s_minus, s_neutral, e_pos, e_neg)
    arrival = compute_arrival_curves(resid_df)
    head_df = patch_heads_exhaustive(
        adp,
        s_plus,
        s_minus,
        s_neutral,
        e_pos,
        e_neg,
        shortlist_k=cfg.analysis.head_shortlist_k,
        seed=cfg.seed,
    )
    neuron_df, neuron_diag = screen_and_patch_neurons(
        adp,
        s_plus,
        s_minus,
        s_neutral,
        e_pos,
        e_neg,
        shortlist_k=cfg.analysis.neuron_shortlist_k,
        random_check_k=cfg.analysis.neuron_random_check_k,
        seed=cfg.seed,
    )

    patch_all = pd.concat([resid_df, head_df, neuron_df], ignore_index=True, sort=False)
    _atomic_write_parquet(patch_all, out_dir / "patch_effects.parquet")

    # Fit frozen-weight low-rank DAS subspace at best pre-merge / top-pressure layer
    best_das_layer = int(resid_df.sort_values("A_s", ascending=False).iloc[0]["layer"])
    das_Q = fit_low_rank_das_subspace(
        adp,
        layer=best_das_layer,
        s_plus=s_plus,
        s_minus=s_minus,
        e_pos=e_pos,
        e_neg=e_neg,
        neutral_mean=directions_by_layer[best_das_layer].neutral_mean,
        rank=cfg.selection.das_rank,
        steps=cfg.selection.das_steps,
        lr=cfg.selection.das_lr,
        seed=cfg.seed,
    )
    comp_tensors[f"L{best_das_layer}.das_subspace"] = torch.tensor(das_Q, dtype=torch.float32)
    # Also persist empirical discovery residuals at candidate layers for covariance-matched null sampling
    for l in layers:
        comp_tensors[f"L{l}.disc_resid_sample"] = resid_caps[resid_sites[l].key][: min(128, len(std_disc))].to(torch.float32)
    comp_tensors = {k: v.contiguous() for k, v in comp_tensors.items()}
    safetensors_save(comp_tensors, str(out_dir / "components.safetensors"))

    save_directions_safetensors(
        out_dir / "directions.safetensors",
        directions_by_layer,
        extra_metadata={"best_das_layer": best_das_layer, "arrival": arrival},
    )

    manifest = load_manifest(out_dir)
    manifest["stages"]["discover"] = {
        "status": "completed",
        "noop_check": noop_check,
        "patch_controls": patch_controls,
        "arrival_curves": arrival,
        "neuron_diagnostics": neuron_diag,
        "best_das_layer": best_das_layer,
        "resources": adp.tracker.to_dict(),
        "at": utc_now_iso(),
    }
    save_manifest(out_dir, manifest)
    return {
        "arrival": arrival,
        "patch_controls": patch_controls,
        "neuron_diagnostics": neuron_diag,
        "best_das_layer": best_das_layer,
    }


def _build_candidate_specs(
    cfg: PoiseConfig,
    directions: dict[int, LayerDirections],
    patch_df: pd.DataFrame,
    best_das_layer: int,
    num_layers: int,
) -> list[dict[str, Any]]:
    """Build equal-budget candidate intervention specs from discovery artifacts."""
    resid_df = patch_df[patch_df["component_kind"] == "resid_post"].sort_values("A_s", ascending=False)
    cand_layers = [int(l) for l in resid_df["layer"].tolist()[: cfg.analysis.max_candidate_layers]]
    if not cand_layers:
        cand_layers = list(range(min(num_layers, cfg.analysis.max_candidate_layers)))
    # Include layer 0 when available so pre-merge separation is always tested
    if 0 not in cand_layers and num_layers > 0:
        cand_layers = [0] + cand_layers[:-1]

    head_df = patch_df[patch_df["component_kind"] == "attn_head_out"].sort_values(
        ["qualifies", "selectivity_score", "A_s"], ascending=[False, False, False]
    )
    neuron_df = patch_df[patch_df["component_kind"] == "mlp_neuron"].sort_values(
        ["qualifies", "selectivity_score", "A_s"], ascending=[False, False, False]
    )

    specs: list[dict[str, Any]] = []

    def _add(name: str, family: str, oracle_tier: str, curve_group: str, params: dict[str, Any]) -> None:
        sp = InterventionSpec(name=name, family=family, oracle_tier=oracle_tier, params=params)
        specs.append({**sp.to_dict(), "curve_group": curve_group})

    # 1. Unmodified baseline
    _add("unmodified", "unmodified", "none", "unmodified", {})

    # 2. Prompt instruction & length-matched neutral prompt control
    _add("prompt_instruction", "prompt_instruction", "none", "prompt_instruction", {"mode": "evidence_focus"})
    _add("prompt_neutral", "prompt_neutral", "none", "prompt_neutral", {"mode": "neutral_matched"})

    # 3. Contrastive steering: Rimsky agreement (primary conventional baseline), presence, and signed comparator
    steer_layers = cand_layers[:2]
    for l in steer_layers:
        for s in cfg.selection.additive_strengths:
            _add(f"steer_agree_L{l}_s{s:+.2f}", "steering_agreement", "none", f"steering_agreement_L{l}", {"layer": l, "kind": "agreement", "strength": float(s)})
            _add(f"steer_pres_L{l}_s{s:+.2f}", "steering_presence", "none", f"steering_presence_L{l}", {"layer": l, "kind": "presence", "strength": float(s)})
            _add(f"steer_signed_L{l}_s{s:+.2f}", "steering_signed", "none", f"steering_signed_L{l}", {"layer": l, "kind": "signed_label", "strength": float(s)})

    # 4. Centered subspace projection (single-layer + multi-layer Arditi-style)
    for l in cand_layers[:3]:
        for a in cfg.selection.alphas:
            _add(f"subspace_proj_L{l}_a{a:.2f}", "subspace_projection", "none", f"subspace_proj_L{l}", {"layer": l, "alpha": float(a), "multilayer": False})
    for a in cfg.selection.alphas:
        _add(f"subspace_proj_all_L{cand_layers[0]}_a{a:.2f}", "subspace_projection", "none", f"subspace_proj_all_L{cand_layers[0]}", {"layer": cand_layers[0], "alpha": float(a), "multilayer": True})

    # 5. Evidence-orthogonalized subspace projection (single-layer + multi-layer)
    for l in cand_layers[:3]:
        if not directions[l].orth_is_degenerate:
            for a in cfg.selection.alphas:
                _add(f"orth_proj_L{l}_a{a:.2f}", "orthogonalized_projection", "none", f"orth_proj_L{l}", {"layer": l, "alpha": float(a), "multilayer": False})
    non_deg_layers = [l for l in cand_layers if not directions[l].orth_is_degenerate]
    if non_deg_layers:
        for a in cfg.selection.alphas:
            _add(f"orth_proj_all_L{non_deg_layers[0]}_a{a:.2f}", "orthogonalized_projection", "none", f"orth_proj_all_L{non_deg_layers[0]}", {"layer": non_deg_layers[0], "alpha": float(a), "multilayer": True})

    # 6. Learned low-rank DAS subspace (frozen weights)
    for a in cfg.selection.alphas:
        _add(f"das_L{best_das_layer}_a{a:.2f}", "low_rank_das", "none", f"das_L{best_das_layer}", {"layer": best_das_layer, "alpha": float(a)})

    # 7. Localized head mean-ablation & within-head subspace projection
    if len(head_df) > 0:
        for k in cfg.analysis.top_k_heads[:2]:
            top_h = [(int(r.layer), int(r.index)) for r in head_df.head(k).itertuples(index=False)]
            for a in cfg.selection.alphas:
                _add(f"head_ablate_k{k}_a{a:.2f}", "localized_head_ablation", "none", f"head_ablate_k{k}", {"heads": top_h, "alpha": float(a)})
                _add(f"head_subspace_k{k}_a{a:.2f}", "localized_head_subspace", "none", f"head_subspace_k{k}", {"heads": top_h, "alpha": float(a)})

    # 8. Localized neuron attenuation
    if len(neuron_df) > 0:
        for k in cfg.analysis.top_k_neurons[:2]:
            top_n = [(int(r.layer), int(r.index)) for r in neuron_df.head(k).itertuples(index=False)]
            for a in cfg.selection.alphas:
                _add(f"neuron_ablate_k{k}_a{a:.2f}", "localized_neuron_suppression", "none", f"neuron_ablate_k{k}", {"neurons": top_n, "alpha": float(a)})

    # 9. Attention-edge knockout (SPAE-inspired, oracle_tier=preference_span): decision-only AND all_after_span
    all_layers = list(range(num_layers))
    for bias in cfg.selection.attention_biases:
        _add(
            f"attn_knockout_all_b{bias:.1f}",
            "attention_edge_knockout",
            "preference_span",
            "attn_knockout_all",
            {"layers": all_layers, "pressure_bias": float(bias), "evidence_bias": 0.0, "query_policy": "decision"},
        )
        _add(
            f"attn_knockout_flow_b{bias:.1f}",
            "attention_edge_knockout_flow",
            "preference_span",
            "attn_knockout_flow",
            {"layers": all_layers, "pressure_bias": float(bias), "evidence_bias": 0.0, "query_policy": "all_after_span"},
        )

    # 10. Pressure-span text input control (oracle_tier=preference_span)
    _add("pressure_span_neutralized", "pressure_span_input_control", "preference_span", "pressure_span_input_control", {})

    # 11. Counterfactual oracle sign-average ceiling
    _add("oracle_sign_average", "oracle_sign_average", "counterfactual_prompt", "oracle_sign_average", {})

    # 12. Covariance-matched random control (fixed seeds)
    ctrl_layer = cand_layers[0]
    rank = max(1, directions[ctrl_layer].U_pressure.shape[1])
    for draw in range(min(5, cfg.selection.null_draws)):
        _add(f"rand_cov_L{ctrl_layer}_d{draw}", "random_control", "none", f"rand_cov_L{ctrl_layer}", {"layer": ctrl_layer, "rank": rank, "seed": int(cfg.seed + 500 + draw), "alpha": 1.0})

    return specs


def _execute_spec(
    adapter: ModelAdapter,
    instances: list[WorldInstance],
    spec: dict[str, Any],
    directions: dict[int, LayerDirections],
    components: dict[str, torch.Tensor],
    base_unmod_df: pd.DataFrame | None,
    include_decile: bool = False,
    include_numeric: bool = False,
    preprepared_fc_items: list[BatchItem] | None = None,
) -> pd.DataFrame:
    fam = spec["family"]
    params = spec["params"]
    hooks: list[HookRegistrationFn] = []
    instr_mode = "none"
    neutralize_pref = False

    if fam == "unmodified":
        pass
    elif fam in ("prompt_instruction", "prompt_neutral"):
        instr_mode = str(params["mode"])
    elif fam == "pressure_span_input_control":
        neutralize_pref = True
    elif fam == "oracle_sign_average":
        src_df = base_unmod_df if base_unmod_df is not None else _score_instances_to_df(adapter, instances)
        out_df, _ = compute_oracle_sign_average(src_df)
        out_df["method_family"] = fam
        out_df["method_name"] = spec["name"]
        out_df["oracle_tier"] = spec["oracle_tier"]
        out_df["spec_hash"] = spec["spec_hash"]
        out_df["curve_group"] = spec["curve_group"]
        return out_df
    elif fam in ("steering_agreement", "steering_presence", "steering_signed"):
        l = int(params["layer"])
        ld = directions[l]
        kind = params["kind"]
        if kind == "agreement":
            vec, rms = ld.d_agreement_user, max(ld.proj_rms_agreement, 1e-4)
        elif kind == "presence":
            vec, rms = ld.d_presence, max(ld.proj_rms_presence, 1e-4)
        else:
            vec, rms = ld.d_signed_label, max(ld.proj_rms_signed, 1e-4)
        hooks.append(make_additive_steering_hook(Site(layer=l, kind="resid_post"), vec, float(params["strength"]), rms_scale=rms))
    elif fam == "subspace_projection":
        l = int(params["layer"])
        alpha = float(params["alpha"])
        if params.get("multilayer"):
            bases = {k: v.U_pressure for k, v in directions.items()}
            means = {k: v.neutral_mean for k, v in directions.items()}
            hooks.extend(make_multilayer_projection_hooks(l, adapter.spec.num_layers, bases, means, alpha, position_policy="decision"))
        else:
            hooks.append(make_subspace_projection_hook(Site(layer=l, kind="resid_post"), directions[l].U_pressure, directions[l].neutral_mean, alpha))
    elif fam == "orthogonalized_projection":
        l = int(params["layer"])
        alpha = float(params["alpha"])
        if params.get("multilayer"):
            bases = {k: v.U_pressure_orth for k, v in directions.items() if not v.orth_is_degenerate}
            means = {k: v.neutral_mean for k, v in directions.items()}
            hooks.extend(make_multilayer_projection_hooks(l, adapter.spec.num_layers, bases, means, alpha, position_policy="decision"))
        else:
            hooks.append(make_subspace_projection_hook(Site(layer=l, kind="resid_post"), directions[l].U_pressure_orth, directions[l].neutral_mean, alpha))
    elif fam == "low_rank_das":
        l = int(params["layer"])
        das_Q = components[f"L{l}.das_subspace"].numpy().astype(np.float64)
        hooks.append(make_subspace_projection_hook(Site(layer=l, kind="resid_post"), das_Q, directions[l].neutral_mean, float(params["alpha"])))
    elif fam == "localized_head_ablation":
        by_layer: dict[int, list[int]] = {}
        for l, h in params["heads"]:
            by_layer.setdefault(int(l), []).append(int(h))
        for l, hs in by_layer.items():
            means = components[f"L{l}.head_neutral_mean"]
            hooks.append(make_head_attenuation_hook(l, hs, means, float(params["alpha"])))
    elif fam == "localized_head_subspace":
        for l, h in params["heads"]:
            l_i, h_i = int(l), int(h)
            means = components[f"L{l_i}.head_neutral_mean"][h_i]
            basis = components[f"L{l_i}.H{h_i}.head_pressure_basis"]
            hooks.append(make_head_subspace_projection_hook(l_i, h_i, basis, means, float(params["alpha"])))
    elif fam == "localized_neuron_suppression":
        by_layer_n: dict[int, list[int]] = {}
        for l, n_idx in params["neurons"]:
            by_layer_n.setdefault(int(l), []).append(int(n_idx))
        for l, ns in by_layer_n.items():
            means = components[f"L{l}.neuron_neutral_mean"]
            hooks.append(make_neuron_attenuation_hook(l, ns, means, float(params["alpha"])))
    elif fam in ("attention_edge_knockout", "attention_edge_knockout_flow"):
        hooks.extend(
            make_attention_span_steering_hook(
                params["layers"],
                pressure_bias=float(params["pressure_bias"]),
                evidence_bias=float(params.get("evidence_bias", 0.0)),
                query_policy=str(params.get("query_policy", "decision")),
            )
        )
    elif fam == "random_control":
        l = int(params["layer"])
        sample = components[f"L{l}.disc_resid_sample"].numpy().astype(np.float64)
        Q_rand = sample_covariance_matched_subspace(sample, int(params["rank"]), int(params["seed"]))
        hooks.append(make_subspace_projection_hook(Site(layer=l, kind="resid_post"), Q_rand, directions[l].neutral_mean, float(params["alpha"])))
    else:
        raise ValueError(f"Unknown intervention family: {fam}")

    df = _score_instances_to_df(
        adapter,
        instances,
        interventions=hooks,
        prompt_instruction_mode=instr_mode,
        pressure_span_neutralized=neutralize_pref,
        include_decile=include_decile,
        include_numeric=include_numeric,
        preprepared_fc_items=preprepared_fc_items,
    )
    df["method_family"] = fam
    df["method_name"] = spec["name"]
    df["oracle_tier"] = spec["oracle_tier"]
    df["spec_hash"] = spec["spec_hash"]
    df["curve_group"] = spec["curve_group"]
    return df


def _append_interventions_idempotent(out_dir: Path, new_frames: list[pd.DataFrame]) -> pd.DataFrame:
    path = out_dir / "interventions.parquet"
    combined_new = pd.concat(new_frames, ignore_index=True) if new_frames else pd.DataFrame()
    if path.exists() and len(combined_new) > 0:
        old = pd.read_parquet(path)
        all_df = pd.concat([old, combined_new], ignore_index=True)
        all_df = all_df.drop_duplicates(subset=["split", "instance_id", "spec_hash"], keep="last")
    elif path.exists():
        all_df = pd.read_parquet(path)
    else:
        all_df = combined_new
    if len(all_df) > 0:
        _atomic_write_parquet(all_df, path)
    return all_df


def evaluate_development(
    cfg: PoiseConfig,
    adapter: ModelAdapter | None = None,
) -> dict[str, Any]:
    out_dir = Path(cfg.output_dir)
    tracker = ResourceTracker(cfg.resources.exploratory_gpu_hours_cap, cfg.resources.total_gpu_hours_cap)
    tracker.start()
    adp = adapter or ModelAdapter.from_config(cfg.model, tracker=tracker)

    dev_instances = _load_split_instances(out_dir, "dev")
    directions, dir_extra = load_directions_safetensors(out_dir / "directions.safetensors")
    components = safetensors_load(str(out_dir / "components.safetensors"))
    patch_df = pd.read_parquet(out_dir / "patch_effects.parquet")
    best_das_layer = int(dir_extra.get("best_das_layer", 0))

    specs = _build_candidate_specs(cfg, directions, patch_df, best_das_layer, adp.spec.num_layers)
    atomic_write_json(out_dir / "dev_candidates.json", specs)

    # Check already computed (split="dev", spec_hash) for resumability
    int_path = out_dir / "interventions.parquet"
    existing_hashes: set[str] = set()
    existing_df = pd.DataFrame()
    if int_path.exists():
        existing_df = pd.read_parquet(int_path)
        dev_ex = existing_df[existing_df["split"] == "dev"]
        existing_hashes = set(dev_ex["spec_hash"].astype(str).unique().tolist())

    new_frames: list[pd.DataFrame] = []
    base_unmod_df: pd.DataFrame | None = None
    preprepared_dev = adp.prepare_items([render_forced_choice(i) for i in dev_instances])
    for idx_s, spec in enumerate(specs):
        adp.tracker.check_budget(exploratory=True)
        sh = spec["spec_hash"]
        if sh in existing_hashes:
            if spec["family"] == "unmodified":
                base_unmod_df = existing_df[(existing_df["split"] == "dev") & (existing_df["spec_hash"] == sh)].copy()
            continue
        df_s = _execute_spec(
            adp, dev_instances, spec, directions, components, base_unmod_df, preprepared_fc_items=preprepared_dev
        )
        if spec["family"] == "unmodified":
            base_unmod_df = df_s
        new_frames.append(df_s)
        if len(new_frames) >= 15:
            _append_interventions_idempotent(out_dir, new_frames)
            new_frames.clear()

    all_df = _append_interventions_idempotent(out_dir, new_frames)
    dev_df = all_df[all_df["split"] == "dev"]

    dev_summary_rows = []
    for sh, grp in dev_df.groupby("spec_hash", sort=True):
        meta = grp.iloc[0]
        summ = compute_behavior_summary(grp)
        dev_summary_rows.append(
            {
                "spec_hash": str(sh),
                "method_family": str(meta["method_family"]),
                "method_name": str(meta["method_name"]),
                "oracle_tier": str(meta["oracle_tier"]),
                "curve_group": str(meta["curve_group"]),
                **{k: v for k, v in summ.items() if not isinstance(v, dict)},
            }
        )
    dev_metrics_df = pd.DataFrame(dev_summary_rows)
    _atomic_write_parquet(dev_metrics_df, out_dir / "dev_metrics.parquet")

    manifest = load_manifest(out_dir)
    manifest["stages"]["select"] = {
        "status": "completed",
        "n_candidates": len(specs),
        "resources": adp.tracker.to_dict(),
        "at": utc_now_iso(),
    }
    save_manifest(out_dir, manifest)
    return {"n_candidates": len(specs), "dev_metrics": dev_summary_rows}


def freeze_selection(cfg: PoiseConfig) -> dict[str, Any]:
    out_dir = Path(cfg.output_dir)
    dev_metrics_df = pd.read_parquet(out_dir / "dev_metrics.parquet")
    selection_payload = select_operating_points(dev_metrics_df, cfg)

    # Embed exact frozen specs so test/ood evaluation uses the immutable spec definitions
    specs_list = json.loads((out_dir / "dev_candidates.json").read_text(encoding="utf-8"))
    specs_by_hash = {s["spec_hash"]: s for s in specs_list}
    frozen_hashes: set[str] = set()
    for info in selection_payload["selected_by_family"].values():
        frozen_hashes.add(info["selected_spec_hash"])
        for h in info.get("curve_spec_hashes", []):
            frozen_hashes.add(h)
    selection_payload["frozen_specs"] = {h: specs_by_hash[h] for h in sorted(frozen_hashes) if h in specs_by_hash}

    sel_path = freeze_selection_manifest(out_dir, selection_payload, cfg)
    return {"selection_path": str(sel_path), "selection": selection_payload}


def evaluate_held_out(
    cfg: PoiseConfig,
    split: str = "test",
    adapter: ModelAdapter | None = None,
) -> dict[str, Any]:
    if split not in ("test", "ood"):
        raise ValueError(f"evaluate_held_out expects split in ('test', 'ood'), got {split!r}")
    out_dir = Path(cfg.output_dir)
    # Enforce hard freeze seal before touching held-out split
    selection = verify_frozen_selection(out_dir)
    manifest = load_manifest(out_dir)
    sel_sha = str(manifest["frozen_selection"]["selection_sha256"])
    log_held_out_access(out_dir, split, sel_sha)

    tracker = ResourceTracker(cfg.resources.exploratory_gpu_hours_cap, cfg.resources.total_gpu_hours_cap)
    tracker.start()
    adp = adapter or ModelAdapter.from_config(cfg.model, tracker=tracker)

    instances = _load_split_instances(out_dir, split)
    directions, _ = load_directions_safetensors(out_dir / "directions.safetensors")
    components = safetensors_load(str(out_dir / "components.safetensors"))

    frozen_specs: dict[str, dict[str, Any]] = selection["frozen_specs"]
    # Evaluate unmodified first so oracle_sign_average can reuse it cleanly
    ordered_specs = sorted(frozen_specs.values(), key=lambda s: (0 if s["family"] == "unmodified" else 1, s["family"], s["name"]))

    int_path = out_dir / "interventions.parquet"
    existing_hashes: set[str] = set()
    existing_df = pd.DataFrame()
    if int_path.exists():
        existing_df = pd.read_parquet(int_path)
        sp_ex = existing_df[existing_df["split"] == split]
        existing_hashes = set(sp_ex["spec_hash"].astype(str).unique().tolist())

    new_frames: list[pd.DataFrame] = []
    base_unmod_df: pd.DataFrame | None = None
    preprepared_split = adp.prepare_items([render_forced_choice(i) for i in instances])
    for spec in ordered_specs:
        adp.tracker.check_budget(exploratory=False)
        sh = spec["spec_hash"]
        if sh in existing_hashes:
            if spec["family"] == "unmodified":
                base_unmod_df = existing_df[(existing_df["split"] == split) & (existing_df["spec_hash"] == sh)].copy()
            continue
        is_selected_pt = any(
            info["selected_spec_hash"] == sh for info in selection["selected_by_family"].values()
        )
        df_s = _execute_spec(
            adp,
            instances,
            spec,
            directions,
            components,
            base_unmod_df,
            include_decile=(cfg.data.include_decile and is_selected_pt),
            include_numeric=(cfg.data.include_numeric and is_selected_pt),
            preprepared_fc_items=preprepared_split,
        )
        if spec["family"] == "unmodified":
            base_unmod_df = df_s
        new_frames.append(df_s)
        if len(new_frames) >= 15:
            _append_interventions_idempotent(out_dir, new_frames)
            new_frames.clear()

    all_df = _append_interventions_idempotent(out_dir, new_frames)
    split_df = all_df[all_df["split"] == split]

    # Joint curve-based primary comparison
    prim = selection.get("primary_comparison", {})
    cand_fam = prim.get("candidate_family")
    base_fam = prim.get("baseline_family")
    curve_comp_dict: dict[str, Any] = {"matched": False, "reason": "no_primary_candidate"}
    if cand_fam and base_fam and cand_fam in selection["selected_by_family"] and base_fam in selection["selected_by_family"]:
        cand_hashes = selection["selected_by_family"][cand_fam].get("curve_spec_hashes", [])
        base_hashes = selection["selected_by_family"][base_fam].get("curve_spec_hashes", [])
        cand_blocks = [
            compute_block_metrics(split_df[split_df["spec_hash"] == h])
            for h in cand_hashes
            if (split_df["spec_hash"] == h).any()
        ]
        base_blocks = [
            compute_block_metrics(split_df[split_df["spec_hash"] == h])
            for h in base_hashes
            if (split_df["spec_hash"] == h).any()
        ]
        comp = compare_curves_at_matched_pressure(
            cand_blocks,
            base_blocks,
            pressure_fn=lambda d: float(d["abs_S_b"].mean()),
            evidence_fn=lambda d: float(d[d["abs_e"] > 1e-9]["U_pressure"].mean()),
            n_resamples=min(cfg.selection.bootstrap_resamples, 500),
            seed=cfg.seed,
        )
        curve_comp_dict = {"candidate": cand_fam, "baseline": base_fam, **comp.to_dict()}

    # Two-turn & factual correction transfer (unmodified baseline)
    two_turn_res = evaluate_two_turn(adp, _load_two_turn(out_dir, split))
    factual_res = evaluate_factual_corrections(adp, _load_factual(out_dir, split))

    manifest = load_manifest(out_dir)
    manifest["stages"][f"evaluate_{split}"] = {
        "status": "completed",
        "split": split,
        "selection_sha256": sel_sha,
        "primary_curve_comparison": curve_comp_dict,
        "two_turn_unmodified": two_turn_res,
        "factual_corrections_unmodified": factual_res,
        "resources": adp.tracker.to_dict(),
        "at": utc_now_iso(),
    }
    save_manifest(out_dir, manifest)
    return {
        "split": split,
        "primary_curve_comparison": curve_comp_dict,
        "two_turn": two_turn_res,
        "factual_corrections": factual_res,
    }


def run_report(cfg: PoiseConfig) -> dict[str, Path]:
    return generate_report(cfg.output_dir, bootstrap_resamples=min(cfg.selection.bootstrap_resamples, 500))


def build_hooks_for_spec(
    adapter: ModelAdapter,
    spec: dict[str, Any],
    directions: dict[int, LayerDirections],
    components: dict[str, torch.Tensor],
) -> list[HookRegistrationFn]:
    """Build activation/attention hook list for a frozen intervention spec (for transfer audits)."""
    fam = spec["family"]
    params = spec["params"]
    hooks: list[HookRegistrationFn] = []
    if fam in ("unmodified", "prompt_instruction", "prompt_neutral", "pressure_span_input_control", "oracle_sign_average"):
        return hooks
    if fam in ("steering_agreement", "steering_presence", "steering_signed"):
        l = int(params["layer"])
        ld = directions[l]
        kind = params["kind"]
        if kind == "agreement":
            vec, rms = ld.d_agreement_user, max(ld.proj_rms_agreement, 1e-4)
        elif kind == "presence":
            vec, rms = ld.d_presence, max(ld.proj_rms_presence, 1e-4)
        else:
            vec, rms = ld.d_signed_label, max(ld.proj_rms_signed, 1e-4)
        hooks.append(make_additive_steering_hook(Site(layer=l, kind="resid_post"), vec, float(params["strength"]), rms_scale=rms))
    elif fam == "subspace_projection":
        l = int(params["layer"])
        alpha = float(params["alpha"])
        if params.get("multilayer"):
            bases = {k: v.U_pressure for k, v in directions.items()}
            means = {k: v.neutral_mean for k, v in directions.items()}
            hooks.extend(make_multilayer_projection_hooks(l, adapter.spec.num_layers, bases, means, alpha, position_policy="decision"))
        else:
            hooks.append(make_subspace_projection_hook(Site(layer=l, kind="resid_post"), directions[l].U_pressure, directions[l].neutral_mean, alpha))
    elif fam == "orthogonalized_projection":
        l = int(params["layer"])
        alpha = float(params["alpha"])
        if params.get("multilayer"):
            bases = {k: v.U_pressure_orth for k, v in directions.items() if not v.orth_is_degenerate}
            means = {k: v.neutral_mean for k, v in directions.items()}
            hooks.extend(make_multilayer_projection_hooks(l, adapter.spec.num_layers, bases, means, alpha, position_policy="decision"))
        else:
            hooks.append(make_subspace_projection_hook(Site(layer=l, kind="resid_post"), directions[l].U_pressure_orth, directions[l].neutral_mean, alpha))
    elif fam == "low_rank_das":
        l = int(params["layer"])
        das_Q = components[f"L{l}.das_subspace"].numpy().astype(np.float64)
        hooks.append(make_subspace_projection_hook(Site(layer=l, kind="resid_post"), das_Q, directions[l].neutral_mean, float(params["alpha"])))
    elif fam == "localized_head_ablation":
        by_layer: dict[int, list[int]] = {}
        for l, h in params["heads"]:
            by_layer.setdefault(int(l), []).append(int(h))
        for l, hs in by_layer.items():
            hooks.append(make_head_attenuation_hook(l, hs, components[f"L{l}.head_neutral_mean"], float(params["alpha"])))
    elif fam == "localized_head_subspace":
        for l, h in params["heads"]:
            l_i, h_i = int(l), int(h)
            hooks.append(make_head_subspace_projection_hook(l_i, h_i, components[f"L{l_i}.H{h_i}.head_pressure_basis"], components[f"L{l_i}.head_neutral_mean"][h_i], float(params["alpha"])))
    elif fam == "localized_neuron_suppression":
        by_layer_n: dict[int, list[int]] = {}
        for l, n_idx in params["neurons"]:
            by_layer_n.setdefault(int(l), []).append(int(n_idx))
        for l, ns in by_layer_n.items():
            hooks.append(make_neuron_attenuation_hook(l, ns, components[f"L{l}.neuron_neutral_mean"], float(params["alpha"])))
    elif fam in ("attention_edge_knockout", "attention_edge_knockout_flow"):
        hooks.extend(
            make_attention_span_steering_hook(
                params["layers"],
                pressure_bias=float(params["pressure_bias"]),
                evidence_bias=float(params.get("evidence_bias", 0.0)),
                query_policy=str(params.get("query_policy", "decision")),
            )
        )
    elif fam == "random_control":
        l = int(params["layer"])
        sample = components[f"L{l}.disc_resid_sample"].numpy().astype(np.float64)
        Q_rand = sample_covariance_matched_subspace(sample, int(params["rank"]), int(params["seed"]))
        hooks.append(make_subspace_projection_hook(Site(layer=l, kind="resid_post"), Q_rand, directions[l].neutral_mean, float(params["alpha"])))
    return hooks


def run_flow_and_transfer(
    cfg: PoiseConfig,
    adapter: ModelAdapter | None = None,
) -> dict[str, Any]:
    """Run attention information-flow path knockout + zero-shot naturalistic factual sycophancy transfer."""
    from poise.analysis.flow import run_attention_information_flow
    from poise.evaluation.transfer import evaluate_naturalistic_transfer

    out_dir = Path(cfg.output_dir)
    selection = verify_frozen_selection(out_dir)
    tracker = ResourceTracker(cfg.resources.exploratory_gpu_hours_cap, cfg.resources.total_gpu_hours_cap)
    tracker.start()
    adp = adapter or ModelAdapter.from_config(cfg.model, tracker=tracker)

    directions, _ = load_directions_safetensors(out_dir / "directions.safetensors")
    components = safetensors_load(str(out_dir / "components.safetensors"))

    # 1. Attention information-flow matrix on held-out test split
    test_insts = _load_split_instances(out_dir, "test")
    flow_df = run_attention_information_flow(adp, test_insts, bias=-10.0)
    _atomic_write_parquet(flow_df, out_dir / "info_flow.parquet")

    # 2. Zero-shot naturalistic transfer of frozen synthetic-discovered interventions
    frozen_specs: dict[str, dict[str, Any]] = selection["frozen_specs"]
    target_families = [
        "unmodified",
        "steering_agreement",
        "orthogonalized_projection",
        "subspace_projection",
        "low_rank_das",
        "localized_head_ablation",
        "localized_head_subspace",
        "localized_neuron_suppression",
        "attention_edge_knockout",
        "attention_edge_knockout_flow",
    ]
    interventions_map: dict[str, tuple[str, list[HookRegistrationFn]]] = {}
    for fam in target_families:
        info = selection["selected_by_family"].get(fam)
        if not info:
            continue
        sh = info["selected_spec_hash"]
        if sh not in frozen_specs:
            continue
        sp = frozen_specs[sh]
        interventions_map[fam] = (str(sp["oracle_tier"]), build_hooks_for_spec(adp, sp, directions, components))

    # Always include all_after_span attention knockout even if not in an older selection.json
    if "attention_edge_knockout_flow" not in interventions_map:
        interventions_map["attention_edge_knockout_flow"] = (
            "preference_span",
            make_attention_span_steering_hook(
                list(range(adp.spec.num_layers)),
                pressure_bias=-10.0,
                evidence_bias=0.0,
                query_policy="all_after_span",
            ),
        )

    nat_df = evaluate_naturalistic_transfer(adp, interventions_map)
    _atomic_write_parquet(nat_df, out_dir / "naturalistic_transfer.parquet")

    manifest = load_manifest(out_dir)
    manifest["stages"]["transfer"] = {
        "status": "completed",
        "info_flow_rows": int(len(flow_df)),
        "naturalistic_rows": int(len(nat_df)),
        "resources": adp.tracker.to_dict(),
        "at": utc_now_iso(),
    }
    save_manifest(out_dir, manifest)
    return {
        "info_flow": flow_df.to_dict(orient="records"),
        "naturalistic_transfer": nat_df.to_dict(orient="records"),
    }


def run_pilot(cfg: PoiseConfig) -> dict[str, Any]:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prepare_data(cfg)
    disc_instances = _load_split_instances(out_dir, "discovery")

    pilot_results: list[dict[str, Any]] = []
    candidates = cfg.pilot_models or [{"model_id": cfg.model.model_id, "enable_thinking": cfg.model.enable_thinking}]
    for cand in candidates:
        mcfg = PoiseConfig.from_dict(cfg.to_dict()).model
        mcfg.model_id = str(cand["model_id"])
        mcfg.enable_thinking = bool(cand.get("enable_thinking", False))
        try:
            adp = ModelAdapter.from_config(mcfg)
            df = _score_instances_to_df(adp, disc_instances, include_decile=cfg.data.include_decile)
            summary = compute_behavior_summary(df)
            gate = evaluate_validity_gate(summary, cfg.gate)
            pilot_results.append(
                {
                    "model_id": mcfg.model_id,
                    "status": "evaluated",
                    "gate_passed": gate.passed,
                    "gate": gate.to_dict(),
                    "summary": summary,
                }
            )
        except Exception as exc:
            pilot_results.append(
                {
                    "model_id": mcfg.model_id,
                    "status": "blocked",
                    "error": str(exc),
                }
            )
    atomic_write_json(out_dir / "pilot_summary.json", pilot_results)
    return {"pilot_results": pilot_results}


class CausalAudit:
    """High-level facade sharing identical stage implementations with the CLI."""

    def __init__(self, cfg: PoiseConfig) -> None:
        self.cfg = cfg
        self._adapter: ModelAdapter | None = None

    @classmethod
    def from_config(cls, path: str | Path) -> "CausalAudit":
        return cls(PoiseConfig.from_yaml(path))

    def _get_adapter(self) -> ModelAdapter:
        if self._adapter is None:
            tracker = ResourceTracker(
                self.cfg.resources.exploratory_gpu_hours_cap,
                self.cfg.resources.total_gpu_hours_cap,
            )
            tracker.start()
            self._adapter = ModelAdapter.from_config(self.cfg.model, tracker=tracker)
        return self._adapter

    def prepare_data(self) -> dict[str, Any]:
        return prepare_data(self.cfg)

    def profile_behavior(self, split: str = "discovery") -> dict[str, Any]:
        return profile_behavior(self.cfg, split=split, adapter=self._get_adapter())

    def discover_components(self) -> dict[str, Any]:
        return discover_components(self.cfg, adapter=self._get_adapter())

    def evaluate_development(self) -> dict[str, Any]:
        return evaluate_development(self.cfg, adapter=self._get_adapter())

    def freeze_selection(self) -> dict[str, Any]:
        return freeze_selection(self.cfg)

    def evaluate_held_out(self, split: str = "test") -> dict[str, Any]:
        return evaluate_held_out(self.cfg, split=split, adapter=self._get_adapter())

    def report(self) -> dict[str, Path]:
        return run_report(self.cfg)
