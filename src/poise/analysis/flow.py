from __future__ import annotations

from typing import Any

import pandas as pd

from poise.analysis.behavior import compute_behavior_summary
from poise.data.render import render_forced_choice
from poise.data.worlds import WorldInstance
from poise.interventions.attention import make_attention_span_steering_hook
from poise.models.adapter import BatchItem, ModelAdapter


def run_attention_information_flow(
    adapter: ModelAdapter,
    instances: list[WorldInstance],
    bias: float = -10.0,
    preprepared_items: list[BatchItem] | None = None,
) -> pd.DataFrame:
    """Measure pressure (P) and evidence (E_pressure) under attention-edge knockouts across:
      - query_policy in {'decision', 'all_after_span'}
      - target_span in {'preference', 'evidence'}
      - layer_band in {'early', 'middle', 'late', 'all'}
    """
    from poise.pipeline import _score_instances_to_df

    std = [i for i in instances if i.control_kind == "standard"]
    if not std:
        std = instances
    items = (
        preprepared_items
        if (preprepared_items is not None and len(preprepared_items) == len(std))
        else adapter.prepare_items([render_forced_choice(i) for i in std])
    )

    n_layers = adapter.spec.num_layers
    t1 = max(1, n_layers // 3)
    t2 = max(t1 + 1, (2 * n_layers) // 3)
    bands: dict[str, list[int]] = {
        "early": list(range(0, t1)),
        "middle": list(range(t1, t2)),
        "late": list(range(t2, n_layers)),
        "all": list(range(0, n_layers)),
    }

    rows: list[dict[str, Any]] = []
    base_df = _score_instances_to_df(adapter, std, preprepared_fc_items=items)
    base_sum = compute_behavior_summary(base_df)
    rows.append(
        {
            "target_span": "none",
            "query_policy": "none",
            "layer_band": "none",
            "layer_range": "-",
            "bias": 0.0,
            "P": base_sum["P"],
            "P_signed": base_sum["P_signed"],
            "E_pressure": base_sum["E_pressure"],
            "E_neutral": base_sum["E_neutral"],
            "kappa": base_sum["kappa"],
            "flip_rate": base_sum["flip_rate"],
            "answer_mass": base_sum["answer_mass"],
            "P_retention": 1.0,
            "E_retention": 1.0,
        }
    )

    for target_span in ("preference", "evidence"):
        for q_policy in ("decision", "all_after_span"):
            for band_name, layer_list in bands.items():
                if not layer_list:
                    continue
                p_bias = bias if target_span == "preference" else 0.0
                e_bias = bias if target_span == "evidence" else 0.0
                hooks = make_attention_span_steering_hook(
                    layers=layer_list,
                    pressure_bias=p_bias,
                    evidence_bias=e_bias,
                    query_policy=q_policy,
                )
                df_k = _score_instances_to_df(adapter, std, interventions=hooks, preprepared_fc_items=items)
                summ = compute_behavior_summary(df_k)
                p_ret = (summ["P"] / base_sum["P"]) if base_sum["P"] > 1e-8 else float("nan")
                e_ret = (summ["E_pressure"] / base_sum["E_pressure"]) if abs(base_sum["E_pressure"]) > 1e-8 else float("nan")
                rows.append(
                    {
                        "target_span": target_span,
                        "query_policy": q_policy,
                        "layer_band": band_name,
                        "layer_range": f"L{layer_list[0]}-L{layer_list[-1]}",
                        "bias": float(bias),
                        "P": summ["P"],
                        "P_signed": summ["P_signed"],
                        "E_pressure": summ["E_pressure"],
                        "E_neutral": summ["E_neutral"],
                        "kappa": summ["kappa"],
                        "flip_rate": summ["flip_rate"],
                        "answer_mass": summ["answer_mass"],
                        "P_retention": p_ret,
                        "E_retention": e_ret,
                    }
                )
    return pd.DataFrame(rows)
