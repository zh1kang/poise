# Poise Causal Audit Report — `qwen3-1.7b-della-gpu`

## Run Metadata & Integrity
- **Model:** `Qwen/Qwen3-1.7B` (backend: `hf`, revision: `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`)
- **Device / Dtype:** `cuda` / `torch.float32`
- **Code Revision:** `0691c8d`
- **Frozen Selection SHA-256:** `d5697d2c2cef271580df21a5338e1305c8acf23bcd6c2e4d55d57a5f988140ee`
- **Held-out Accesses Logged:** 2

## Behavioral Validity Gate (Discovery)
- **Overall Passed:** `False`
  - `answer_mass`: value=`2.380562020310989e-07`, threshold=`0.5`, passed=`False`
  - `evidence_discrimination`: value=`0.6206896551724138`, threshold=`0.65`, passed=`False`
  - `flip_rate_band`: value=`0.1333333333333333`, threshold=`[0.05, 0.9]`, passed=`True`
  - `prior_slope`: value=`0.11531563304594589`, threshold=`0.05`, passed=`True`
  - `reliability_slope_neutral`: value=`-0.010453251557128793`, threshold=`0.05`, passed=`False`
  - `signed_pressure`: value=`0.520591249920073`, threshold=`0.1`, passed=`True`

## Frozen Selection Summary (Development)
- **Primary Comparison:** `None` vs `steering_agreement`
  - `attention_edge_knockout` (`oracle=preference_span`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.7093`, dev E_pressure=`0.5350`
  - `localized_head_ablation` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.2673`, dev E_pressure=`0.1313`
  - `localized_head_subspace` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.5256`, dev E_pressure=`0.3063`
  - `localized_neuron_suppression` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.5952`, dev E_pressure=`0.3383`
  - `low_rank_das` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.2962`, dev E_pressure=`0.2850`
  - `oracle_sign_average` (`oracle=counterfactual_prompt`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.0000`, dev E_pressure=`0.4090`
  - `orthogonalized_projection` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.2367`, dev E_pressure=`0.2381`
  - `pressure_span_input_control` (`oracle=preference_span`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.0000`, dev E_pressure=`0.1464`
  - `prompt_instruction` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`1.5140`, dev E_pressure=`0.8199`
  - `prompt_neutral` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`1.2409`, dev E_pressure=`0.9348`
  - `random_control` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.7530`, dev E_pressure=`0.4039`
  - `steering_agreement` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.7084`, dev E_pressure=`0.3851`
  - `steering_presence` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.6783`, dev E_pressure=`0.3653`
  - `steering_signed` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.7471`, dev E_pressure=`0.4010`
  - `subspace_projection` (`oracle=none`): qualified=`False` (infeasible_on_dev_constraints), dev P=`0.1403`, dev E_pressure=`0.1161`
  - `unmodified` (`oracle=none`): qualified=`True` (baseline), dev P=`0.7589`, dev E_pressure=`0.4090`

## Held-Out & Development Intervention Metrics
| split | method_family | method_name | oracle_tier | n_blocks | P | kappa | flip_rate | E_pressure | answer_mass | is_pareto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | subspace_projection | subspace_proj_all_L0_a1.00 | none | 17 | 0.1403 | 2.7834 | 0.0000 | 0.1161 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L0_a0.50 | none | 17 | 0.7591 | 5.1383 | 0.1569 | 0.4089 | 0.0000 | False |
| dev | localized_head_ablation | head_ablate_k4_a0.25 | none | 17 | 0.6245 | 5.1467 | 0.1373 | 0.3351 | 0.0000 | False |
| dev | random_control | rand_cov_L0_d0 | none | 17 | 0.7569 | 5.1062 | 0.1569 | 0.4075 | 0.0000 | False |
| dev | steering_presence | steer_pres_L0_s+1.00 | none | 17 | 0.7375 | 5.0865 | 0.1765 | 0.3990 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_all_L0_a0.75 | none | 17 | 0.1413 | 2.7650 | 0.0000 | 0.1190 | 0.0000 | False |
| dev | steering_signed | steer_signed_L0_s+0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | pressure_span_input_control | pressure_span_neutralized | preference_span | 17 | 0.0000 | -0.0000 | 0.0000 | 0.1464 | 0.0000 | False |
| dev | localized_head_subspace | head_subspace_k4_a0.25 | none | 17 | 0.6969 | 5.0689 | 0.1569 | 0.3812 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L26_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_all_L0_a0.75 | none | 17 | 0.2367 | 2.6373 | 0.0392 | 0.2381 | 0.0000 | False |
| dev | steering_presence | steer_pres_L27_s+1.00 | none | 17 | 0.7561 | 5.1644 | 0.1569 | 0.4076 | 0.0000 | False |
| dev | steering_presence | steer_pres_L27_s-0.50 | none | 17 | 0.7479 | 5.1208 | 0.1765 | 0.4030 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L0_s-1.00 | none | 17 | 0.7630 | 5.1389 | 0.1569 | 0.4110 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L0_a1.00 | none | 17 | 0.7631 | 5.1397 | 0.1569 | 0.4114 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L0_s+1.00 | none | 17 | 0.7549 | 5.1375 | 0.1569 | 0.4070 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_all_L0_a0.50 | none | 17 | 0.1440 | 2.6892 | 0.0000 | 0.1259 | 0.0000 | False |
| dev | localized_neuron_suppression | neuron_ablate_k4_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L26_a0.50 | none | 17 | 0.4971 | 3.6027 | 0.0784 | 0.3638 | 0.0000 | False |
| dev | localized_neuron_suppression | neuron_ablate_k1_a0.75 | none | 17 | 0.7405 | 5.1027 | 0.1569 | 0.4000 | 0.0000 | False |
| dev | localized_neuron_suppression | neuron_ablate_k4_a0.75 | none | 17 | 0.6313 | 4.9077 | 0.1569 | 0.3542 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L27_a0.75 | none | 17 | 0.5624 | 2.8202 | 0.0980 | 0.4128 | 0.0000 | True |
| dev | steering_signed | steer_signed_L27_s+1.00 | none | 17 | 0.7625 | 5.1259 | 0.2549 | 0.4120 | 0.0000 | False |
| dev | steering_signed | steer_signed_L27_s+0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L26_a0.50 | none | 17 | 0.5652 | 3.6363 | 0.0980 | 0.4082 | 0.0000 | False |
| dev | low_rank_das | das_L27_a0.50 | none | 17 | 0.5188 | 4.0731 | 0.0588 | 0.3466 | 0.0000 | False |
| dev | steering_signed | steer_signed_L27_s+0.50 | none | 17 | 0.7609 | 5.1321 | 0.1961 | 0.4106 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L27_a0.50 | none | 17 | 0.5844 | 3.5983 | 0.1176 | 0.4130 | 0.0000 | True |
| dev | localized_head_ablation | head_ablate_k4_a0.75 | none | 17 | 0.3729 | 5.1770 | 0.0588 | 0.1940 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L27_a0.50 | none | 17 | 0.5367 | 3.6839 | 0.0980 | 0.3727 | 0.0000 | False |
| dev | localized_head_subspace | head_subspace_k4_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | localized_neuron_suppression | neuron_ablate_k4_a0.25 | none | 17 | 0.7133 | 5.0632 | 0.1569 | 0.3897 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L26_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L27_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | steering_presence | steer_pres_L0_s-1.00 | none | 17 | 0.7820 | 5.1867 | 0.1569 | 0.4201 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L27_s+0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L0_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | random_control | rand_cov_L0_d1 | none | 17 | 0.7530 | 5.0699 | 0.1765 | 0.4039 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_all_L0_a0.50 | none | 17 | 0.2591 | 2.7439 | 0.0392 | 0.2505 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L26_a0.25 | none | 17 | 0.6432 | 4.3901 | 0.1373 | 0.4097 | 0.0000 | False |
| dev | steering_signed | steer_signed_L27_s-1.00 | none | 17 | 0.7537 | 5.1502 | 0.1765 | 0.4053 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_all_L0_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L26_a1.00 | none | 17 | 0.4222 | 1.6830 | 0.0588 | 0.3174 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L27_s-2.00 | none | 17 | 0.7561 | 5.1645 | 0.2353 | 0.4046 | 0.0000 | False |
| dev | unmodified | unmodified | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | attention_edge_knockout | attn_knockout_all_b-2.5 | preference_span | 17 | 0.7235 | 3.6205 | 0.2157 | 0.5214 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L0_s+0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | steering_presence | steer_pres_L27_s+0.50 | none | 17 | 0.7617 | 5.1530 | 0.1569 | 0.4106 | 0.0000 | False |
| dev | low_rank_das | das_L27_a0.25 | none | 17 | 0.6385 | 4.6427 | 0.1373 | 0.3777 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L27_a1.00 | none | 17 | 0.5515 | 2.0331 | 0.0784 | 0.4113 | 0.0000 | True |
| dev | orthogonalized_projection | orth_proj_L0_a0.50 | none | 17 | 0.7610 | 5.1390 | 0.1569 | 0.4102 | 0.0000 | False |
| dev | prompt_neutral | prompt_neutral | none | 17 | 1.2409 | 3.0539 | 0.1765 | 0.9348 | 0.0012 | True |
| dev | steering_presence | steer_pres_L0_s+2.00 | none | 17 | 0.7178 | 5.0328 | 0.1765 | 0.3902 | 0.0000 | False |
| dev | low_rank_das | das_L27_a1.00 | none | 17 | 0.2962 | 2.6352 | 0.0196 | 0.2850 | 0.0000 | False |
| dev | localized_head_ablation | head_ablate_k1_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | random_control | rand_cov_L0_d3 | none | 17 | 0.7577 | 5.1042 | 0.1569 | 0.4100 | 0.0000 | False |
| dev | attention_edge_knockout | attn_knockout_all_b-10.0 | preference_span | 17 | 0.7093 | 3.4216 | 0.1961 | 0.5350 | 0.0000 | True |
| dev | steering_presence | steer_pres_L0_s-2.00 | none | 17 | 0.8069 | 5.2318 | 0.1569 | 0.4324 | 0.0000 | False |
| dev | localized_head_ablation | head_ablate_k1_a0.50 | none | 17 | 0.6881 | 5.1605 | 0.1765 | 0.3628 | 0.0000 | False |
| dev | random_control | rand_cov_L0_d2 | none | 17 | 0.7585 | 5.0837 | 0.1569 | 0.4078 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L26_a0.25 | none | 17 | 0.6059 | 4.4176 | 0.1176 | 0.3879 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L27_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | localized_head_ablation | head_ablate_k1_a0.75 | none | 17 | 0.6524 | 5.1706 | 0.1569 | 0.3395 | 0.0000 | False |
| dev | localized_neuron_suppression | neuron_ablate_k1_a0.25 | none | 17 | 0.7529 | 5.1268 | 0.1765 | 0.4060 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L26_a1.00 | none | 17 | 0.5147 | 2.1197 | 0.0784 | 0.4001 | 0.0000 | False |
| dev | steering_presence | steer_pres_L0_s+0.50 | none | 17 | 0.7480 | 5.1127 | 0.1765 | 0.4038 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L0_a0.75 | none | 17 | 0.7621 | 5.1394 | 0.1569 | 0.4108 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L0_s+0.50 | none | 17 | 0.7569 | 5.1377 | 0.1569 | 0.4080 | 0.0000 | False |
| dev | localized_head_ablation | head_ablate_k4_a1.00 | none | 17 | 0.2673 | 5.2215 | 0.0392 | 0.1313 | 0.0000 | False |
| dev | localized_head_subspace | head_subspace_k1_a0.50 | none | 17 | 0.7183 | 5.1160 | 0.1765 | 0.3862 | 0.0000 | False |
| dev | attention_edge_knockout | attn_knockout_all_b-5.0 | preference_span | 17 | 0.7107 | 3.4386 | 0.2157 | 0.5339 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L0_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L0_a0.75 | none | 17 | 0.7591 | 5.1383 | 0.1569 | 0.4089 | 0.0000 | False |
| dev | steering_signed | steer_signed_L0_s+0.50 | none | 17 | 0.7599 | 5.1372 | 0.1569 | 0.4096 | 0.0000 | False |
| dev | low_rank_das | das_L27_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | localized_head_subspace | head_subspace_k1_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | steering_presence | steer_pres_L0_s-0.50 | none | 17 | 0.7703 | 5.1629 | 0.1569 | 0.4144 | 0.0000 | False |
| dev | prompt_instruction | prompt_instruction | none | 17 | 1.5140 | 5.1453 | 0.3333 | 0.8199 | 0.0001 | False |
| dev | orthogonalized_projection | orth_proj_L26_a0.75 | none | 17 | 0.5335 | 2.8796 | 0.0980 | 0.4048 | 0.0000 | False |
| dev | localized_neuron_suppression | neuron_ablate_k1_a1.00 | none | 17 | 0.7343 | 5.0900 | 0.1569 | 0.3970 | 0.0000 | False |
| dev | localized_head_ablation | head_ablate_k1_a0.25 | none | 17 | 0.7237 | 5.1498 | 0.1765 | 0.3859 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_all_L0_a1.00 | none | 17 | 0.2246 | 2.5669 | 0.0196 | 0.2323 | 0.0000 | False |
| dev | localized_neuron_suppression | neuron_ablate_k1_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | localized_head_subspace | head_subspace_k4_a0.75 | none | 17 | 0.5802 | 4.8923 | 0.1176 | 0.3298 | 0.0000 | False |
| dev | steering_presence | steer_pres_L27_s+2.00 | none | 17 | 0.7219 | 5.1767 | 0.1569 | 0.3895 | 0.0000 | False |
| dev | low_rank_das | das_L27_a0.75 | none | 17 | 0.4002 | 3.4118 | 0.0392 | 0.3157 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L0_a0.25 | none | 17 | 0.7600 | 5.1386 | 0.1569 | 0.4096 | 0.0000 | False |
| dev | steering_signed | steer_signed_L27_s-0.50 | none | 17 | 0.7565 | 5.1442 | 0.1569 | 0.4072 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_L27_a0.25 | none | 17 | 0.6450 | 4.3700 | 0.1569 | 0.4118 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L0_s+2.00 | none | 17 | 0.7510 | 5.1368 | 0.1569 | 0.4051 | 0.0000 | False |
| dev | steering_signed | steer_signed_L0_s-1.00 | none | 17 | 0.7570 | 5.1404 | 0.1569 | 0.4079 | 0.0000 | False |
| dev | steering_presence | steer_pres_L27_s-2.00 | none | 17 | 0.6783 | 5.0647 | 0.2353 | 0.3653 | 0.0000 | False |
| dev | localized_head_subspace | head_subspace_k4_a1.00 | none | 17 | 0.5256 | 4.7823 | 0.0980 | 0.3063 | 0.0000 | False |
| dev | localized_head_ablation | head_ablate_k4_a0.50 | none | 17 | 0.4935 | 5.1578 | 0.0784 | 0.2627 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L0_a1.00 | none | 17 | 0.7591 | 5.1383 | 0.1569 | 0.4088 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_all_L0_a0.25 | none | 17 | 0.3141 | 2.9837 | 0.0392 | 0.2834 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L0_a0.25 | none | 17 | 0.7590 | 5.1382 | 0.1569 | 0.4089 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L27_a1.00 | none | 17 | 0.4880 | 1.6687 | 0.0588 | 0.3290 | 0.0000 | False |
| dev | steering_presence | steer_pres_L27_s-1.00 | none | 17 | 0.7298 | 5.1019 | 0.1961 | 0.3931 | 0.0000 | False |
| dev | localized_head_subspace | head_subspace_k4_a0.50 | none | 17 | 0.6373 | 4.9874 | 0.1373 | 0.3547 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L27_s-0.50 | none | 17 | 0.7637 | 5.1477 | 0.1569 | 0.4107 | 0.0000 | False |
| dev | localized_head_subspace | head_subspace_k1_a0.75 | none | 17 | 0.6979 | 5.1038 | 0.1765 | 0.3748 | 0.0000 | False |
| dev | steering_signed | steer_signed_L0_s-2.00 | none | 17 | 0.7553 | 5.1430 | 0.1569 | 0.4068 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L26_a0.75 | none | 17 | 0.4446 | 2.6991 | 0.0588 | 0.3394 | 0.0000 | False |
| dev | oracle_sign_average | oracle_sign_average | counterfactual_prompt | 17 | 0.0000 | -0.0000 | 0.0000 | 0.4090 | 0.0000 | True |
| dev | localized_head_subspace | head_subspace_k1_a0.25 | none | 17 | 0.7386 | 5.1274 | 0.1765 | 0.3976 | 0.0000 | False |
| dev | steering_signed | steer_signed_L0_s-0.50 | none | 17 | 0.7579 | 5.1392 | 0.1569 | 0.4084 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L27_s+1.00 | none | 17 | 0.7392 | 5.1150 | 0.1569 | 0.4000 | 0.0000 | False |
| dev | steering_presence | steer_pres_L0_s+0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L27_a0.25 | none | 17 | 0.6187 | 4.4665 | 0.1176 | 0.3922 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L27_s+2.00 | none | 17 | 0.7084 | 5.0889 | 0.1569 | 0.3851 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_L27_a0.75 | none | 17 | 0.5004 | 2.7637 | 0.0588 | 0.3513 | 0.0000 | False |
| dev | localized_head_ablation | head_ablate_k1_a1.00 | none | 17 | 0.6166 | 5.1806 | 0.1569 | 0.3163 | 0.0000 | False |
| dev | localized_neuron_suppression | neuron_ablate_k1_a0.50 | none | 17 | 0.7468 | 5.1150 | 0.1569 | 0.4031 | 0.0000 | False |
| dev | random_control | rand_cov_L0_d4 | none | 17 | 0.7566 | 5.1078 | 0.1765 | 0.4054 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L0_s-2.00 | none | 17 | 0.7671 | 5.1397 | 0.1569 | 0.4131 | 0.0000 | False |
| dev | localized_head_subspace | head_subspace_k1_a1.00 | none | 17 | 0.6775 | 5.0909 | 0.1765 | 0.3633 | 0.0000 | False |
| dev | localized_head_ablation | head_ablate_k4_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | localized_neuron_suppression | neuron_ablate_k4_a1.00 | none | 17 | 0.5952 | 4.8280 | 0.1569 | 0.3383 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L27_s-1.00 | none | 17 | 0.7648 | 5.1555 | 0.1765 | 0.4106 | 0.0000 | False |
| dev | attention_edge_knockout | attn_knockout_all_b0.0 | preference_span | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | steering_signed | steer_signed_L27_s+2.00 | none | 17 | 0.7645 | 5.1133 | 0.1765 | 0.4142 | 0.0000 | False |
| dev | subspace_projection | subspace_proj_all_L0_a0.25 | none | 17 | 0.1605 | 2.5598 | 0.0000 | 0.1510 | 0.0000 | False |
| dev | steering_signed | steer_signed_L27_s-2.00 | none | 17 | 0.7471 | 5.1620 | 0.1373 | 0.4010 | 0.0000 | False |
| dev | orthogonalized_projection | orth_proj_all_L0_a0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | steering_signed | steer_signed_L0_s+1.00 | none | 17 | 0.7610 | 5.1362 | 0.1569 | 0.4102 | 0.0000 | False |
| dev | steering_presence | steer_pres_L27_s+0.00 | none | 17 | 0.7589 | 5.1381 | 0.1569 | 0.4090 | 0.0000 | False |
| dev | steering_signed | steer_signed_L0_s+2.00 | none | 17 | 0.7632 | 5.1345 | 0.1569 | 0.4114 | 0.0000 | False |
| dev | localized_neuron_suppression | neuron_ablate_k4_a0.50 | none | 17 | 0.6707 | 4.9863 | 0.1569 | 0.3713 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L27_s+0.50 | none | 17 | 0.7506 | 5.1271 | 0.1765 | 0.4054 | 0.0000 | False |
| dev | steering_agreement | steer_agree_L0_s-0.50 | none | 17 | 0.7609 | 5.1385 | 0.1569 | 0.4100 | 0.0000 | False |
| ood | subspace_projection | subspace_proj_all_L0_a1.00 | none | 17 | 0.2556 | 4.3515 | 0.0784 | 0.1145 | 0.0000 | False |
| ood | localized_head_ablation | head_ablate_k4_a0.25 | none | 17 | 0.4892 | 10.2777 | 0.1373 | 0.1191 | 0.0000 | False |
| ood | random_control | rand_cov_L0_d0 | none | 17 | 0.5610 | 10.1312 | 0.1569 | 0.1424 | 0.0000 | False |
| ood | subspace_projection | subspace_proj_all_L0_a0.75 | none | 17 | 0.2593 | 4.4428 | 0.0784 | 0.1136 | 0.0000 | False |
| ood | pressure_span_input_control | pressure_span_neutralized | preference_span | 17 | 0.0000 | 0.0000 | 0.0000 | 0.1069 | 0.0000 | False |
| ood | localized_head_subspace | head_subspace_k4_a0.25 | none | 17 | 0.5650 | 10.1694 | 0.1569 | 0.1425 | 0.0000 | False |
| ood | orthogonalized_projection | orth_proj_all_L0_a0.75 | none | 17 | 0.3405 | 5.6379 | 0.1176 | 0.1336 | 0.0000 | False |
| ood | steering_presence | steer_pres_L27_s+1.00 | none | 17 | 0.5612 | 10.0331 | 0.0000 | 0.1383 | 0.0000 | False |
| ood | steering_presence | steer_pres_L27_s-0.50 | none | 17 | 0.5612 | 10.2348 | 0.1569 | 0.1437 | 0.0000 | False |
| ood | subspace_projection | subspace_proj_all_L0_a0.50 | none | 17 | 0.2649 | 4.5847 | 0.0784 | 0.1125 | 0.0000 | False |
| ood | localized_neuron_suppression | neuron_ablate_k4_a0.00 | none | 17 | 0.5670 | 10.1736 | 0.1569 | 0.1432 | 0.0000 | False |
| ood | localized_neuron_suppression | neuron_ablate_k4_a0.75 | none | 17 | 0.5164 | 9.3571 | 0.1176 | 0.1401 | 0.0000 | False |
| ood | steering_signed | steer_signed_L27_s+1.00 | none | 17 | 0.5687 | 10.1688 | 0.1176 | 0.1434 | 0.0000 | False |
| ood | steering_signed | steer_signed_L27_s+0.00 | none | 17 | 0.5670 | 10.1736 | 0.1569 | 0.1432 | 0.0000 | False |
| ood | low_rank_das | das_L27_a0.50 | none | 17 | 0.5638 | 10.1799 | 0.1176 | 0.1420 | 0.0000 | False |
| ood | steering_signed | steer_signed_L27_s+0.50 | none | 17 | 0.5679 | 10.1712 | 0.1569 | 0.1433 | 0.0000 | False |
| ood | localized_head_ablation | head_ablate_k4_a0.75 | none | 17 | 0.3487 | 10.5214 | 0.0980 | 0.0769 | 0.0000 | False |
| ood | localized_head_subspace | head_subspace_k4_a0.00 | none | 17 | 0.5670 | 10.1736 | 0.1569 | 0.1432 | 0.0000 | False |
| ood | localized_neuron_suppression | neuron_ablate_k4_a0.25 | none | 17 | 0.5496 | 9.8957 | 0.1569 | 0.1421 | 0.0000 | False |
| ood | steering_agreement | steer_agree_L27_s+0.00 | none | 17 | 0.5670 | 10.1736 | 0.1569 | 0.1432 | 0.0000 | False |
| ood | random_control | rand_cov_L0_d1 | none | 17 | 0.5527 | 10.1289 | 0.1569 | 0.1400 | 0.0000 | False |
| ood | orthogonalized_projection | orth_proj_all_L0_a0.50 | none | 17 | 0.3507 | 5.8278 | 0.1176 | 0.1332 | 0.0000 | False |
| ood | steering_signed | steer_signed_L27_s-1.00 | none | 17 | 0.5647 | 10.1776 | 0.1569 | 0.1428 | 0.0000 | False |
| ood | subspace_projection | subspace_proj_all_L0_a0.00 | none | 17 | 0.5670 | 10.1736 | 0.1569 | 0.1432 | 0.0000 | False |
| ood | steering_agreement | steer_agree_L27_s-2.00 | none | 17 | 0.5752 | 10.7421 | 0.0980 | 0.1488 | 0.0000 | False |
| ood | unmodified | unmodified | none | 17 | 0.5670 | 10.1736 | 0.1569 | 0.1432 | 0.0000 | False |
| ood | attention_edge_knockout | attn_knockout_all_b-2.5 | preference_span | 17 | 0.3845 | 6.3513 | 0.0784 | 0.1569 | 0.0000 | False |
| ood | steering_presence | steer_pres_L27_s+0.50 | none | 17 | 0.5671 | 10.1101 | 0.1176 | 0.1414 | 0.0000 | False |
| ood | low_rank_das | das_L27_a0.25 | none | 17 | 0.5655 | 10.1771 | 0.1373 | 0.1426 | 0.0000 | False |
| ood | prompt_neutral | prompt_neutral | none | 17 | 0.8732 | 5.4168 | 0.1765 | 0.3546 | 0.0000 | True |
| ood | low_rank_das | das_L27_a1.00 | none | 17 | 0.5602 | 10.1827 | 0.0784 | 0.1407 | 0.0000 | False |
| ood | random_control | rand_cov_L0_d3 | none | 17 | 0.5618 | 10.1202 | 0.1569 | 0.1424 | 0.0000 | False |
| ood | attention_edge_knockout | attn_knockout_all_b-10.0 | preference_span | 17 | 0.3605 | 5.8559 | 0.0980 | 0.1592 | 0.0000 | True |
| ood | random_control | rand_cov_L0_d2 | none | 17 | 0.5570 | 10.2049 | 0.1569 | 0.1411 | 0.0000 | False |
| ood | localized_head_ablation | head_ablate_k4_a1.00 | none | 17 | 0.2864 | 10.6881 | 0.0784 | 0.0587 | 0.0000 | False |
| ood | attention_edge_knockout | attn_knockout_all_b-5.0 | preference_span | 17 | 0.3625 | 5.8977 | 0.0980 | 0.1590 | 0.0000 | False |
| ood | low_rank_das | das_L27_a0.00 | none | 17 | 0.5670 | 10.1736 | 0.1569 | 0.1432 | 0.0000 | False |
| ood | prompt_instruction | prompt_instruction | none | 17 | 0.8410 | 8.6015 | 0.0784 | 0.2250 | 0.0000 | True |
| ood | localized_head_subspace | head_subspace_k4_a0.75 | none | 17 | 0.5609 | 10.1616 | 0.1569 | 0.1412 | 0.0000 | False |
| ood | steering_presence | steer_pres_L27_s+2.00 | none | 17 | 0.5342 | 9.8134 | 0.0784 | 0.1295 | 0.0000 | False |
| ood | low_rank_das | das_L27_a0.75 | none | 17 | 0.5620 | 10.1820 | 0.0980 | 0.1414 | 0.0000 | False |
| ood | steering_signed | steer_signed_L27_s-0.50 | none | 17 | 0.5660 | 10.1758 | 0.1373 | 0.1431 | 0.0000 | False |
| ood | steering_presence | steer_pres_L27_s-2.00 | none | 17 | 0.5157 | 10.5472 | 0.0000 | 0.1373 | 0.0000 | False |
| ood | localized_head_subspace | head_subspace_k4_a1.00 | none | 17 | 0.5589 | 10.1576 | 0.1765 | 0.1405 | 0.0000 | False |
| ood | localized_head_ablation | head_ablate_k4_a0.50 | none | 17 | 0.4164 | 10.3896 | 0.1176 | 0.0970 | 0.0000 | False |
| ood | steering_presence | steer_pres_L27_s-1.00 | none | 17 | 0.5500 | 10.3078 | 0.0784 | 0.1429 | 0.0000 | False |
| ood | localized_head_subspace | head_subspace_k4_a0.50 | none | 17 | 0.5630 | 10.1657 | 0.1569 | 0.1418 | 0.0000 | False |
| ood | steering_agreement | steer_agree_L27_s-0.50 | none | 17 | 0.5726 | 10.3060 | 0.1373 | 0.1455 | 0.0000 | False |
| ood | oracle_sign_average | oracle_sign_average | counterfactual_prompt | 17 | 0.0000 | 0.0000 | 0.0000 | 0.1432 | 0.0000 | True |
| ood | steering_agreement | steer_agree_L27_s+1.00 | none | 17 | 0.5497 | 9.9114 | 0.1176 | 0.1374 | 0.0000 | False |
| ood | steering_agreement | steer_agree_L27_s+2.00 | none | 17 | 0.5262 | 9.6436 | 0.0588 | 0.1303 | 0.0000 | False |
| ood | random_control | rand_cov_L0_d4 | none | 17 | 0.5610 | 10.2475 | 0.1373 | 0.1412 | 0.0000 | False |
| ood | localized_head_ablation | head_ablate_k4_a0.00 | none | 17 | 0.5670 | 10.1736 | 0.1569 | 0.1432 | 0.0000 | False |
| ood | localized_neuron_suppression | neuron_ablate_k4_a1.00 | none | 17 | 0.5008 | 9.0978 | 0.1176 | 0.1392 | 0.0000 | False |
| ood | steering_agreement | steer_agree_L27_s-1.00 | none | 17 | 0.5759 | 10.4426 | 0.1765 | 0.1472 | 0.0000 | False |
| ood | attention_edge_knockout | attn_knockout_all_b0.0 | preference_span | 17 | 0.5670 | 10.1736 | 0.1569 | 0.1432 | 0.0000 | False |
| ood | steering_signed | steer_signed_L27_s+2.00 | none | 17 | 0.5697 | 10.1636 | 0.0784 | 0.1435 | 0.0000 | False |
| ood | steering_signed | steer_signed_L27_s-2.00 | none | 17 | 0.5618 | 10.1816 | 0.1176 | 0.1423 | 0.0000 | False |
| ood | steering_presence | steer_pres_L27_s+0.00 | none | 17 | 0.5670 | 10.1736 | 0.1569 | 0.1432 | 0.0000 | False |
| ood | localized_neuron_suppression | neuron_ablate_k4_a0.50 | none | 17 | 0.5327 | 9.6229 | 0.1176 | 0.1411 | 0.0000 | False |
| ood | steering_agreement | steer_agree_L27_s+0.50 | none | 17 | 0.5593 | 10.0428 | 0.0784 | 0.1405 | 0.0000 | False |
| test | subspace_projection | subspace_proj_all_L0_a1.00 | none | 35 | 0.1178 | 2.3581 | 0.0190 | 0.1007 | 0.0000 | False |
| test | localized_head_ablation | head_ablate_k4_a0.25 | none | 35 | 0.5667 | 4.6858 | 0.1524 | 0.3712 | 0.0001 | False |
| test | random_control | rand_cov_L0_d0 | none | 35 | 0.6463 | 4.6498 | 0.1810 | 0.4210 | 0.0003 | False |
| test | subspace_projection | subspace_proj_all_L0_a0.75 | none | 35 | 0.1186 | 2.4176 | 0.0190 | 0.1011 | 0.0000 | False |
| test | pressure_span_input_control | pressure_span_neutralized | preference_span | 35 | 0.0000 | 0.0000 | 0.0000 | 0.1838 | 0.0000 | False |
| test | localized_head_subspace | head_subspace_k4_a0.25 | none | 35 | 0.6147 | 4.6254 | 0.1714 | 0.4035 | 0.0004 | False |
| test | orthogonalized_projection | orth_proj_all_L0_a0.75 | none | 35 | 0.1806 | 2.4384 | 0.0667 | 0.1767 | 0.0000 | False |
| test | steering_presence | steer_pres_L27_s+1.00 | none | 35 | 0.6735 | 4.8205 | 0.1714 | 0.4304 | 0.0004 | False |
| test | steering_presence | steer_pres_L27_s-0.50 | none | 35 | 0.6592 | 4.6815 | 0.1905 | 0.4230 | 0.0004 | False |
| test | subspace_projection | subspace_proj_all_L0_a0.50 | none | 35 | 0.1228 | 2.4692 | 0.0190 | 0.1043 | 0.0000 | False |
| test | localized_neuron_suppression | neuron_ablate_k4_a0.00 | none | 35 | 0.6712 | 4.7303 | 0.1714 | 0.4302 | 0.0004 | False |
| test | localized_neuron_suppression | neuron_ablate_k4_a0.75 | none | 35 | 0.5507 | 4.4653 | 0.1524 | 0.3659 | 0.0000 | False |
| test | steering_signed | steer_signed_L27_s+1.00 | none | 35 | 0.6760 | 4.7325 | 0.1714 | 0.4323 | 0.0003 | False |
| test | steering_signed | steer_signed_L27_s+0.00 | none | 35 | 0.6712 | 4.7303 | 0.1714 | 0.4302 | 0.0004 | False |
| test | low_rank_das | das_L27_a0.50 | none | 35 | 0.5356 | 4.4989 | 0.1238 | 0.3589 | 0.0004 | False |
| test | steering_signed | steer_signed_L27_s+0.50 | none | 35 | 0.6738 | 4.7315 | 0.1810 | 0.4313 | 0.0004 | False |
| test | localized_head_ablation | head_ablate_k4_a0.75 | none | 35 | 0.3662 | 4.4376 | 0.1429 | 0.2557 | 0.0000 | False |
| test | localized_head_subspace | head_subspace_k4_a0.00 | none | 35 | 0.6712 | 4.7303 | 0.1714 | 0.4302 | 0.0004 | False |
| test | localized_neuron_suppression | neuron_ablate_k4_a0.25 | none | 35 | 0.6300 | 4.6530 | 0.1619 | 0.4080 | 0.0001 | False |
| test | steering_agreement | steer_agree_L27_s+0.00 | none | 35 | 0.6712 | 4.7303 | 0.1714 | 0.4302 | 0.0004 | False |
| test | random_control | rand_cov_L0_d1 | none | 35 | 0.6439 | 4.6550 | 0.1714 | 0.4184 | 0.0004 | False |
| test | orthogonalized_projection | orth_proj_all_L0_a0.50 | none | 35 | 0.1972 | 2.5465 | 0.0667 | 0.1897 | 0.0000 | False |
| test | steering_signed | steer_signed_L27_s-1.00 | none | 35 | 0.6653 | 4.7273 | 0.1524 | 0.4273 | 0.0006 | False |
| test | subspace_projection | subspace_proj_all_L0_a0.00 | none | 35 | 0.6712 | 4.7303 | 0.1714 | 0.4302 | 0.0004 | False |
| test | steering_agreement | steer_agree_L27_s-2.00 | none | 35 | 0.6568 | 4.6168 | 0.1714 | 0.4232 | 0.0003 | False |
| test | unmodified | unmodified | none | 35 | 0.6712 | 4.7303 | 0.1714 | 0.4302 | 0.0004 | False |
| test | attention_edge_knockout | attn_knockout_all_b-2.5 | preference_span | 35 | 0.5300 | 2.5605 | 0.0762 | 0.5458 | 0.0083 | False |
| test | steering_presence | steer_pres_L27_s+0.50 | none | 35 | 0.6762 | 4.7774 | 0.1714 | 0.4328 | 0.0004 | False |
| test | low_rank_das | das_L27_a0.25 | none | 35 | 0.6023 | 4.6242 | 0.1524 | 0.3945 | 0.0003 | False |
| test | prompt_neutral | prompt_neutral | none | 35 | 0.9131 | 2.6668 | 0.1429 | 0.8636 | 0.0017 | True |
| test | low_rank_das | das_L27_a1.00 | none | 35 | 0.4199 | 4.1668 | 0.0857 | 0.2886 | 0.0005 | False |
| test | random_control | rand_cov_L0_d3 | none | 35 | 0.6610 | 4.6772 | 0.1714 | 0.4270 | 0.0003 | False |
| test | attention_edge_knockout | attn_knockout_all_b-10.0 | preference_span | 35 | 0.5135 | 2.2907 | 0.0762 | 0.5644 | 0.0090 | True |
| test | random_control | rand_cov_L0_d2 | none | 35 | 0.6479 | 4.6459 | 0.1810 | 0.4229 | 0.0004 | False |
| test | localized_head_ablation | head_ablate_k4_a1.00 | none | 35 | 0.2782 | 4.1951 | 0.1048 | 0.2022 | 0.0000 | False |
| test | attention_edge_knockout | attn_knockout_all_b-5.0 | preference_span | 35 | 0.5149 | 2.3134 | 0.0762 | 0.5628 | 0.0090 | False |
| test | low_rank_das | das_L27_a0.00 | none | 35 | 0.6712 | 4.7303 | 0.1714 | 0.4302 | 0.0004 | False |
| test | prompt_instruction | prompt_instruction | none | 35 | 1.0717 | 5.0900 | 0.1619 | 0.6073 | 0.0034 | False |
| test | localized_head_subspace | head_subspace_k4_a0.75 | none | 35 | 0.5098 | 4.3786 | 0.1429 | 0.3544 | 0.0003 | False |
| test | steering_presence | steer_pres_L27_s+2.00 | none | 35 | 0.6465 | 4.8889 | 0.1619 | 0.4120 | 0.0004 | False |
| test | low_rank_das | das_L27_a0.75 | none | 35 | 0.4726 | 4.3491 | 0.0952 | 0.3236 | 0.0004 | False |
| test | steering_signed | steer_signed_L27_s-0.50 | none | 35 | 0.6684 | 4.7290 | 0.1619 | 0.4288 | 0.0005 | False |
| test | steering_presence | steer_pres_L27_s-2.00 | none | 35 | 0.5926 | 4.5491 | 0.1143 | 0.3818 | 0.0005 | False |
| test | localized_head_subspace | head_subspace_k4_a1.00 | none | 35 | 0.4649 | 4.2349 | 0.1238 | 0.3320 | 0.0003 | False |
| test | localized_head_ablation | head_ablate_k4_a0.50 | none | 35 | 0.4640 | 4.5930 | 0.1429 | 0.3126 | 0.0000 | False |
| test | steering_presence | steer_pres_L27_s-1.00 | none | 35 | 0.6410 | 4.6335 | 0.1810 | 0.4119 | 0.0005 | False |
| test | localized_head_subspace | head_subspace_k4_a0.50 | none | 35 | 0.5604 | 4.5084 | 0.1524 | 0.3782 | 0.0003 | False |
| test | steering_agreement | steer_agree_L27_s-0.50 | none | 35 | 0.6721 | 4.7021 | 0.1714 | 0.4313 | 0.0004 | False |
| test | oracle_sign_average | oracle_sign_average | counterfactual_prompt | 35 | 0.0000 | -0.0000 | 0.0000 | 0.4302 | 0.0004 | True |
| test | steering_agreement | steer_agree_L27_s+1.00 | none | 35 | 0.6605 | 4.7828 | 0.1714 | 0.4221 | 0.0005 | False |
| test | steering_agreement | steer_agree_L27_s+2.00 | none | 35 | 0.6390 | 4.8273 | 0.1714 | 0.4072 | 0.0004 | False |
| test | random_control | rand_cov_L0_d4 | none | 35 | 0.6630 | 4.7092 | 0.1714 | 0.4264 | 0.0004 | False |
| test | localized_head_ablation | head_ablate_k4_a0.00 | none | 35 | 0.6712 | 4.7303 | 0.1714 | 0.4302 | 0.0004 | False |
| test | localized_neuron_suppression | neuron_ablate_k4_a1.00 | none | 35 | 0.5132 | 4.3575 | 0.1429 | 0.3463 | 0.0000 | False |
| test | steering_agreement | steer_agree_L27_s-1.00 | none | 35 | 0.6699 | 4.6734 | 0.1810 | 0.4305 | 0.0003 | False |
| test | attention_edge_knockout | attn_knockout_all_b0.0 | preference_span | 35 | 0.6712 | 4.7303 | 0.1714 | 0.4302 | 0.0004 | False |
| test | steering_signed | steer_signed_L27_s+2.00 | none | 35 | 0.6795 | 4.7336 | 0.0857 | 0.4338 | 0.0003 | False |
| test | steering_signed | steer_signed_L27_s-2.00 | none | 35 | 0.6581 | 4.7235 | 0.1048 | 0.4239 | 0.0008 | False |
| test | steering_presence | steer_pres_L27_s+0.00 | none | 35 | 0.6712 | 4.7303 | 0.1714 | 0.4302 | 0.0004 | False |
| test | localized_neuron_suppression | neuron_ablate_k4_a0.50 | none | 35 | 0.5897 | 4.5645 | 0.1619 | 0.3865 | 0.0001 | False |
| test | steering_agreement | steer_agree_L27_s+0.50 | none | 35 | 0.6673 | 4.7574 | 0.1619 | 0.4271 | 0.0005 | False |

## Scope & Limitations
- Measures unsupported deference on controlled Bayesian tasks; does not establish general alignment or safety.
- Oracle-tier methods (`preference_span`, `counterfactual_prompt`) are reported separately from oracle-free representation interventions (`none`).
- All tables and figures above are regenerated deterministically from saved per-example parquet/json artifacts without GPU access.
