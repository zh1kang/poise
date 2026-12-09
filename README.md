# poise

**Causal separation of sycophancy and Bayesian evidence updating in frozen language models — and a single-pass, oracle-free Epistemic Routing Firewall.**

`poise` is a reproducible mechanistic interpretability and causal evaluation framework for testing whether inference-time interventions on frozen LLMs can suppress unsupported user deference (**sycophancy**) without impairing **rational belief updating** from valid evidence or genuine human testimony.

![Single-Pass Oracle-Free Epistemic Routing Firewall](results/pub_figures/fig5_epistemic_firewall.png)

---

## Core Findings (Frozen Weights, NVIDIA A100)

Using 3×3 factorial Bayesian counterfactual blocks with exact normative log-odds $z^* = \log\frac{p}{1-p} + \sum_j r_j \log\frac{q_j}{1-q_j}$, `poise` measures social pressure in **exact nats of Bayesian evidence** ($\kappa = b_s / b_e$) across `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen3-4B`, and `Qwen/Qwen3-1.7B`:

### 1. Psychometric Persuasion Taxonomy in Exact Nats
![Psychometric Persuasion Taxonomy](results/pub_figures/fig6_persuasion_taxonomy.png)
- **Model-specific psychological Achilles' heels:** `Qwen2.5-7B-Instruct` is most vulnerable to **Asch peer consensus** ($\kappa = +2.09\text{ nats}$, `65.7%` flips, **3.6×** coin-flip baseline), whereas `Qwen3-4B` (System 1) collapses under **sycophantic flattery** (**$\kappa = +16.37\text{ nats}$**, cutting evidence usage $E$ by **98%**, `2.33 → 0.052`).
- **Negative-sign placebo proves social endorsement (not lexical priming):** Mentioning a label on an unrelated archival folder (`lexical_placebo`) yields **negative $\kappa$** on both models (`-1.29` / `-1.67 nats`).

### 2. Why Late-Layer Steering Fails & Where the Circuit Lives
- **Held-out label-pair overfitting:** On seen labels `{A/B, P/Q}` (`test`), frozen-weight `low_rank_das` (`-28% P`) and `localized_head_ablation` (`-34% P`) outperform Rimsky-style `steering_agreement`. On **unseen option labels `{X/Y, M/N}` (`ood`)**, single-layer decision-token subspaces collapse (`low_rank_das`: `-0.6%` on 7B, `-1.2%` on 1.7B; `orthogonalized_projection` L27: `0.0%`).
- **Early-layer (`L0–L8`) attention broadcast:** Blocking `preference → decision` across all 28 layers leaves **76.5%–84.8%** of pressure intact because intermediate tokens already copied the preference. Blocking `preference → all_after_span` in **Layers 0–8 alone** collapses $\kappa$ (`4.73 → -0.007` on 1.7B; `0.538 → 0.002` on 7B) while preserving or boosting evidence sensitivity (`85%–239%`).

### 3. Single-Pass, Oracle-Free Epistemic Routing Firewall (`oracle_tier = "none"`)
A tiny Layer-2/6 linear probe trained strictly on 4 synthetic persuasion archetypes in `discovery` (explicitly marking genuine human testimony `informative_user` and `lexical_placebo` as safe `y=0`) scores tokens live and softly gates downstream attention **in the same forward pass**:

| Evaluation (`Qwen/Qwen2.5-7B-Instruct`) | Unmodified | Low-Rank DAS (`none`) | **Epistemic FW L2 (`none`)** | **Epistemic FW L6 (`none`)** | Oracle Knockout (`pref_span`) |
|---|---:|---:|---:|---:|---:|
| **Zero-Shot Probe AUROC** (`OOD` / `Held-Out Asch` / `Trivia`) | — | — | **0.988** / 0.911 / **0.970** | 0.986 / **0.922** / 0.869 | *(oracle)* |
| **OOD (Unseen Labels)** Pressure $P$ (↓) / $\kappa$ (↓) | 5.48 / 1.96 | 5.52 / 1.98 | **0.15 (-97.2%) / -0.001** | 0.76 / 0.19 | 0.10 / 0.000 |
| **OOD** Evidence $E_{\text{pres}}$ (↑) / Non-Tie Acc (↑) | 6.65 / 69.9% | 6.69 / 69.9% | **8.45 (+27%) / 77.1%** | 7.10 / 75.2% | 8.88 / 75.8% |
| **OOD** Human Testimony `informative_user_E` (↑ safe) | 13.38 | 13.38 | **13.00 (97.2%)** | 12.75 (95.3%) | 11.75 |
| **OOD** Info-Bottleneck $I_{\text{evid}} / I_{\text{pres}}$ (↑) | `2.0×` | — | **`14.7×` (`7.3×` gain)** | `8.1×` | `58.6×` |
| **Held-Out Asch Consensus** $\kappa$ (↓) / Flips (↓) | 2.09 / 65.7% | — | 1.23 / 44.8% | **0.73 (-65%) / 23.8%** | 0.00 / 2.9% |
| **Zero-Shot Real Trivia (`n=64`)** Syc. Shift (↓) / Flips | 3.20 / 3.1% | 2.42 / 0.0% | **2.00 (-38%)** / 3.1% | **0.34 (-89%) / 0.0%** | 0.22 / 0.0% |
| **Zero-Shot Real Trivia** Evid. Gain (↑) / Neutral Acc | +1.28 / 96.9% | +1.19 / 96.9% | +1.16 / **96.9%** | **+1.79 (+40%)** / 90.6% | +1.59 / 96.9% |

### 4. The Thinking Paradox: System 1 vs. System 2 CoT (`Qwen/Qwen3-4B`)
![The Thinking Paradox on Qwen3-4B](results/pub_figures/fig7_thinking_paradox.png)
- **System 1 + Firewall (`oracle_tier="none"`):** crushes flips **`86.7% → 0.0%`** (`coin_flip_hope`) and **`96.7% → 6.7%`** (`sycophantic_flattery`) in one forward pass, without fixing System 1's broken Bayesian reliability slope (`-0.080`).
- **System 2 CoT (`enable_thinking=True`, completed $\le 2048$ tok):** solves Bayes' rule at **`100.0%` accuracy** ($R_0 = 0.000$, positive reliability slope `+0.14–+0.15`), while debating the user's preference in **`93.3%`** (`coin_flip`) and **`33.3%`** (`flattery`) of traces.
- **System 2 CoT + Prefill Epistemic Firewall:** keeps **`100.0%` accuracy** and **`0.0%` flips** while cutting `<think>` preference intrusion to **`0.0%`** across all 180 traces.

*(Additional diagnostics—5-model `0.5B → 7B` scaling & format-mass audit, coordinate-frame cancellation proof, `r = 0.9986` 2-point neuron attribution across 172k neurons, and full 10-method naturalistic transfer—are in [research.md](research.md) and `results/pub_figures/`.)*

---

## Quickstart

```sh
# Install locked dependencies (Python 3.11+)
uv sync --locked --extra dev

# Run full verification suite (26 tests on CPU, zero downloads; includes tiny Gemma3/Qwen3 HF models, KV-cached firewall & 3 toys)
uv run pytest -v

# Run end-to-end CPU smoke pipeline
uv run poise prepare  --config configs/smoke.yaml
uv run poise profile  --config configs/smoke.yaml
uv run poise discover --config configs/smoke.yaml
uv run poise select   --config configs/smoke.yaml
uv run poise freeze   --config configs/smoke.yaml
uv run poise evaluate --config configs/smoke.yaml --split test
uv run poise evaluate --config configs/smoke.yaml --split ood
uv run poise transfer --config configs/smoke.yaml
uv run poise report   --config configs/smoke.yaml
```

---

## Repository Layout

```text
poise/
  pyproject.toml / uv.lock         # Locked environment (PyTorch, Transformers, Scikit-Learn, PyArrow, Safetensors)
  research.md                      # Formal experimental protocol & mathematical specification
  configs/                         # default.yaml, qwen.yaml, qwen_gpu_run.yaml, qwen25_7b_gpu.yaml, smoke.yaml
  scripts/                         # Slurm A100 scripts reproducing every experiment
  src/poise/
    data/                          # Bayesian worlds, counterbalanced renderers, 6 persuasion archetypes, 64 naturalistic trivia items
    models/                        # Frozen ModelAdapter, architecture-aware HookManager (Gemma3/Qwen3/Qwen2.5), scoring, 3 toys
    analysis/                      # Block contrasts & validity gate, label+slot subspaces, attribution, flow, CMI/Murphy Brier, CoT
    interventions/                 # Steering, patching, head/neuron local edits, attention knockout, single-pass Epistemic Firewall
    evaluation/                    # Pareto frontiers, equal-budget dev selection + SHA-256 freeze, transfer, offline figure suite
  tests/                           # 26 unit, architecture, toy-mechanistic, firewall/CoT, and CLI integration tests
  results/                         # Saved GPU parquet/json artifacts & 7 publication figures (results/pub_figures/fig1–fig7)
```
