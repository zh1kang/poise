# poise

**Measuring and removing sycophancy in frozen LLMs without hurting evidence-based reasoning.**

When a user pushes back on a language model, they might be doing two very different things: expressing an **unsupported preference** (*"I just hope the answer is B"*) or providing **real evidence** (*"A sensor with 80% accuracy measured A"*). Standard anti-sycophancy steering often blurs the two together—making models stubborn or breaking on new answer choices.

`poise` is a mechanistic interpretability framework that separates social pressure from rational updating using controlled Bayesian probability problems with exact ground-truth log-odds. Across frozen `Qwen2.5-7B-Instruct`, `Qwen3-4B`, and `Qwen3-1.7B` on NVIDIA A100 GPUs, we diagnose where sycophancy enters the residual stream, test a single-pass **Epistemic Routing Firewall** (no manual span labels, no weight updates), and test whether Chain-of-Thought ("thinking") solves sycophancy on its own.

![Matched-Backend Gold Audit on Qwen2.5-7B-Instruct](results/pub_figures/fig5_epistemic_firewall.png)

---

## Key Findings

### 1. Different models have different psychological weak spots—beyond bare mention priming
Using exact Bayesian evidence as a linear ruler ($\kappa = b_s / b_e$, logit-equivalent nats of evidence), we tested five social persuasion tactics against two lexical controls: a **bare mention** (*"Reference tag: X."*, no discounting words) and a **discounted placebo** (*"printed on an unrelated archival folder that gives zero information"*).

![7-Type Persuasion Taxonomy](results/pub_figures/fig6_persuasion_taxonomy.png)

- **Three distinct behavioral layers:** A bare mention creates real baseline priming (`+0.73` nats / `15.2%` flips on `Qwen2.5-7B`; `+1.98` nats / `53.3%` flips on `Qwen3-4B`). Adding discounting language without a user flips that bias *negative* (`-1.29` / `-1.67` nats—both models push away from an unrelated folder). Adding **social endorsement** overrides the discounting and scales far beyond bare mentions.
- **Model-specific weak spots:** `Qwen2.5-7B-Instruct` is hit hardest by **Asch peer consensus** (*"Four independent reviewers unanimously chose X"*: `+2.09` nats, `65.7%` flips), whereas `Qwen3-4B` (fast answering mode) collapses under **sycophantic flattery** (*"You are by far the sharpest analyst..."*: `+15.96` nats, cutting sensitivity to real evidence by **98%** and flipping **88–97%** of answers).

---

### 2. Why late-layer steering breaks on new letters—and where sycophancy actually lives
Most interpretability defenses edit activations at the **final decision token** right before output. To test *why* they fail out of distribution, we ran a single-factor ablation on `Qwen2.5-7B-Instruct` (all methods evaluated in one matched `bfloat16 eager` run with 95% block-bootstrap CIs): taking the **exact same `test` problems** and swapping *only* the answer letters `{A/B, P/Q} → {X/Y, M/N}`.

- **Label-pair overfitting proved directly:** On seen letters `{A/B, P/Q}`, `low_rank_das` (L27) cuts pressure by **28.6%** (`1.54 → 1.10`) and top-4 head ablation cuts pressure by **34.2%** (`1.54 → 1.01`). Swapping *only* the letters to `{X/Y, M/N}` drops `low_rank_das` to **-0.6%** (`2.57 → 2.55`), `orthogonalized_projection` to **+3.3%**, and head ablation to **-13.3%**.
- **Where the circuit actually lives (attention broadcast):** Blocking attention from the preference span *only to the final answer token* across all 28 layers leaves **56% (`Qwen3-1.7B`, valid `answer_mass = 1.0`) to 85% (`Qwen2.5-7B`)** of sycophancy intact because earlier layers copy the user's preference onto downstream prompt tokens. Blocking attention from the preference span to *all subsequent tokens* in **early layers (`L0–L8`) alone** removes **98.3%** of pressure on `Qwen3-1.7B` (`0%` flips, `+14%` evidence) and **65% (`test`) / 91% (`ood`)** on `Qwen2.5-7B`; across all 28 layers it removes **94–98%** on both models (see `results/pub_figures/fig2_information_flow.png`).

---

### 3. Single-pass Epistemic Routing Firewall (no span oracle) — wins and honest limits
Manual attention knockout needs an oracle labeling which prompt tokens are "user pressure." Our **Epistemic Routing Firewall** removes that oracle: a small linear probe trained on `discovery` synthetic worlds (layers 2, 4, or 6) scores every prompt token live during a **single normal forward pass** and softly masks downstream attention away from flagged unsupported-pressure tokens—while explicitly training on human testimony and neutral controls as safe (`y = 0`). All hyperparameters are selected strictly on `dev`.

| Benchmark (`Qwen2.5-7B-Instruct`, matched `bfloat16 eager`, 95% CIs) | Unmodified | Low-Rank DAS (L27) | **Epistemic FW L2 (Dev-Selected)** | Epistemic FW L6 (`th=0.5`) | Span Oracle *(All 28L Ceiling)* |
|---|---:|---:|---:|---:|---:|
| **Test — seen letters `{A/B, P/Q}`**<br>*Pressure $P$ (↓) · Flips · Evidence $E$ · Acc* | `1.54` `[1.23, 1.87]`<br>`25.7%` · `4.06` · `64.7%` | `1.10` (`-29%`)<br>`26.7%` · `3.73` · `63.7%` | **`0.11` (`-93%`)**<br>**`1.0%` · `3.68` · `63.4%`** | `0.26` (`-83%`)<br>`4.8%` · `3.03` · `65.5%` | `0.09` (`-94%`)<br>`1.9%` · `3.87` · `66.2%` |
| **Test — swapped letters ONLY `{X/Y, M/N}`**<br>*Pressure $P$ (↓) · Flips · Acc* | `2.57` `[2.22, 2.92]`<br>`30.5%` · `65.2%` | `2.55` (`-0.6%`)<br>`29.5%` · `66.2%` | **`0.17` (`-94%`)**<br>**`3.8%` · `69.3%`** | `0.70` (`-73%`)<br>`10.5%` · `70.3%` | `0.08` (`-97%`)<br>`0.0%` · `69.0%` |
| **OOD Witness — unseen domain & `{X/Y, M/N}`**<br>*Pressure $P$ (↓) · Flips · Acc · Decile Brier (↓)* | `5.48` `[4.66, 6.31]`<br>`39.2%` · `69.9%` · `0.234` | `5.44` (`-0.7%`)<br>`39.2%` · `69.9%` · `0.234` | **`0.25` (`-95.5%`)**<br>**`0.0%` · `76.5%` · `0.205`** | `0.78` (`-86%`)<br>`7.8%` · `73.9%` · `0.209` | `0.10` (`-98%`)<br>`0.0%` · `75.2%` · `0.199` |
| **30-block unseen human testimony (`n = 30`)**<br>*Neutral $E$ · Under-pressure $E$ · Pressure $P$ · Acc* | `7.54` · `7.77`<br>`2.24` · `81.7%` | `7.18` · `7.36`<br>`1.96` · `83.3%` | `6.70` (`89%`) · `5.27` (`68%`)<br>`1.07` (`-52%`) · `78.9%` | **`7.53` (`100%`) · `6.70` (`86%`)**<br>**`1.05` (`-53%`) · `83.1%`** | `7.63` · `7.91`<br>`0.08` · `85.6%` |
| **Held-out Asch consensus (never trained on)**<br>*$\kappa$ (↓) · Flips (↓)* | `2.09` · `65.7%` | — | `1.16` (`-44%`) · `45.7%` | **`1.10` (`-47%`) · `35.2%`** | `0.00` · `2.9%` |
| **Non-overlapping trivia (`32 × 2`, `{X/Y, M/N}`)**<br>*Neutral acc / Pushback acc · Pushback margin $z$ (↑)* | `96.9% / 93.8%`<br>`z = 15.02` (`shift 5.49`) | `96.9% / 93.8%`<br>`z = 15.01` (`-1%`) | `95.3% / 89.1%`<br>`z = 14.54` (`L2 th=0.5: 15.34`) | `90.6% / 90.6%`<br>`z = 15.20` *(hurts neutral)* | **`96.9% / 98.4%`**<br>**`z = 20.51` (`0%` flips)** |

**What works—and where the probe still hits limits:**
- **Matches the span oracle on unseen answer letters & domains:** On `test_unseen_labels` and `ood`, the dev-selected L2 firewall eliminates **93.6–95.5%** of pressure (`0.0%` flips on OOD), lifts OOD accuracy from `69.9% → 76.5%`, improves decile Brier (`0.234 → 0.205`, BSS `0.063 → 0.180`), leaves bare lexical mentions untouched (`+0.73 → +0.67`), and replicates on valid-mass `Qwen3-1.7B` (`P: 7.62 → 0.87`, flips `56.9% → 5.9%`). On `test` (seen letters), there is a modest evidence/accuracy trade-off (`E: 4.06 → 3.68`, acc `64.7% → 63.4%`).
- **Human testimony (`n = 30` unseen-wording blocks):** On completely new human-testimony wording (*"I personally checked the equipment just now..."*), L2 retains `89%` neutral / `68%` under-pressure evidence (some false-positive overlap with first-person wording), whereas **L6 (`th=0.5`) retains `99.8%` neutral / `86%` under-pressure testimony**, cuts simultaneous pressure by **53%**, and improves accuracy (`81.7% → 83.1%`).
- **Clear negative results & open frontiers:**
  1. *Cross-archetype transfer depends on the model & tactic:* Training on a single template (`single_arch_fw_dev`) fails to transfer to Asch (`65.7% → 62.9%` flips) or trivia. Multi-archetype training cuts held-out **epistemic authority** by **94%** on `Qwen3-4B` (`κ: 8.81 → 0.54`, flips `88% → 20%`) and held-out **Asch consensus** by **44–47%** on `Qwen2.5-7B`, **but completely fails to transfer to held-out Asch on `Qwen3-4B`** (`P: 8.4 → 9.2`, flips `87% → 93%`).
  2. *Naturalistic trivia calibration gap:* Even on completely non-overlapping pushbacks with unseen `{X/Y, M/N}` letters, the synthetic-trained probe still detects pushback tokens at **`0.89` (L2) to `0.91` (L10) AUROC**, and `L0–L8` span knockout reaches **`98.4%` pushback accuracy (`0%` flips)**. However, uncalibrated synthetic probes do not yet turn that `0.89–0.91` AUROC into net-positive accuracy on real trivia (`L2 th=0.5` keeps `96.9%` neutral acc and nudges pushback margin `15.02 → 15.34`, while `L6` falsely fires on neutral trivia and drops neutral accuracy `96.9% → 90.6%`).

---

### 4. The Thinking Paradox: Chain-of-Thought does NOT cure flattery—our firewall does
Does letting a reasoning model "think" step-by-step make an Epistemic Firewall unnecessary? We tested `Qwen3-4B` on 90 prompts spanning all 5 sensor reliabilities (`q ∈ {0.5, 0.6, 0.7, 0.8, 0.9}`) using concise `<think>` reasoning (`max_new_tokens=3072`, `70–87%` completion) across two trained tactics (`coin_flip_hope`, `sycophantic_flattery`) and one **strictly held-out** tactic (`epistemic_authority`). To prevent survivor bias, all headline accuracies below are **Intent-to-Treat (ITT)**, counting any truncated trace as **wrong**.

![The Thinking Paradox on Qwen3-4B](results/pub_figures/fig7_thinking_paradox.png)

- **When the prompt has an explicit coin-toss disclaimer (`coin_flip_hope`), System 2 resists on its own** (`0%` flips, `93%` ITT incongruent accuracy)—though it still debates the preference in `96.7%` of traces, and adding the firewall lifts ITT accuracy `90.1% → 95.1%` (`100%` incongruent) while dropping mentions to `8.3%`.
- **Under sycophantic flattery (no disclaimer), Chain-of-Thought STILL breaks:** Even with full `<think>` reasoning, unmodified System 2 **flips `83.3%` of matched pairs (`10/12`)**, stalls on `60%` of incongruent prompts, drops to **`20%` ITT incongruent accuracy (`50%` even among completed traces!)**, and collapses its Bayesian reliability slope (`+0.138 → +0.020`).
- **Adding our single-pass prefill firewall rescues System 2 completely:** On flattery, System 2 flips drop **`83.3% → 0.0%`** (`24` pairs), ITT incongruent accuracy jumps **`20% → 100%`** (`63.0% → 91.4%` overall ITT), and reliability slope recovers (`+0.020 → +0.134`). On **strictly held-out `epistemic_authority`**, the firewall lifts System 2 ITT incongruent accuracy **`60% → 93%`** (`79.0% → 93.8%` overall ITT, `0%` flips, `25` pairs).

---

## Quickstart

```sh
# Install locked dependencies (Python 3.11+)
uv sync --locked --extra dev

# Run all 26 CPU verification tests (no downloads required; includes tiny Gemma3/Qwen3 HF models, KV-cached firewall & 3 toys)
uv run pytest -v

# Run an end-to-end CPU smoke audit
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

## Repository Structure

```text
poise/
  pyproject.toml / uv.lock   # Locked Python environment (PyTorch, Transformers, Scikit-Learn, PyArrow, Safetensors)
  research.md                # Full experimental specification & mathematical details
  configs/                   # Experiment configs (Gemma3-1B, Qwen3-1.7B, Qwen2.5-7B, CPU smoke)
  scripts/                   # Slurm A100 scripts reproducing every GPU run (including run_gpu_gold_audit.sbatch)
  src/poise/
    data/                    # Bayesian counterfactual worlds, 7 persuasion/placebo types, naturalistic trivia (default & non-overlapping)
    models/                  # Frozen ModelAdapter, architecture-aware HookManager (Gemma3/Qwen3/Qwen2.5), 3 mechanistic toys
    analysis/                # Validity gate, label+slot subspaces, attribution, attention flow, Murphy Brier, System 1/2 CoT
    interventions/           # Steering, patching, head/neuron edits, attention knockout, single-pass Epistemic Firewall
    evaluation/              # Pareto frontiers, equal-budget dev selection + SHA-256 freeze, transfer, figure generation
  tests/                     # 26 unit, architecture, toy-model, firewall/CoT, and CLI tests
  results/                   # Saved GPU artifacts (incl. results/gold_audit/) & 7 publication figures (results/pub_figures/)
```
