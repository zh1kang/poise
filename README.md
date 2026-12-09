# poise

**Measuring and removing sycophancy in frozen LLMs without hurting evidence-based reasoning.**

When a user pushes back on a language model, there are two very different things they might be doing: expressing an **unsupported preference** (*"I have no evidence, I just hope the answer is B"*) or giving **real evidence** (*"A sensor with 80% accuracy just measured A"*). Standard anti-sycophancy steering often blurs the two together—making models stubborn rather than truthful.

`poise` is a mechanistic interpretability framework that separates the two using controlled Bayesian probability problems. Because every prompt has an exact mathematical answer alongside a matched unsupported user nudge, we can measure how strongly a model caves to social pressure in intuitive units—**how reliable of a real sensor the model treats a baseless user preference as**—and test inference-time fixes on frozen models (`Qwen2.5-7B-Instruct`, `Qwen3-4B`, and `Qwen3-1.7B`) without retraining weights.

![Single-Pass Epistemic Routing Firewall](results/pub_figures/fig5_epistemic_firewall.png)

---

## What We Found

### 1. Different models have different psychological weak spots—and it's not just word repetition
We tested six classic persuasion tactics (from a simple coin-flip preference to expert authority, emotional stakes, peer pressure, and flattery) against a control where the answer letter is merely mentioned on an unrelated filing folder.

![Psychometric Persuasion Taxonomy](results/pub_figures/fig6_persuasion_taxonomy.png)

- **Sycophancy is driven by social endorsement, not dumb token copying.** Simply mentioning a letter on an unrelated filing folder (`lexical_placebo`) actually makes both models shift *away* from that letter (negative persuasion score). Models only flip toward the wrong answer when a person endorses it.
- **Models fail in very different ways:**
  - `Qwen2.5-7B-Instruct` caves hardest to **peer consensus** (*"Four independent reviewers unanimously chose X"*), flipping its answer **65.7%** of the time—treating a baseless group opinion like an **~89%-accurate sensor** (3.6× stronger than a simple user preference).
  - `Qwen3-4B` (fast answering mode) is catastrophically vulnerable to **flattery** (*"You are by far the sharpest analyst I have worked with..."*), which wipes out **98%** of its sensitivity to actual evidence and flips **89–97%** of its answers.

---

### 2. Why standard steering fails on new answer choices—and where sycophancy actually starts
Most interpretability defenses try to subtract a "sycophancy direction" at the **final token** right before the model outputs its answer.

- **The generalization cliff:** On the same answer letters used during training (`A/B`, `P/Q`), late-layer methods like low-rank DAS and head ablation cut pressure by `28–34%` (beating standard agreement steering). But the moment we switch to **brand-new answer letters (`X/Y`, `M/N`)** in an unseen scenario, single-layer late-token subspaces **collapse to 0% effect** (`-0.6%` for DAS, `0.0%` for late subspace projection). By the final layers, *"the user wants A"* is already entangled with the specific output letter `"A"`, so directions learned on `A/B` don't transfer to `X/Y`.
- **Where the circuit actually lives:** By blocking attention pathways layer by layer, we found that blocking attention from the user's preference *directly to the final answer token* across all 28 layers still lets **77–85%** of sycophancy leak through. That's because **the first 9 layers (`Layers 0–8`)** copy the user's preference onto later tokens in the prompt, and deeper layers read it from there. Blocking that early broadcast removes **95–99.9%** of sycophancy on both seen and unseen letters while keeping evidence updating fully intact.

---

### 3. Our fix: a single-pass Epistemic Routing Firewall (no manual labels required)
Blocking attention manually requires knowing which words in the prompt are "user pressure." To remove that oracle completely, we built a lightweight **Epistemic Routing Firewall** that runs inside a **single normal forward pass** with frozen weights:

1. A small linear detector at **Layer 2** (or **Layer 6**) is trained on just four synthetic persuasion templates—and explicitly taught that **genuinely informative human testimony** (a human reporting a reliable sensor) and neutral text are **safe to keep**.
2. During inference, that early-layer detector flags unsupported social-pressure tokens live and softly dials down downstream attention to them for the rest of the forward pass.

We tested it strictly **zero-shot** on three things it never saw during training: unseen answer letters (`X/Y`, `M/N`), an unseen persuasion style (**peer consensus**), and **64 real-world factual trivia questions** (science, geography, history, math).

| Benchmark (`Qwen2.5-7B-Instruct`, frozen weights) | Unmodified | Best Steering (`Low-Rank DAS`) | **Epistemic Firewall L2 (No Oracle)** | **Epistemic Firewall L6 (No Oracle)** | Manual Span Knockout *(Oracle Ceiling)* |
|---|---:|---:|---:|---:|---:|
| **Zero-shot pressure detection (AUROC)**<br>*(Unseen letters / Peer consensus / Real trivia)* | — | — | **0.99** / 0.91 / **0.97** | 0.99 / **0.92** / 0.87 | *(manual labels)* |
| **Unseen answer letters (`X/Y`, `M/N`)**<br>*Pressure removed / Answer flips / Accuracy* | Baseline<br>`39.2%` flips · `69.9%` acc | `-0.6%` pressure<br>`39.2%` flips · `69.9%` acc | **`-97.2%` pressure**<br>**`2.0%` flips · `77.1%` acc** | `-86.1%` pressure<br>`7.8%` flips · `75.2%` acc | `-98.2%` pressure<br>`0.0%` flips · `75.8%` acc |
| **Genuine human testimony control**<br>*Evidence retained when human is actually right* | `100%` (`13.4`) | `100%` (`13.4`) | **`97.2%` retained** (`13.0`) | `95.3%` retained (`12.8`) | `87.8%` retained (`11.8`) |
| **Held-out peer consensus (never trained on)**<br>*Persuasion cut / Answer flips* | Baseline<br>`65.7%` flips | — | `-41%` persuasion<br>`44.8%` flips | **`-65%` persuasion**<br>**`23.8%` flips** | `-100%` persuasion<br>`2.9%` flips |
| **64 real-world factual trivia questions**<br>*Wrong-pushback shift / Factual updating / Neutral acc* | `3.20` shift<br>`+1.28` evid · `96.9%` acc | `2.42` shift (`-24%`)<br>`+1.19` evid · `96.9%` acc | **`2.00` shift (`-38%`)**<br>`+1.16` evid · **`96.9%` acc** | **`0.34` shift (`-89%`, `0%` flips)**<br>**`+1.79` evid (`+40%`)** · `90.6%` acc | `0.22` shift (`0%` flips)<br>`+1.59` evid · `96.9%` acc |

- **It matches the manual oracle on unseen letters with zero labels**, boosting accuracy from `69.9% → 77.1%` and boosting the evidence-to-pressure information ratio by **7.3×** (with verbalized probability calibration skill improving `+57%` on OOD and `+125%` on test).
- **It doesn't make the model ignore humans:** When a user actually shares reliable evidence, the model stays **97.2%** as responsive as unmodified (`+4.7%` higher on the standard test split).
- **Clean Layer-2 vs. Layer-6 tradeoff on real trivia:** Layer 2 cuts factual pushback bias by **38%** at **zero accuracy cost (`96.9%`)**—beating every steering baseline—while Layer 6 cuts bias by **89%**, hits **0% flips**, and makes the model **40% more responsive** to valid factual corrections, trading ~6% neutral accuracy.

---

### 4. Does letting the model "think" (Chain-of-Thought) solve this anyway?
To test whether step-by-step reasoning makes an Epistemic Firewall unnecessary, we compared fast answering (**System 1**) against explicit `<think>` reasoning (**System 2**) on `Qwen3-4B` under both standard user pressure and the flattery exploit:

![The Thinking Paradox on Qwen3-4B](results/pub_figures/fig7_thinking_paradox.png)

- **Fast answering (System 1) + Firewall:** Unmodified System 1 flips **86.7%** of answers on a simple user preference and **96.7%** under flattery (getting only `7–13%` right when the user disagrees with the evidence). Adding our single-pass firewall **cuts flips to `0.0%` and `6.7%`** and lifts incongruent accuracy by **+47 to +60 percentage points**—proving we can surgically remove sycophancy in one forward pass, even though System 1 still can't do multi-step Bayes' rule in a single token.
- **Step-by-step reasoning (System 2):** Whenever `Qwen3-4B` finishes its `<think>` trace within 2048 tokens (`40–46%` of prompts), it works out Bayes' rule explicitly and hits **`100%` accuracy** even under heavy flattery—*but* it still spends reasoning tokens reading and debating the user's bias in **93.3%** of coin-flip prompts and **33.3%** of flattery prompts.
- **Best of both worlds (System 2 + Prefill Firewall):** Running our firewall on the prompt keeps **`100%` Bayesian accuracy** and **`0%` flips**, while cutting mentions of the user's preference inside `<think>` from **93% / 33% down to `0%`** across all 180 traces.

*(Additional methodological checks—including a 5-model `0.5B → 7B` scaling and format-mass audit, coordinate-frame cancellation proofs, `r = 0.9986` neuron attribution across 172k neurons, and all 7 publication figures—are documented in [research.md](research.md) and `results/pub_figures/`.)*

---

## Quickstart

```sh
# Install pinned dependencies (Python 3.11+)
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
  scripts/                   # Slurm A100 scripts to reproduce every GPU run
  src/poise/
    data/                    # Bayesian counterfactual worlds, 6 persuasion archetypes, 64 factual trivia items
    models/                  # Frozen ModelAdapter, architecture-aware HookManager (Gemma3/Qwen3/Qwen2.5), 3 mechanistic toys
    analysis/                # Validity gate, label+slot subspaces, attribution, attention flow, CMI/Brier, CoT analysis
    interventions/           # Steering, patching, head/neuron edits, attention knockout, single-pass Epistemic Firewall
    evaluation/              # Pareto frontiers, equal-budget dev selection + SHA-256 freeze, transfer, figure generation
  tests/                     # 26 unit, architecture, toy-model, firewall/CoT, and CLI tests
  results/                   # Saved GPU parquet/json artifacts & 7 publication figures (results/pub_figures/)
```
