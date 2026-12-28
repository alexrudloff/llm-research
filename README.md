# Alex's LLM Research (`llm-research`)

> **Alex's open LLM efficiency research lab:** Hands-on, falsification-first experiments on **running an absurd amount of text intelligence on common hardware** (Apple Silicon Macs, single consumer GPUs, and DGX Sparks) — covering Reasoning-Core Stripping, Attention KV Cartridges, native `1.58-bit` / compressed-KV / self-speculative pretraining, MoE quantization, and Text-JEPA.
>
> Everything here is structured so both AI agents and humans can pick up the full context in minutes. Anyone who wants to reproduce a run, challenge a claim, or grab an open experiment and submit a PR is welcome to jump in.

[![Verify Diagnostics, Models & Experiment Cards](https://github.com/alexrudloff/llm-research/actions/workflows/verify.yml/badge.svg)](https://github.com/alexrudloff/llm-research/actions/workflows/verify.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Docs License: CC BY-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--SA%204.0-lightgrey.svg)](LICENSE-DOCS)

---

## Start Here (For Humans & AI Agents)

1. **Machine-readable index:** [llms.txt](llms.txt)
2. **Operating rules & scientific guardrails:** [AGENTS.md](AGENTS.md)
3. **How to run an experiment & contribute:** [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md)
4. **Experiment queue (completed, active & open experiments):** [experiments/queue.json](experiments/queue.json)
5. **Live verified scoreboard (both wins AND falsified dead ends):** [LEADERBOARD.md](LEADERBOARD.md)
6. **Living research & decision log:** [DECISIONS.md](DECISIONS.md)

---

## What We're Testing & What We've Learned (December 2026)

This repo tracks empirical experiments — recording **both breakthroughs and dead ends honestly** — across three main tracks:

1. **Separating Reasoning From Static Knowledge + External Neural Memory (`EXP-023`+):** Frontier LLMs spend 70%–90% of their weights memorizing static trivia instead of reasoning. Our active frontier is **carving pretrained open weights down into compact Reasoning Cores** (via Contrastive MLP / MoE REAP expert stripping, keeping Attention `100%` intact) paired with **swappable SSD/RAM external memory** (**Teacher-Baked & RoPE-Composable INT4 Attention KV Cartridges** and `Engram`/PLE lookup tables).
2. **Honest Falsifications of Bolt-On JEPA (`EXP-021`, `EXP-022`):**
   - **Pretrained MoE `1.58-bit` PTQ (`EXP-021`):** Layerwise low-rank JEPA critics starved non-projected residual dimensions (`35.60 PPL` vs pure non-JEPA Hadamard + MSE + Router-KL **`18.95 PPL`** on `OLMoE-1B-7B`).
   - **Plug-in `LR-JEPA` math planner (`EXP-022`):** Beat matched Non-JEPA PRMs on *every offline metric*, yet **lost live online** on `GSM8K` (`44%` vs `51%` Direct PRM / `52%` Majority Vote) and `MATH-500` (`31.7%` vs `33.3%` 1× Greedy) — reproducing the `jsmy-CTH` gap between offline latent predictability and online decision value.
3. **From-Scratch Text-JEPA & Native `1.58-Bit` Triple-Crown Pretraining (`EXP-000`–`EXP-019`):** Where Text-JEPA *did* genuinely win — Multi-Timescale Cross-Depth InfoNCE + pre-`RMSNorm` `SACReg` delivered `1.4×–1.7×` early token efficiency, `27×` cleaner `SIGReg`, and made **native `1.58-bit` ternary weights + `14×` smaller MLA/SW KV + `2.2×–2.5×` lossless `JEPA-MTP` speculative decode** beat `W4A4` AR by `-117.7 PPL` at `0.9865×` train FLOPs.

---

## Headline Verified Findings in `results/`

### Track A — Separating Reasoning From Knowledge, Elastic Modular MoE & Attention KV Cartridges (`EXP-023`+)
* **BREAKTHROUGH — End-to-End 5-Layer Unified Elastic Prototype at `4.94 GB` (`12.36×` vs BF16): `50.9 ms` (`44.7 ms` Warm) 2-Bit Hadamard NVMe Delta-Swap + `91.7% / 83.3%` INT4 Cartridges + `0.9975–1.0000` Ghost Router (`EXP-033`, `Qwen3-30B-A3B`, MLX Metal):**
  - **Live `2-Bit` Hadamard NVMe Swap:** Pinning `12` universal/outlier 4-bit experts (`1.53 GB`) and hot-swapping `36`-expert `2-bit (g=64)` Hadamard delta packs (`2.55 GB`) across Math/Code/Facts/Prose averaged **`50.9 ms` (`44.7–45.8 ms` steady-state, `32%` faster than `EXP-028`'s `74.5 ms`!)**.
  - **INT4 Memory Cartridges on `4.94 GB` (`12.36×`) Mixed-Precision Core:** Snapping a `35.39 MB` Teacher-Baked INT4 Cartridge (`282.4 ms` bake) onto the `4.94 GB` `12@4b + 36@2b` Hadamard core rescued Private Dossier Direct Recall **`0.0% → 91.7%` (`22/24`)** and Unseen 2-Hop Private Math **`4.2% → 83.3%` (`20/24`)** — beating `EXP-024`'s `4.94 GB` `32@4-bit` core (`87.5% / 79.2%`)!
  - **Ghost Router at `12.36×` Compression:** Retained **`0.9975–1.0000` AUROC** on `rust_qa`, `chemistry`, and `history` on the `4.94 GB` core (honest nuance confirmed: sibling-language code prompts `py_vs_rust_code` share algorithmic experts and pair cleanly with an explicit language-tag check).
* **MIXED — Cross-Model `Qwen4 → Qwen3` Teacher-to-Module Distillation (`+10 pp` GSM8K / `+10 pp` MATH-500 on `4.94 GB`), `HOPE` 2nd-Order Coding Gains (`+7.5` to `+10 pp`), & Unanchored `GEMQ` Falsification (`EXP-032`, MLX Metal):**
  - **Cross-Model Distillation (`Qwen4-35B` → Frozen `Qwen3-30B` Spine):** `105` exact-verified `Qwen4` CoT traces upgraded ONLY `16` non-spine `Qwen3` Math delta experts (`4.94 GB` `spec32`) from **`80% → 90%` GSM8K (`+25 pp` over textbook SFT!)** and **`20% → 30%` MATH-500** (`4.6` epochs on `105` traces overfit `spec48` → use `>=500–2,000` traces at `1–2` epochs).
  - **`HOPE` 2nd-Order Co-Activation Pruning:** Monotonically lifted executable Python `Code-40` at both sizes (`+7.5 pp` `@32/128`: `67.5% → 75.0%`; `+10.0 pp` `@48/128`: `77.5% → 87.5%`), while confirming conditional-mean REAP (dividing by activation count) is essential for rare Math experts.
  - **Unanchored `GEMQ` Falsified:** Rewriting `4.7M` router gates at `lr=5e-4` on `40` short calibration texts without a drift anchor catastrophically overfit (`92.5% → 2.5%` GSM8K, `87.5% → 5.0%` Code-40) — keep original 8-bit routers untouched unless anchored on large corpora.
* **BREAKTHROUGH — Frozen-Spine Upgradeable Expert Modules: `92.1%–98.4%` of Full-Spine LoRA Lean-4 Gain With `0.0%` Simultaneous Python Forgetting (vs `-90.0 pp` Standard LoRA Wipeout!) (`EXP-031` + `EXP-031B`, `Qwen3-30B-A3B`, Real `WaltonFuture/Riemann-8K-SFT` & `MATH-500`, MLX Metal):**
  - **Catastrophic Forgetting Solved (`Riemann-8K` Lean 4, `240` train / `60` held-out test on `6.98 GB` Coding Core):** Standard Full-Spine LoRA (`169.1M` params, Attn + all 48 experts) dropped Lean PPL `4.71 → 1.73` (`0.5456` NLL), **but completely wiped out executable Python `Code-40` (`90.0% → 0.0%`, `-90.0 pp`!)**.
  - **Mode A (100% Frozen Spine/Attn/Gate/Top-16, `0.0` verified mutation; ONLY `32` delta experts trained):** Captured **`98.4%`** of Full-Spine LoRA's Lean NLL drop (**`0.5615` NLL / `1.753` PPL**, ROUGE-L `50.2%` vs `50.8%`) at both pre-fuse (`+0.62 GB` overlay) and `8-bit` fuse while keeping **`90.0%` Python `Code-40` (`0.0%` forgetting even in-place!)**.
  - **Mode B Anchored (ALL `48` existing experts FROZEN + snap on `+8` Lean expansion experts & router rows + 16-prompt off-domain anchor = `52.7M` params, `3.2×` fewer!):** Captured **`92.1%`** of Full-Spine LoRA's Lean NLL drop (**`0.6248` NLL / `1.868` PPL** fused `8-bit` [`+1.93 GB`]; `0.6271` NLL / `59.8%` Tactic F1 pre-fuse [`+1.23 GB`]), slashed off-domain routing **`12×`** vs unanchored Mode B (`10.34% → 0.89%`, **`5.77×` selectivity**), and delivered **ZERO simultaneous forgetting (`90.0%–92.5%` Python `Code-40`, `97.5%` GSM8K pre-fuse!)**.
  - **Major Quantized-MoE Trap Caught (`EXP-031B`):** Naive `4-bit` PTQ re-quantization fuse rounds small-magnitude fine-tuning deltas back onto the coarse 4-bit grid (`0.5615 → 1.0638` NLL), losing `50%` of Mode A's gain — completely eliminated (`0.0000` loss) by shipping **`8-bit` fused expansion experts** or **compact unfused `LoRASwitchLinear` overlays**.
  - **Competition Math (`Hendrycks MATH` → `MATH-500`):** Mode A on `spec48_math` beat both untouched base & Full-Spine LoRA (`MATH-500 47.5% → 52.5%`, `GSM8K 90.0%` vs Full-LoRA `77.5%`).
* **BREAKTHROUGH — Protected-Outlier Hadamard Synergy Law (`EXP-030`, 18 Iso-GB Arms, `Qwen3-30B-A3B` `61.1 GB` BF16 → `4.94–6.98 GB` = `8.75×–12.36×` Compression, MLX Metal):**
  - **Anatomical Root Cause:** Per-layer REAP profiling uncovered extreme massive-activation outlier experts (`L02` top-1 = `97.0%` of layer REAP norm, `L01 = 62.1%`, `L03 = 71.6%`, `L47 = 22.9%`). Naive uniform `2-bit + Hadamard` (`H_2048` + `H_768`) collapsed catastrophically (`Code-40 85% → 5.0%` @128 exp; `70% → 7.5%` @48 exp) by smearing `100×` spikes across all 2-bit groups.
  - **3-for-3 Iso-GB Sweep When Top `12–16` REAP Experts Are Locked in `4-bit`:** Shielding the hot/outlier experts flipped Hadamard from `-80 pp` destructive to **`+7.5` to `+12.5 pp` constructive** across every tier:
    - **`6.98 GB` (`8.75×` vs BF16):** `16@4b + 48@2b(g32) + Hadamard` hit **`97.5%` (`39/40`) Code-40 (`93.3%` Hard15, `+10 pp` vs plain mix, BEATING untouched `17.18 GB` `95.0%`!)**, **`95.0%` GSM8K**, and **`92.5%` Facts-120**.
    - **`6.07 GB` (`10.05×` vs BF16):** `16@4b + 32@3b(g64) + Hadamard` hit **`95.0%` GSM8K, `90.0%` Code-40, `86.7%` Facts, `75.2` Prose PPL**.
    - **`5.62 GB` (`10.86×` vs BF16):** Single-tier `48@3b(g64) + Hadamard` hit **`92.5%` GSM8K, `42.5%` MATH-500 (`+12.5 pp` vs plain `3b`), `92.5%` Code-40 (`+7.5 pp` vs plain `3b`)** at `377 tok/s`.
    - **`4.94 GB` (`12.36×` vs BF16 — `8 GB` laptop tier!):** `12@4b + 36@2b(g64) + Hadamard` hit **`92.5%` GSM8K, `42.5%` MATH-500 (`+22.5 pp` vs iso-GB `32@4b` `20.0%`!), and `87.5%` Code-40 (`80.0%` Hard15, `+17.5 pp` vs `32@4b` & plain `2b`!)**.
  - *(Honest `AdapMoE` nuance: frequency-allocated non-uniform layer budgets improved Facts `+2.5` to `+5.8 pp` & Prose PPL at both `6.98` & `4.94 GB`, but hurt rare-expert symbolic reasoning `-10 pp` MATH-500 — keep uniform layer counts for Math/Code packs!)*
* **BREAKTHROUGH — Strict Same-Format Ghost-Router Cloud-Escalation Sensor (`0.960–0.992` AUROC vs `0.577–0.785` Entropy) + Self-Growing `+1.52 GB` Delta Packs (`EXP-029`, `Qwen3-30B` & `Qwen4-35B`, MLX Metal):**
  - **Zero Prompt-Template Leakage (`6` identical-format domains: `python`, `rust`, `math`, `history`, `chemistry`, `spanish`):** Prefill-only Ghost Router `OOC-Mass` hit **`0.960–0.965` AUROC** on `Qwen3-30B` (`13.4 MB` router, vs `0.577` First-Token Entropy!) and **`0.988–0.992` AUROC** on `Qwen4-35B` (`41.9 MB` router, vs `0.766–0.785` Entropy!), scoring **`1.0000`** on *History ↔ Organic Chemistry*, *History → Spanish*, and *Python → Math* on BOTH architectures.
  - **Near-Oracle Live Cloud-to-Local Escalation + Week-2 Self-Growing Delta Pack:** On a `7.07 GB` Week-1 `Python+Math` developer core carved from a `48 KB` REAP heatmap, Ghost Router hit **`1.0000` OOD AUROC** and **`0.9248` live mistake-detection AUROC** (tracking within `0–3.3 pp` of Oracle, `+9.2 pp` over Entropy, `+17.5 pp` over Random, zero false-positive escalations!). Splicing a Week-2 **`+1.52 GB` Rust Delta Pack** (`+12` experts/layer) jumped **Rust `15% → 85%` (`+70 pp`)**, lifted **Python `80% → 95%`** & **Math `90% → 100%`** (matching untouched `17.2 GB` Cloud!), and halved Rust `OOC-Mass` (`47.3% → 22.3%`). *(Honest edge case caught: identical English algorithm prompts differing only in target language `python_pack_vs_rust_code` need a **Prefill + First-16-Token Decode `OOC-Mass` Watchdog**.)*
* **BREAKTHROUGH — 5-Domain Modular MoE Skill-Atlas, `74.5 ms` Live NVMe Delta-Swap, & `0.992–1.000` Ghost-Router Cloud-Escalation Sensor (`EXP-028`, `Qwen3-30B-A3B` 128-exp & `Qwen4-35B-A3B` 256-exp, MLX Metal, zero retraining):**
  - **5-Way Venn Invariant:** Across BOTH 128-expert Qwen 3 and 256-expert Qwen 4, only **`15.2%–16.9%`** of top-25% experts are universal across all 5 domains (`math`, `code`, `tool_use`, `world_facts`, `prose`), with an identical **`58.4%`** 5-domain union on both models and sharpest split in middle reasoning layers (`12.1%–12.5%` universal).
  - **Single-Task Specialist Packs Crush Unified Cores (`5×5` Diagonal Brain Atlas `5/5` Sweep):** On `Qwen3-30B` `@48/128 (7.1 GB, -59%)`, `Spec-code` hit **`90.0%`** (`Core25 = 100%`) vs `Unified 67.5%` (`+22.5 pp`), `Spec-facts` **`89.2%`** vs `59.2%` (`+30.0 pp`), `Spec-prose` **`72.2` vs `147.0` PPL**; `@32/128 (5.0 GB)`, `Spec-code` hit **`65.0%`** vs `Unified 5.0%` and **`0.0%` on all 4 other packs**! On `Qwen4-35B` `@64/256 (11.7 GB RAM, -69%)`, Specialist Packs shattered `EXP-027`'s multi-task cliff: `Spec-math` **`87.5%`** GSM8K vs `Unified 45.0%` (`+42.5 pp`), **`Spec-facts 78.3%`** (`+29.1 pp` vs Unified & **`+15.0 pp` HIGHER than untouched 38 GB Qwen 4 `63.3%`**!), `Spec-prose` **`41.8` vs `112.7` PPL** (`34.2` vs untouched `33.7` at `96/256 = 16.1 GB`). *(Honest floor: hardest `MATH-500`/`Hard15` Python still need `~37.5%` experts or dual-pack union.)*
  - **Zero-Shot Dual-Pack Union + `74.5 ms` Real NVMe Delta-Swap:** `Math-32 ∪ Code-32` (`49.1/128 = 7.21 GB`) hit **`92.5%` GSM8K / `52.5%` MATH-500 (`+35 pp` synergy!) / `85.0%` Code-40** (`420.7 tok/s`). Pinning the `3.09 GB` shared spine in Metal RAM and streaming `1.55–1.98 GB` delta packs from SSD hot-swapped across all 5 domains in **`74.5 ms` average** (`5/5` argmax parity).
  - **Zero-Training `13.37 MB` Ghost Router Cloud-Escalation Sensor:** Retaining the full unpruned `13.37 MB` router on a strictly local carved forward pass detected out-of-domain prompts via prefill-only Out-of-Core probability mass (`OOC-Mass`) at **`AUROC = 1.0000` (`5/5` packs `@32/128`)** and **`0.9919` (`@48/128`)** — enabling automatic local-to-cloud escalation and incremental `~1.7 GB` Delta Pack downloads (`EXP-029` queued for strict same-format shift verification).
* **BREAKTHROUGH / MIXED — First Dissection of Qwen 4 (`Qwen4-35B-A3B`, `62.05 GB`): `50%` REAP Carving Beats Untouched Qwen 4 at Half RAM (`20.99 GB`) + `100%/100%` Hybrid DeltaNet/QSA INT4 Cartridges + Exact `23 GB` PLE Decomposition (`EXP-027`, MLX Metal, zero retraining):**
  - **Anatomy (`62.05 GB`):** `93.8%` of weights live in two banks — **`23.06 GB` (`37.2%`)** in the single Layer-1 `20.5B` PLE n-gram table and **`35.12 GB` (`56.6%`)** in `256` routed MoE experts, leaving only **`2.92 GB` (`4.7%`)** for the entire text DeltaNet + QSA + Hyper-Connection + Shared Expert spine.
  - **50% REAP Carving (`128/256` experts, `-18.05 GB` disk, `20.99 GB` active RAM w/ `mmap` PLE vs `38.10 GB` untouched, `0.000000` reload logit diff, `2.0s` load):** **`ple_on_reap_reasoning_128` BEAT untouched `62 GB` Qwen 4 on `GSM8K` (`92.5%` vs `90.0%`) and `MATH-500` (`67.5%` vs `60.0%`, `+10 pp` over untouched `Qwen3-30B-A3B` `57.5%`)** while keeping `92%` Exec Python, `100%` Tool JSON, and `100%` Copy/MQAR (Facts `63.3% → 42.5%`), vs `ple_on_reap_trivia_128` at the exact same size (`Facts 60.0%`, `MATH-500 5.0%`, `Code 0%`, `Tool 0%` = `92–100 pp` double dissociation!).
  - **Decomposing the `23.06 GB` PLE Table:** Pure `PLE=0` collapsed `Code` (`92% → 0%`) and `MATH-500` (`60% → 12.5%`), yet replacing all `23.06 GB` with **one `16 KB` constant mean vector (`1.44M×` smaller!)** jumped `Code 0% → 72%` and `MATH-500 12.5% → 50%`, and a **`4.23 MB` closed-form Rank-128 Ridge surrogate (`5,456×` smaller, `R²=0.23`)** pushed `MATH-500` to `55%` and restored `MQAR` to `100%` — isolating DC bias + linear projection vs the remaining non-linear n-gram lookup (`+20 pp` Code / `+25 pp` GSM8K) and proving disk-`mmap` PLE + REAP beats full PLE deletion.
  - **First Hybrid Gated-DeltaNet + QSA INT4 Cartridges (`43.2 MB` = `10.28 MB` INT4 QSA [10L, `3.5×` smaller/tok than Qwen 3] + `32.93 MB` fixed `O(1)` BF16 DeltaNet states [30L], baked in `396 ms`):** Hit **`100.0%` (`80/80`) World Almanac** and **`100.0%` Direct / `100.0%` Unseen 2-Hop Private Math (`24/24`)** zero-shot on BOTH `ple_on_reap_128` (`20.99 GB` RAM) and `ple_mean16kb_reap_128` (`20.5 GB` total), and rescued `64/256` (`11.7 GB` RAM) from `36.2% → 97.5%` Almanac!
* **BREAKTHROUGH — 30.5B 128-Expert MoE Reasoning-Core Stripping (`17.18 GB → 9.02 GB / ~5 GB`) + Cross-Core Teacher-Baked INT4 KV Cartridges (`EXP-024`, `Qwen3-30B-A3B-Instruct-2507-4bit`, MLX Metal, zero retraining):**
  - **50% Experts Physically Deleted (`17.18 → 9.02 GB`, `0.000000` max logit diff, `309.4 tok/s`):** `reap_trivia` kept `90.8%` world facts while destroying `MATH-500` (`53.3% → 3.3%`); exact **`reap_reasoning`** preserved **`100%` of full 30.5B `GSM8K` (`92.5%`)**, **`87.5%` of `MATH-500` (`46.7%`)**, and **`100%` Copy/MQAR** (while `freq_reasoning` wiped `98.2%` of facts down to `1.7%` and still hit `95.0%` GSM8K).
  - **75% Experts Deleted (`32/128`, `~5.0 GB`):** Exact **`reap_reasoning` still held `87.5%` GSM8K (`94.6%` of 30.5B!) and `100%` Copy/MQAR** despite wiping `99.1%` of world facts (`0.8%` bare) — while naive `freq_reasoning` collapsed to `7.5%`.
  - **Attention KV Cartridges & Teacher-Baked Cartridge Portability:** Native INT4 Cartridges (`35–42 MB`) rescued **`100.0%` (`80/80`)** of forgotten facts on the `9.02 GB` core and hit **`100%` Direct / `91.7%` unseen 2-hop private math**. A single **Teacher-Baked INT4 Cartridge** (prefilled *once* by the full 30.5B teacher, zero re-prefill) snapped straight into the `9.02 GB` core (**`95.8%` Direct / `91.7%` 2-hop math**) and into the **`~5.0 GB` (`75%`) core (`87.5%` Direct / `79.2%` 2-hop math — `+33.4 pp` better than the 75% core's own native KV Cartridge!)**. *(Honest failure logged: quick `150`-step `128`-slot trained Cartridge overfitted `72` static templates → `0%` reversed/2-hop.)*
* **MIXED — Composable 3-Cartridge Memory (`Naive Parallel Concat` Beats `RoPE Shift`) + Diverse `256`-Slot Self-Study Falsification (`EXP-026`, `Qwen3-30B-A3B`, MLX Metal):** Composing 3 independent domain INT4 Cartridges (`4,014` tok, `111 MB` INT4) in `20–38 ms` with zero forward passes kept `80%–93%` C1 facts and `75%–88%` C2/C3 direct recall on the `9.02 GB` core, with **Naive Parallel Concat (`0..L` native RoPE)** crushing **Exact RoPE Shift** on Cross-Cartridge 2-Hop Math (`37.5%` vs `12.5%` Teacher-baked = `3×` higher!), though loading 3 dense 4K-token registries at once diluted 2-hop math vs. routed single `1.2K`-token Cartridges (`91.7% → 50%`). Fixing RoPE init, freezing attention sinks, and training a `256`-slot (`7.08 MB`) Cartridge on `216` diverse bidirectional QAs for `300` steps STILL failed (`4.2%` Direct / `0.0%` 2-Hop vs `16.7%` untrained truncation and `95.8% / 91.7%` zero-training Teacher INT4) — locking in **routed zero-training Teacher-Baked INT4 Cartridges** as the clear winner for exact facts & numbers.
* **REASONING-VS-KNOWLEDGE DOUBLE DISSOCIATION + PLATO'S KEY AUDIT (`EXP-023`, `Qwen2.5-1.5B-Instruct`, zero retraining):** Physically pruning `20%` of MLP neurons (Attention `100%` intact) produced a clean double dissociation: `trivia_cal` kept **`71.7%` world facts** while destroying math (`GSM8K 38.3% → 1.7%`), whereas **`contrastive_strip`** (`I_reason / (I_trivia + ε)^0.35`) **wiped out 87% of world trivia (`76.7% → 10.0%`)** while keeping **`91.3%` of GSM8K (`35.0%`)** and **`100%` ExactCopy/MQAR** (`100%` Copy/MQAR held even at `50%` MLP pruned). Full-rank (`N_cal=2605`) **Plato's Key** reproduced **`65.0%` entity swap at `L04`** (`50.0%` in `256-D` = `512 B/fact` at `L12`) on untouched `0%`, yet **falsified as a fact bank for stripped cores (`0%–3.7%` rescue)** because Plato's Key injects entity *keys* (`"France"`), not deleted MLP *values* (`"Paris"`).

### Track B — Honest Falsifications (`EXP-021`, `EXP-022`)
* **FALSIFIED — Plug-In `LR-JEPA` World-Model Planner Wins Offline Yet Loses Live Online (`EXP-022`, `Qwen2.5-1.5B-Instruct`, `GSM8K` + OOD `MATH-500`):** `2.8M`-param `LR-JEPA` (`dyn_cos=0.8183`, `SIGReg`, 2-step latent imagination) beat both `2.1M`-param Non-JEPA Direct PRMs on every offline metric (`0.0659` vs `0.0730` MSE, `83.7%` vs `81.8%`), yet lost online on `GSM8K` (`44%` full / `42%` prefix vs `51%` Direct Full PRM & `52%` Majority Vote) and trailed `1×` Greedy (`33.3%`) on OOD `MATH-500` (`31.7%` / `21.7%`).
* **FALSIFIED — Layerwise JEPA Fails for Pretrained `1.58-Bit` MoE Compression (`EXP-021`, `OLMoE-1B-7B` 6.9B 64-expert MoE, `13.2 → 2.2 GB` `TQ1_0`):** At identical `1.58-bit` `TQ1_0` byte size (`1,296 MB` MoE experts, `0.0` unpack error), steering ternary recovery through a frozen Cross-Depth JEPA critic (**`35.60 PPL`**, `LAMBADA 15.6%`, `MQAR 47.5%`) lost to pure non-JEPA Hadamard + full-space MSE + next-layer MoE Router-KL (**`18.95 PPL`**, `3.8×` lower L15 MSE; vs `7,433` RTN PTQ, `38.90` Hadamard PTQ, `10.35` BF16 ceiling).

### Track C — From-Scratch Text-JEPA & Native `1.58-Bit` Triple-Crown Pretraining (`EXP-000`–`EXP-019`)
* **50M-Token 135M Triple-Crown Showdown (`EXP-019`, `45.67 PFLOPs`, `seq_len=512`, identical `lr=8e-4`):** `0.9865×` *cheaper* train FLOPs/step than AR, **`10.4×` smaller `1.58-bit` backbone** (`19.51` vs `202.5 MB`), **`13.8×` smaller KV@4K** (`6.52` vs `90.0 MB` / `14.8×` @32K), **`2.50 tok/call` (`2.02×–2.17×` lossless decode)**, `0` alerts. Beat full-KV 16-bit BF16 `SmolLM2-135M` AR on 5-task EleutherAI bench (`37.32%` vs `36.92%` BF16 AR / `36.56%` `W4A4` AR) and crushed `W4A4` AR (`225.3 PPL`) by **`-117.7 PPL`** natively (`107.6 PPL`) and **`-72.1 PPL`** at `W1.58A4` (`153.2 PPL`, `27.4×` cleaner `SIGReg`). Honest tradeoffs: `+0.096 NLL` raw PPL gap vs 16-bit BF16 AR (`97.7 PPL`) and verbatim `Exact Copy` regression (`42.5%` vs `97.5%`).
* **135M & 30M Triple-Crown + Native `1.58-Bit` `JEPA-BitNet` (`EXP-013`–`EXP-018`):** Multi-timescale Cross-Depth Pyramid JEPA + all-layer pre-`RMSNorm` `SACReg` swept `5/5` checkpoints at 135M (`EXP-018`: `-75.7 PPL` vs matched-LR BF16 AR, `1.67×` early token efficiency; `EXP-015`: `-49.4 PPL` vs 1.58-bit AR, `10.0×` packed backbone with `<0.0004` NLL unpack parity).
* **Cross-Depth InfoNCE JEPA + Official `SmolLM2-135M` Retrofit (`EXP-001`, `EXP-005`, `EXP-006`, `EXP-009a/b/c`)** and **$K=4$ `LosslessChunkAE` / `HC-JEPA` (`EXP-000a`, `EXP-002`)**: `99.85%` BF16 / `99.84%` INT4 chunk reconstruction; `EXP-009b` broke `SmolLM2-135M`'s shipped `99.2%` outlier cone down to `5.5%` and lifted `MQAR +15 pp`, `Entity +10 pp`, `Flip-Flop +10 pp`.

---

## Repository Map

| Path | Contents |
| :--- | :--- |
| [AGENTS.md](AGENTS.md) | Operating rules, scientific guardrails, and reading order for agents & humans. |
| [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md) | Experiment & PR workflow if you (or an agent) want to run an experiment and contribute. |
| [LEADERBOARD.md](LEADERBOARD.md) | Auto-generated scoreboard of all verified positive, mixed, and falsified runs. |
| [DECISIONS.md](DECISIONS.md) | Living research & decision log capturing insights, pivots, and empirical findings. |
| [experiments/queue.json](experiments/queue.json) | Structured experiment queue (completed, active, deferred & open work units). |
| [experiments/validate_and_aggregate.py](experiments/validate_and_aggregate.py) | CI validator enforcing metric hygiene + compute accounting and regenerating `LEADERBOARD.md`. |
| [results/](results/) | Verified lightweight JSON result cards from all completed experiments. |
| [research/](research/) | Literature dossiers & engineering playbooks (`01`–`10`). |
| [evals/](evals/) | Tier-0 geometry diagnostics (`diagnostics.py`), Synthetic Truth Bench (`synthetic_probes.py`), and 6-task EleutherAI runner (`downstream_bench.py`). |
| [jepa_lm/](jepa_lm/) | Portable PyTorch (CUDA/MPS/CPU) & Apple Silicon MLX implementations for all experiments (`EXP-000`–`EXP-033`). |

---

## Quickstart

```bash
git clone https://github.com/alexrudloff/llm-research.git
cd llm-research
pip install -e ".[torch,dev]"  # or add `mlx` on Apple Silicon

# 1. Verify all 81 unit tests & result cards
pytest -q
python experiments/validate_and_aggregate.py --check

# 2. Fast offline 7-variant IsoFLOP smoke bake-off (~25s on CPU)
python -m jepa_lm.train_bakeoff --preset tiny --steps 80 --batch-size 16 --seq-len 128

# 3. Explore results/ or run any open experiment from experiments/queue.json!
```

---

## License (Reciprocal / Share-Alike)

* **Code (`jepa_lm/`, `evals/`, `experiments/`, scripts):** Licensed under the **GNU Affero General Public License v3.0 ([LICENSE](LICENSE))** — if you modify and distribute this code *or* run a modified version as a network/API service, you must release your source modifications under AGPL-3.0 too.
* **Research Dossiers, Experiment Cards & Documentation (`research/`, `results/`, `DECISIONS.md`, `LEADERBOARD.md`):** Licensed under **Creative Commons Attribution-ShareAlike 4.0 International ([LICENSE-DOCS](LICENSE-DOCS))** — derivative works and adaptations must attribute this repository and be shared under the same ShareAlike terms.
