# 10 — Elastic Modular MoE, Dynamic Offloading, Mixed-Precision Quantization & Security (2025–2026 Landscape)

> **Purpose:** Map what the 2025–2026 academic literature and open-source runtime ecosystem have already solved for running frontier Mixture-of-Experts (MoE) models on personal hardware (`16–32 GB` laptops), identify critical traps (especially privacy/security), pinpoint what appears genuinely novel in our `EXP-024`–`EXP-029` stack, and extract concrete algorithmic ideas to test in `EXP-030+`.

---

## 1. Landscape Overview: Four Converging Tracks

Running a `200B–671B` MoE model on a consumer laptop collides with two walls: **RAM capacity** (all inactive experts must sit somewhere) and **memory bandwidth** (every token reads active weights). Current research and products attack this from four angles:

| Track | Key Works / Systems | Core Mechanism | What It Solves | What It Leaves Open |
| :--- | :--- | :--- | :--- | :--- |
| **A. Domain & Higher-Order Expert Pruning** | **REAP** (`arXiv:2510.13999`, ICLR 2026), **HOPE** (Amazon/awslabs, 2026), **EASY-EP** (`arXiv:2504.06792`), **C-PRUNE** (AAAI 2026), **DSMoE** (`arXiv:2604.05267`), **UMoE** (`arXiv:2607.11444`) | Permanently delete low-saliency or domain-unused experts instead of merging them; HOPE adds 2nd-order pairwise interaction terms. | Cuts total RAM by `2×–3×` with zero decode-speed penalty (often *faster* due to cache locality) and no fine-tuning. | Static single-model cuts lose out-of-domain skills; does not specify how a local client dynamically recovers when user tasks drift. |
| **B. Tiered Laptop Offloading & Smart Caching** | **MoE-Infinity** (`arXiv:2401.14361`), **AdapMoE** (`arXiv:2408.10284`), **HOBBIT** (`arXiv:2411.01433`), **`llama.cpp` / `ik_llama.cpp`**, **`ktransformers`** | Keep attention/KV/hot experts in VRAM; stream cold experts from CPU RAM or NVMe SSD; HOBBIT loads cold cache-miss experts at lower bitwidth (`2–3 bit`). | Lets a `671B` model *boot* on a single GPU + large DDR5 RAM or NVMe SSD. | Still requires storing all `100–400 GB` locally; CPU/SSD bandwidth bottleneck caps decode at `2–10 tok/s` and risks OS swap thrashing on `16–32 GB` laptops. |
| **C. Mixed-Precision Ultra-Low-Bit MoE Quantization** | **MxMoE** (ICML 2025), **MoPEQ** (ICCV 2025), **GEMQ** (ICML 2026), **EAC-MoE** (`arXiv:2508.01625`, ACL), **Unsloth Dynamic Quants (`UD-Q2/Q3/Q4_K_XL`)** | Allocate heterogeneous `2/3/4-bit` widths per expert or per linear block (`gate/up/down`), pair with orthogonal Hadamard rotations (QuaRot/SpinQuant/MxMoE) and optional router recalibration (GEMQ). | Pushes full-model average precision down to `2.25–3.25 bits/param` while preserving reasoning far better than uniform 2-bit PTQ. | Almost always evaluated on *unpruned* MoEs; stacking mixed-precision `2/3/4-bit` + Hadamard onto *already-carved Single-Task Specialist Packs* (`EXP-030`) is largely unexplored. |
| **D. Privacy & Routing Side Channels** | **Nuriyev & Kulp** (*"Expert Selections In MoE Models Reveal (Almost) As Much As Text"*, ICLR/OpenReview), **Yona et al.** (*"Stealing User Prompts from Mixture-of-Experts Models"*, ICLR/OpenReview) | Sequence decoders invert per-token top-$k$ expert ID traces back to raw prompt text (`>90%` token recovery on benchmarks); batch token-dropping leaks peer prompts. | Exposes a severe hidden security hazard in distributed/cloud-assisted MoE telemetry and per-token expert fetching. | Forces any elastic cloud-to-local product to aggregate locally and never emit per-token expert traces over the network. |

---

## 2. Deep Dive: Specific Papers & Systems Worth Knowing

### 2.1 Pruning Beyond 1st-Order Saliency: REAP → HOPE & EAC-MoE
* **REAP (`arXiv:2510.13999`, ICLR 2026):** Established that *expert pruning* beats *expert merging* on generative tasks because merging destroys input-dependent router modulation. Our `EXP-024`–`EXP-028` verified REAP across both `Qwen3-30B-A3B` (128 experts) and `Qwen4-35B-A3B` (256 experts).
* **HOPE (*Higher-Order Pruning of Experts*, Amazon/awslabs, 2026):** Directly extends 1st-order REAP by modeling **2nd-order pairwise cooperative interactions** between experts that co-activate on the same tokens. First-order scoring treats every expert as additive and independent; when two experts cooperatively cancel or compose features, deleting one breaks the other.
  * *Connection to our findings:* This directly explains our `EXP-028` **super-additive synergy** where `Math-32 ∪ Code-32` (`49.1/128` experts) jumped **`+35 pp` on `MATH-500`** (`17.5% → 52.5%`), beating even `Spec-Math-48` (`45.0%`)! Hard symbolic reasoning relies on *cooperative expert pairs* across algorithmic and algebraic sub-circuits.
* **EASY-EP (`arXiv:2504.06792`), C-PRUNE (AAAI 2026), DSMoE (`arXiv:2604.05267`), UMoE (`arXiv:2607.11444`):** Confirm across `3.8B` to `671B` MoEs (including DeepSeek-R1) that domain-specialized expert subsets emerge naturally and can be localized with few-shot domain calibration.

### 2.2 Laptop Offloading & Dynamic Caching: MoE-Infinity, AdapMoE, HOBBIT & Runtimes
* **HOBBIT (`arXiv:2411.01433`, built on `llama.cpp`):** The single most relevant systems idea for our elastic laptop architecture. On an expert cache miss, HOBBIT dynamically loads a **low-precision (`2-bit` / `3-bit`) copy** of cold experts while keeping hot experts in higher precision (`4-bit` / `8-bit`), paired with layer-level prefetching and sequence-level caching.
  * *Why we should steal this immediately:* Even *inside* a RAM-resident Specialist Pack (zero offloading!), keeping the top-16 hot/universal experts at `4-bit` and the remaining `32–48` warm specialist experts at Hadamard-rotated `2-bit` lets us pack **`64/128` experts into the exact RAM footprint of `48/128` 4-bit** (`~6.3–7.0 GB`), or **`48/128` experts into `~5.0–5.6 GB`**!
* **AdapMoE (`arXiv:2408.10284`):** Showed uniform per-layer budgets leave substantial accuracy on the table because layers differ sharply in routing entropy and sensitivity.
  * *Connection to our findings:* In `EXP-028`, we independently saw the exact same structural asymmetry — middle reasoning layers (`L12–L36`) had only `12.1–12.5%` universal overlap while early/late layers had `~20%`! Non-uniform per-layer expert allocation (matching global REAP energy rather than fixed `K` per layer) is a direct free upgrade to test.
* **MoE-Infinity (`arXiv:2401.14361`):** Exploits strong `B=1` single-user temporal locality on personal computers via sparsity-aware trace caching.
* **Production Runtimes (`llama.cpp`, `ik_llama.cpp`, `ktransformers`, `antirez/ds4`, `oMLX`, `Unsloth UD`):**
  * `llama.cpp` / `ik_llama.cpp` (`-ot`, `--cpu-moe`, `mmap`) and `ktransformers` (GPU attention + CPU/AMX experts) prove heterogeneous offloading works on `128–512 GB` workstations, but hit a harsh DDR5/SSD bandwidth wall (`2–10 tok/s`) and OS swap thrashing on `16–32 GB` laptops.
  * **`antirez/ds4` (DwarfStar 4, [`github.com/antirez/ds4`](https://github.com/antirez/ds4)):** Purpose-built C/Metal/CUDA engine targeting `DeepSeek-V4 / V4.1 Flash`, `GLM-5.3`, and `Qwen4` via extreme asymmetric quantization (`Q8_0`/`F16` attention, shared experts & output head; `2-bit` `IQ2_XXS`/`Q2_K` across *all* 100% routed experts) + MTP speculative decoding + persistent disk KV caches + SSD streaming.
    * *Multiplicative synergy with our stack:* `ds4` keeps 100% of routed experts uniformly at 2-bit (`~75–128 GB` RAM or SSD streaming on smaller laptops). Layering our **`37.5%–50%` Single-Task Specialist Packs + REAP Mixed Precision (`4-bit` hot + `2/3-bit` Hadamard warm) + `74.5 ms` NVMe Delta-Swap + Ghost Router** *on top of* a `ds4`-class runtime cuts RAM another **`~2×–2.7×`** (making `DeepSeek-V4 Flash` fully GPU-resident on `48–64 GB` laptops, or preserving near-lossless 4-bit/mixed-precision quality on `128 GB` workstations with zero SSD stalls).
  * **Unsloth Dynamic Quants (`UD-Q2_K_XL`, `UD-Q3_K_XL`, `UD-Q4_K_XL`, `UD3.5`)** proved in production that keeping non-expert layers, attention, shared experts, and sensitive projections (`down_proj`, early/late layers) at higher precision while dropping large FFN weights to `2–3 bit` dramatically beats uniform low-bit quantization.

### 2.3 Mixed-Precision & Hadamard MoE Quantization: MxMoE, MoPEQ, GEMQ
* **MxMoE (ICML 2025):** Combines **randomized Hadamard transforms** (spreading activation/weight outliers uniformly across quantization groups) with an **ILP bitwidth allocator** across experts and linear blocks (`2.25-bit` / `3.25-bit` average) plus mixed-precision GroupGEMM kernels.
* **GEMQ (ICML 2026):** Moves from layer-local to **global model-wide LP expert bit allocation** and adds **lightweight router fine-tuning/recalibration** to repair subtle router drift induced by low-bit expert quantization.
* **MoPEQ (ICCV 2025):** Uses Hessian-trace sensitivity to assign `2/3/4-bit` widths per expert rather than activation frequency alone.

---

## 3. Critical Security & Privacy Trap Discovered

Two landmark security papers (**Nuriyev & Kulp**, *"Expert Selections In MoE Models Reveal (Almost) As Much As Text"*, ICLR/OpenReview; **Yona et al.**, *"Stealing User Prompts from Mixture-of-Experts Models"*, ICLR/OpenReview) plus recent hardware side-channel studies establish a non-negotiable engineering constraint for any cloud-assisted or self-pruning MoE product:

> **WARNING — Raw Per-Token Expert IDs Are Equivalent to Plaintext.**
> A lightweight transformer decoder trained on per-token top-$k$ MoE router indices can invert them to reconstruct **`>90%` of raw input prompt tokens**. Even observing *which individual experts* a client downloads on-demand from a server leaks prompt content!

### Mandatory Architectural Mitigations for Our Elastic Local-First Product
1. **Never emit per-token expert-ID traces over the network.** All routing telemetry must be accumulated **locally on-device** into an order-stripped, time-decayed aggregate `48 KB` REAP heatmap across hundreds/thousands of tokens (destroying sequential token correlation).
2. **Batch & pad delta downloads.** When the local daemon grows its expert set (`EXP-029` Week-2 Rust Delta Pack), fetch coarse multi-expert bundles (`+12` to `+16` experts/layer across a whole new skill cluster) in background batches — *never* stream single missing experts per token over HTTP.
3. **Never share batches across tenants** in the cloud escalation proxy (prevents Yona et al. token-dropping cross-user leakage).
4. **Keep the Ghost Router strictly local.** Our `13–42 MB` Ghost Router computes `OOC-Mass` on-device *before* deciding whether to escalate, so in-domain private prompts (`75–85%` of traffic) never leave the laptop at all.

---

## 4. What Appears Genuinely Novel in Our `EXP-024`–`EXP-029` Stack

While individual components (REAP pruning, mixed-precision quantization, offloading caches) exist in the literature, **the unified elastic laptop architecture we validated across `EXP-027`–`EXP-029` appears genuinely distinct**:

1. **Ghost Router `OOC-Mass` as a Zero-Training Cloud-Escalation & Mistake-Detection Sensor (`EXP-028`/`EXP-029`):** Retaining the tiny unpruned `13.37–41.94 MB` router matrix inside a strictly carved local model gives a **zero-overhead, zero-training, prefill-only OOD detector (`0.960–0.992` AUROC on strict same-format benchmarks; `0.925` live mistake-detection AUROC vs `0.743` output entropy)**. Existing cloud-edge routers rely on external classifiers or output perplexity *after* wasting decode tokens.
2. **Task-Swapped Single-Task Specialist Packs + `74.5 ms` NVMe Delta-Splicing (`EXP-028`):** Rather than trying to stream random individual experts per token (hitting `2–10 tok/s` SSD/CPU stalls), pinning the `3.09 GB` Universal Spine in unified RAM and splicing a `~1.7 GB` task delta `.safetensors` in **`74.5 ms`** between tasks preserves **full `420+ tok/s` Metal speed** while shrinking active RAM `3×–4×`.
3. **Self-Growing Personalization Loop (`EXP-029`):** Starting from a cloud proxy, recording an on-device `48 KB` REAP heatmap over a user's real usage, carving a bespoke local core (`Python+Math`, `7.07 GB`), using the Ghost Router to catch workflow drift (`Rust`), and downloading ONLY the `+1.52 GB` byte-range delta (`15% → 85%` Rust pass@1, `+70 pp`) without re-downloading or re-training the model.
4. **Hybrid Linear/Sparse Attention INT4 Memory Cartridges (`EXP-027`):** Demonstrating on `Qwen4-35B-A3B` that pre-baked `43.2 MB` Hybrid Cartridges (`30` `O(1)` Gated DeltaNet states + `10` INT4 QSA KV layers, `3.5×` smaller per token than Qwen 3) restore `100%` Almanac and `100%` unseen 2-hop private reasoning on a 50%-carved `20.99 GB` MoE — decoupling world/private knowledge from expert weights.

---

## 5. Empirical Validation (`EXP-030`) & Ideas for `EXP-031`+

1. **`HOBBIT` + `MxMoE` + Hadamard → VERIFIED in `EXP-030` (*The Protected-Outlier Hadamard Synergy Law*):**
   * Profiling all 48 layers of `Qwen3-30B-A3B` exposed extreme massive-activation outlier experts (`L02` top-1 = `97.0%` of layer REAP norm, `L01 = 62.1%`, `L03 = 71.6%`, `L47 = 22.9%`).
   * Uniform `2-bit + Hadamard` (`H_2048` + `H_768`) **collapsed (`85% → 5.0%` Code-40 @128 exp; `70% → 7.5%` @48 exp)** by smearing `100×` spikes across all 2-bit groups.
   * Locking just the **top `12–16` REAP experts in `4-bit`** flipped Hadamard from `-80 pp` destructive to **`+7.5` to `+12.5 pp` constructive** across all 3 iso-GB tiers:
     * **`6.98 GB` (`8.75×` vs 61 GB BF16):** `16@4b + 48@2b(g32) + Hadamard` hit **`97.5%` Code-40 (`93.3%` Hard15, BEATING untouched `17.18 GB` `95.0%`!)**, **`95.0%` GSM8K**, and **`92.5%` Facts-120** (`+10 pp` Code-40 over plain mix).
     * **`6.07 GB` (`10.05×` vs BF16):** `16@4b + 32@3b(g64) + Hadamard` hit `95.0%` GSM8K, `90.0%` Code-40, `86.7%` Facts, `75.2` Prose PPL.
     * **`5.62 GB` (`10.86×` vs BF16):** Single-tier `48@3b(g64) + Hadamard` hit `92.5%` GSM8K, `42.5%` MATH-500 (`+12.5 pp` over plain `3b`), `92.5%` Code-40 (`+7.5 pp` over plain `3b`) at `377 tok/s`.
     * **`4.94 GB` (`12.36×` vs BF16 — 8 GB laptop tier):** `12@4b + 36@2b(g64) + Hadamard` hit **`92.5%` GSM8K, `42.5%` MATH-500 (`+22.5 pp` vs iso-GB `32@4b` `20.0%`!), and `87.5%` Code-40 (`80.0%` Hard15, `+17.5 pp` vs `32@4b` & plain `2b`!)**.
2. **`AdapMoE` Non-Uniform Per-Layer Budgets → MIXED in `EXP-030`:**
   * Frequency-based non-uniform layer allocation improved distributional tasks (**Facts `+2.5` to `+5.8 pp`**, best Prose PPL `71.9` & `120.0`), but **hurt rare-expert symbolic reasoning (`-10 pp` MATH-500 @ `6.98 GB`, `-20 pp` Hard15 Code @ `4.94 GB`)** by trimming middle layers. Keep uniform per-layer counts for Math/Code packs.
3. **`HOPE` → 2nd-Order Co-Activation Scoring (`EXP-031`+ Candidate):**
   * Extend our 1st-order `48 KB` REAP heatmap with a lightweight co-activation covariance matrix to preserve cooperative expert pairs at aggressive pruning ratios.
4. **`GEMQ` → Lightweight Post-Quantization Router Recalibration (`EXP-031`+ Candidate):**
   * Calibrate only the tiny `13.37 MB` router gates on 200 unlabeled prompts to repair residual routing drift in ultra-low-bit packs.

---

## 6. Roadmap to v1 Release: Frozen-Spine Upgradeable Expert Modules & `DeepSeek` Coding/Math Packs

> **Inspired by [`waltonfuture/Riemann-8K`](https://github.com/waltonfuture/Riemann-8K) (`arXiv:2612.32252`):**
> `Riemann-8K` replayed a Lean 4 formalization of the Riemann Hypothesis up to intermediate proof steps, punched **`4,782` `?PROOF` holes**, rolled out long natural-language **`<think>...</think>` reasoning traces (median `17,075` tokens) + Lean 4 proofs** across 4 frontier teachers (`DeepSeek-V4.1-Flash`, `HY4 Flash/Standard`, `MiMo V2.6 Pro`), filtered strictly by the **Lean 4 kernel** (`8,058` verified demonstrations), and SFT'd `Qwen3.8-27B` so `pass@1` beat pre-training `pass@4` across all 12 model/benchmark pairs.
> **Our Architectural Leap:** Instead of shipping a brand-new `27B–552B` checkpoint per skill (causing catastrophic forgetting), **freeze the Universal Spine and fine-tune (or append) ONLY a modular `~1–1.5 GB` specialist expert pack** — turning a carved frontier MoE into a platform with drop-in, zero-forgetting skill upgrades!

### Cross-Model Compatibility & Spine Lifecycle
* **Direct weight swapping across different model families (`Qwen 4` experts → `Qwen 3` spine) does not work** because hidden coordinate spaces, layer counts, and FFN shapes differ.
* **Two clean compatibility patterns:**
  1. **Cross-model teacher distillation:** Use any stronger frontier teacher (`DeepSeek-V4 Pro`, `GLM-5.3`, `Kimi`, `Qwen 4`) to generate verified traces and fine-tune native frozen-spine expert modules for your active spine.
  2. **Same-spine plug-and-play ecosystem:** Any number of community expert packs trained on the *exact same frozen spine* compose zero-shot via set-union and hot-swap in `<100 ms`. When a major new base generation drops, upgrade the lean spine once and re-run the portable calibration/distillation/Cartridge pipeline.

### Separating Real Math vs. Formal Lean 4 (Composable Dual Packs)
* Pure Lean-only SFT teaches Lean syntax & Mathlib tactics (`miniF2F`/`ProofNet`), whereas natural-language reasoning verified by exact answers / `SymPy` / Python teaches general competition & applied math (`MATH-500`/`AIME`).
* With frozen-spine modularity, we can ship **composable specialist packs** on the same spine:
  * **`Coding` Pack:** Fine-tuned on verified executable coding / SWE traces.
  * **`Math-Reasoning` Pack:** Fine-tuned on exact-verified natural-language math derivations + conceptual proof decompositions.
  * **`Formal-Lean4` Pack:** Built via the `Riemann-8K` replay + multi-teacher `<think>` + Lean-4-kernel verification flywheel over public Lean formalization corpora (and unionable zero-shot with `Math-Reasoning`!).

### Concrete Path (`EXP-031`–`EXP-033` VERIFIED → `EXP-034` Flagship v1 Release!)
1. **`EXP-031` + `EXP-031B` (VERIFIED — Frozen-Spine Upgradeable Expert Modules on `Qwen3-30B`):**
   * On real `WaltonFuture/Riemann-8K-SFT` Lean 4 proofs (`240` train / `60` test), Standard Full-Spine LoRA dropped Lean PPL `4.71 → 1.73` (`0.546` NLL) **while wiping out Python `Code-40` from `90.0% → 0.0%` (`-90.0 pp`)**.
   * **Mode A** (100% Frozen Spine/Attn/Gate/Top-16, `0.0` mutation; ONLY `32` delta experts trained) captured **`98.4%`** of Full-Spine LoRA's NLL drop (`0.5615` NLL / `1.753` PPL, ROUGE-L `50.2%`) at both pre-fuse (`+0.62 GB`) and `8-bit` fuse with **`0.0%` Python forgetting (`90.0%`)**!
   * **Mode B Anchored** (ALL `48` existing experts FROZEN + `+8` anchored Lean expansion experts = `52.7M` params, `3.2×` fewer!) captured **`92.1%`** of Full-Spine LoRA's NLL drop (`0.6248` NLL fused `8-bit` [`+1.93 GB`]; `0.6271` pre-fuse [`+1.23 GB`]), cut off-domain routing `12×` (`5.77×` selectivity), and preserved **`90.0%–92.5%` simultaneous Python `Code-40` & `97.5%` GSM8K**!
   * **Critical Trap Solved:** Never naively fuse small expert LoRAs straight into `4-bit` (`0.5615 → 1.0638` NLL loss); ship as **`8-bit` fused expansion experts** or **compact unfused `LoRASwitchLinear` overlays** (`0.0000` loss!).
2. **`EXP-032` (VERIFIED MIXED — Cross-Model Distillation, `HOPE`, & `GEMQ`):**
   * **`Qwen4-35B → Frozen Qwen3-30B` Distillation:** `105` exact-verified `Qwen4` CoTs upgraded ONLY `16` frozen-spine `Qwen3` Math delta experts (`4.94 GB` `spec32`) **`+10 pp` GSM8K (`80% → 90%`, `+25 pp` over textbook SFT!)** and **`+10 pp` MATH-500 (`20% → 30%`)**; larger `spec48` packs require `>=500–2,000` verified traces at `1–2` epochs.
   * **`HOPE` 2nd-Order Co-Activation Pruning:** Monotonically lifted executable Python `Code-40` (`+7.5 pp` `@32/128`: `67.5% → 75.0%`; `+10.0 pp` `@48/128`: `77.5% → 87.5%`); conditional-mean REAP remains critical for Math.
   * **Unanchored `GEMQ` Falsified:** Rewriting raw router gates aggressively on small calibration sets destroys generalization (`92.5% → 2.5%` GSM8K) — keep original 8-bit routers untouched!
3. **`EXP-033` (VERIFIED — Unified End-to-End `4.94 GB` [`12.36×`] Prototype):**
   * **`50.9 ms` (`44.7 ms` warm)** live NVMe delta-swap of `2.55 GB` 2-bit Hadamard specialist packs onto a `1.53 GB` pinned 4-bit spine, **`91.7%` Direct / `83.3%` Unseen 2-Hop Private Math** via `35.39 MB` Teacher-Baked INT4 Cartridges on the `4.94 GB` core, and **`0.9975–1.0000` Ghost Router AUROC** at `12.36×` compression (plus Privacy-Safe `24.5 KB` heatmap aggregator).
4. **`EXP-034` (READY TO LAUNCH — Flagship v1 Release on MIT-Licensed `DeepSeek-V4 / V4.1 Flash` + `ds4`):**
   * Layer-stream carve `DeepSeek`'s lean Universal Spine (`mmap` Engram table) + Protected-Outlier Mixed-Precision (`EXP-030`), train upgraded **Coding** and **Math/Lean** specialist modules (`EXP-031`/`032` Mode B Anchored `8-bit` or compact overlay) on `>=1,000` multi-teacher verified traces, and bundle with the Ghost Router proxy + `45 ms` NVMe delta-swapping!

