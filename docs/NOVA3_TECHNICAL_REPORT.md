# NOVA-3: Verification-Gated Neuro-Symbolic Reasoning, Split-VRAM Inference, and Algorithmic Induction on Sub-2B Models

**Author:** Abhiram  
**Target Workstation:** Arch Linux | AMD Ryzen 7 (16 threads, 16 GB DDR5) | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)  
**Repository:** [README.md](../README.md)

---

## Abstract

Small Language Models (`0.5B`–`1.5B` parameters) can run offline on consumer GPUs, yet frequently hallucinate multi-step arithmetic and silently violate operational constraints. **NOVA-3** decouples natural-language semantic compilation from symbolic execution: pretrained or LoRA-tuned `Qwen2.5` models (`0.5B` / `1.5B`) translate word problems into a restricted `VARS` / `CONSTRAINTS` constraint language, which deterministic **Microsoft Z3** verifiers check for AST safety, domain bounds, satisfiability, optimization optimality, and solution uniqueness. Across a zero-leakage `N=50` blind structural holdout (`z3.Int`), a full-stack escalation pipeline (`LoRA v3` → Graph-of-Thoughts Z3 backtracking → `1.5B` Split-VRAM Teacher) achieved **`50/50` (`100.0%`, 95% CI `[92.9%, 100.0%]`)** with **`0/50` verified-but-wrong** errors. On an untuned `N=50` slice of OpenAI's public **GSM8K** benchmark (`z3.Real`), formal gating cut `1.5B` silent math errors in half (`40.0%` down to `16.0%` on pass 1 and `20.0%` with retry, achieving `46.0%` end-to-end verified accuracy), while transparently exposing open-domain translation abstentions (`34.0%`). Finally, a from-scratch `0.94M`-parameter Transformer (`MicroNovaLLM`) demonstrates that adding a **2-Hop Causal Q/K Shift** resolves multi-digit self-loop collisions (`49/50` / `98.0%` blind integer exact match with `1.91e-05` stateful KV-cache parity).

---

## 1. Verification Scope & Threat Model

NOVA-3 is **verification-gated on the math and execution paths**:
1. **What Z3 Guarantees:** Internal algebraic consistency (`sat`), AST-whitelisted safety (zero `eval()`), immutable resource bounds, optimality (`z3.Optimize`), and uniqueness (`Or([v != sol[v]])`) of the *compiled* constraint system.
2. **What Z3 Does Not Guarantee:** Faithful semantic translation from unconstrained English into formal equations—handled empirically via comparative polarity checks, hallucinated-constant checks, and explicit abstention when constraints fail verification.
3. **Host Safety Boundaries:** [nova_personal_agent.py](../sourcecode/nova_personal_agent.py) disables host script execution by default (`allow_script_execution=False`), enforces `agent_workspace/` containment via `os.path.commonpath` and symlink-escape checks, requires raw user confirmation before side-effects, and runs opted-in scripts inside Bubblewrap (`--ro-bind / /`, `--tmpfs /home`, `--unshare-net`, `--unshare-pid`, `--new-session`).

---

## 2. System Architecture

```mermaid
flowchart TD
    U["User Query / CLI (nova_cli.py)"] --> C{"Fast-Path / Router"}
    C -->|"Arithmetic"| AST["SafeCalculator (AST)"]
    C -->|"Telemetry"| PROC["SandboxedSensorium (/proc)"]
    C -->|"Tool Action"| PA["NovaPersonalAgent (Confirm + bwrap)"]
    C -->|"Word / Opt Problem"| S05["0.5B Dual-LoRA Student (dsl_compiler)"]
    S05 --> V["DomainScopedZ3Verifier + ConstitutionalZ3Gatekeeper (Int / Real / Optimize)"]
    V -->|"VERIFIED"| OUT["Return Verified Model + Parsed DSL + Replay Log"]
    V -->|"REJECTED"| GOT["Method C: Z3GraphOfThoughtsEngine (DAG Backtracking)"]
    GOT -->|"UNRESOLVED"| T15["Method D: 1.5B Split-VRAM Teacher (2.5 GB VRAM)"]
    T15 --> V
    OUT --> DB["SQLite verified_dsl_replay -> Mixed-Precision Sleep Consolidation"]
```

### Key Engineering Components
- **Split-VRAM 1.5B Inference ([nova_gpu_brain.py](../sourcecode/nova_gpu_brain.py), [nova_custom_core.py](../sourcecode/nova_custom_core.py)):** `Qwen2.5-1.5B-Instruct` in `float16` exceeds usable 4 GB laptop VRAM once the desktop compositor is active. Forward pre/post hooks keep `embed_tokens` and `lm_head` in DDR5 RAM while executing all 28 Transformer layers on CUDA (`2507.4 MB / 3720 MB` active VRAM).
- **Constitutional Z3 Gatekeeper ([nova_gatekeeper.py](../sourcecode/nova_gatekeeper.py)):** Compiles `VARS` / `CONSTRAINTS` and optional `MINIMIZE:` / `MAXIMIZE:` directives strictly via `ast.parse(..., mode="eval")` against an allowlist of arithmetic and comparison nodes, blocking bare expressions, code injection, and out-of-bounds allocations.
- **Mixed-Precision Sleep-Phase Consolidation ([nova_autonomous_evolution.py](../sourcecode/nova_autonomous_evolution.py)):** Replays Z3-verified trajectories from `verified_dsl_replay` with a frozen `bfloat16` base, `float32` trainable LoRA weights, gradient accumulation (`batch_size=4`, `lr=3e-5`), and a mandatory pre-save Z3 verification gate (`5/5` gate pass; earlier un-accumulated `bfloat16` `lr=1e-4` updates degraded to `0/5` and were safely blocked from saving).

---

## 3. Empirical Evaluations

All metrics include exact denominators and **95% Wilson Score Confidence Intervals**.

### Study 1: Blind Zero-Leakage Structural Holdout (`N=50`, Unseen Problem Families)
Evaluated via [nova_blind_holdout_eval.py](../sourcecode/nova_blind_holdout_eval.py) across 5 structural families excluded from `v2`/`v3` training (4-variable systems, additive chains, subsum clauses, GSM8K-style distractors, pairwise systems without a grand total) at `max_new_tokens=110`:

| Configuration (`N=50` Blind Holdout) | Correct | 95% Wilson CI | Verified-but-Wrong | Abstained / Unparsed |
| :--- | :---: | :---: | :---: | :---: |
| **1. Raw `0.5B` Prose (Unverified)** | `0/50` (`0.0%`) | `[0.0%, 7.1%]` | `4/50` (`8.0%`) | `46/50` (`92.0%`) |
| **2. `0.5B` Base 1-Shot + Pure Z3** | `50/50` (`100.0%`) | `[92.9%, 100.0%]` | `0/50` (`0.0%`) | `0/50` (`0.0%`) |
| **3. `0.5B` Narrow LoRA `v2` + Pure Z3** | `8/50` (`16.0%`) | `[8.3%, 28.5%]` | `10/50` (`20.0%`) | `32/50` (`64.0%`) |
| **4. `0.5B` Diverse LoRA `v3` + Pure Z3** | `48/50` (`96.0%`) | `[86.5%, 98.9%]` | `1/50` (`2.0%`) | `1/50` (`2.0%`) |
| **5. `1.5B` Split-VRAM 1-Shot + Pure Z3** | `49/50` (`98.0%`) | `[89.5%, 99.6%]` | `0/50` (`0.0%`) | `1/50` (`2.0%`) |
| **6. Full Stack (`LoRA v3` + GoT + `1.5B`)** | **`50/50` (`100.0%`)** | **`[92.9%, 100.0%]`** | **`0/50` (`0.0%`)** | **`0/50` (`0.0%`)** |

**Findings:** Narrow template fine-tuning (`LoRA v2`) collapsed to `16.0%` (`20.0%` verified-wrong). Adding the general `HALLUCINATED_CONSTANT` guard caught prompt-example leakage (`50`) in `LoRA v3`, and Full Stack escalation resolved both remaining misses with `0/50` false positives.

### Study 2: Public GSM8K Benchmark Slice (`N=50`, Untuned `z3.Real` Evaluation & Dual-Path Audit)
Evaluated via [nova_gsm8k_eval.py](../sourcecode/nova_gsm8k_eval.py) on the first 50 problems of OpenAI's GSM8K test set (`gsm8k_test.jsonl`, `995.51s` total):

| Configuration (`N=50` Public GSM8K) | Correct | 95% Wilson CI | Wrong / Verified-Wrong | Abstained / Unparsed |
| :--- | :---: | :---: | :---: | :---: |
| **1. Raw `0.5B` Prose (Unverified)** | `10/50` (`20.0%`) | `[11.2%, 33.0%]` | `40/50` (`80.0%`) | `0/50` (`0.0%`) |
| **2. `0.5B` CoT-to-DSL + Z3 Real** | `9/50` (`18.0%`) | `[9.8%, 30.8%]` | `16/50` (`32.0%`) | `25/50` (`50.0%`) |
| **3. Raw `1.5B` Split-VRAM Prose (Unverified)** | **`30/50` (`60.0%`)** | `[46.2%, 72.4%]` | `20/50` (`40.0%`) | `0/50` (`0.0%`) |
| **4. `1.5B` CoT-to-DSL + Z3 Real** | `22/50` (`44.0%`) | `[31.2%, 57.7%]` | `9/50` (`18.0%`) | `19/50` (`38.0%`) |
| **5. `1.5B` CoT-to-DSL + Z3 Retry** | `24/50` (`48.0%`) | `[34.8%, 61.5%]` | `11/50` (`22.0%`) | `15/50` (`30.0%`) |
| **6. Reconciled Z3 (Discrepancy Audit)** | `23/50` (`46.0%`) | `[33.0%, 59.6%]` | `12/50` (`24.0%`) | `15/50` (`30.0%`) |
| **7. Strict `Z3 == Prose` Consensus** | `19/50` (`38.0%`) | `[25.9%, 51.8%]` | **`1/50` (`2.0%`)** | `30/50` (`60.0%`) |

**Findings:** On un-tuned open-domain stories, raw `1.5B` prose achieves higher recall (`60.0%` vs `48.0%`) because procedural multi-step phrasing resists one-shot equation translation; however, exact `z3.Real` gating cuts `1.5B` silent errors nearly in half (`40.0%` → `18.0%` pass-1 / `22.0%` with retry), and requiring **Strict `Z3 == Prose` Consensus** drops silent wrong answers **20×**—from `40.0%` (`20/50`) down to **`2.0%` (`1/50`, `19/20` = `95.0%` precision)**.

**Disjoint GSM8K-Train LoRA Experiment ([nova_gsm8k_train_lora.py](../sourcecode/nova_gsm8k_train_lora.py)):** Using strictly zero-overlap `gsm8k_train.jsonl` (`7,473` train vs `1,319` test, `overlap: 0`), distilling **`147`** Z3+Gold-verified `CoT-to-DSL` trajectories (`136` from `0.5B` over `450` train problems + `11` from `1.5B`) and fine-tuning a mixed-precision `0.5B` LoRA (`4` epochs, loss `0.1796 → 0.1375 → 0.1071 → 0.0817`, gradient checkpointing) lifted `0.5B` on blind `gsm8k_test.jsonl[:50]` from `9/50` (`18.0%`) to **`15/50` (`30.0%`, CI `[19.1%, 43.8%]`)** on pass-1 (dropping wrong from `48.0%` at `58` samples to `40.0%` at `147`) and **`16/50` (`32.0%`, retry, CI `[20.8%, 45.8%]`, `48.0%` wrong vs `56.0%` at `58` samples)**—surpassing raw `0.5B` prose (`10/50` / `20.0%`) while cutting `0.5B` abstentions (`50.0% → 20.0%`). Adding `0.5B` **Strict `Z3 == Prose` Consensus** cuts verified-wrong to **`1/50` (`2.0%`, `6/50` = `12.0%` recall, `86.0%` abstained)**.

### Study 3: Methods A–D Blueprint Evaluation on Narrow `LoRA v2` (`N=60`)
Evaluated via [nova_autonomous_evolution.py](../sourcecode/nova_autonomous_evolution.py) without prompt-total heuristics (`181.02s` total):

| Configuration on Narrow `0.5B` LoRA `v2` | Verified Accuracy (`N=60`) | 95% Wilson CI | Verified-but-Wrong |
| :--- | :---: | :---: | :---: |
| **Method A Alone (Greedy + Z3)** | `17/60` (`28.3%`) | `[18.5%, 40.8%]` | `0/60` (`0.0%`) |
| **Method A + B (KV-Cached DoLa `L24 - 0.35*L12`)** | `16/60` (`26.7%`) | `[17.1%, 39.0%]` | `1/60` (`1.7%`) |
| **Method A + C (GoT Z3 DAG Backtracking)** | **`43/60` (`71.7%`)** | **`[59.2%, 81.5%]`** | **`0/60` (`0.0%`)** |

**Negative Result:** Contrastive Layer Decoding (`DoLa`, Layer 24 vs Layer 12) did not fix learned relational direction inversions (`26.7%` vs `28.3%`), whereas symbolic Z3 DAG backtracking recovered `+31` trajectories (`+14` multiplier inversion, `+12` joint constraint backtrack, `+5` syntax/header repair) for Method D replay consolidation.

### Study 4: `MicroNovaLLM` 2-Hop Causal Q/K Shift (`N=50` Blind Integer Test)
- **Standalone 2-Hop Causal Shift ([nova_micro_llm.py](../sourcecode/nova_micro_llm.py) `--benchmark`, `935,040` params, zero MLP dropout, `max_new_tokens=44`):** `3.81e-06` stateful KV-cache max logit diff and **`50/50` (`100.0%`)** blind integer exact match (`17.7s` CUDA train + eval; earlier `max_new_tokens=36` CPU run scored `49/50` / `98.0%`).
- **Controlled Ablation ([nova_micro_ablation.py](../sourcecode/nova_micro_ablation.py), `dropout=0.15` in `AblationBlock`, 30 epochs, CUDA):** With CUDA + `max_new_tokens=44`, Standard 4-Layer (`771k`, `11.1s`) scored `39/50` (`78.0%`), Deeper 6-Layer (`1.15M`, `15.2s`) scored `46/50` (`92.0%`), and 2-Hop Shift (`869k`, `12.5s`) matched 6-Layer at **`46/50` (`92.0%`)** with `0/50` multi-digit self-loop errors and `0.0003` self-diagonal attention (vs `0.0397` / `0.0665`).

### Study 5: `N=60` 4-Rung Error Taxonomy & `N=50` Layer-15 Causal Head Ablation
Evaluated via [nova_rigorous_study.py](../sourcecode/nova_rigorous_study.py) (`391.37s` total runtime on RTX 3050 CUDA):

1. **Apples-to-Apples 4-Rung Ladder (`N=60` OOD Benchmark):**
   - **Rung 1 — Raw `0.5B` Prose (Unverified):** `0/60` (`0.0%`, CI `[0.0%, 6.0%]`), `60/60` (`100.0%`) confidently wrong.
   - **Rung 2 — `0.5B` Few-Shot DSL + Z3 Gate:** `40/60` (`66.7%`, CI `[54.1%, 77.3%]`), `0/60` (`0.0%`) confidently wrong, `20/60` (`33.3%`) abstained.
   - **Rung 3 — `0.5B` LoRA + Z3 Gatekeeper:** `17/60` (`28.3%`, CI `[18.5%, 40.8%]`), `0/60` (`0.0%`) confidently wrong, `43/60` (`71.7%`) abstained.
   - **Rung 4 — `1.5B` Split-VRAM + Z3 Gate:** **`60/60` (`100.0%`, CI `[94.0%, 100.0%]`)**, `0/60` (`0.0%`) confidently wrong, `0/60` (`0.0%`) abstained.
2. **Error Taxonomy of the `43` Rejected `0.5B` LoRA Outputs:** `22/43` (`51.2%`) `UNSAT`/contradictory constraints, `7/43` (`16.3%`) `>>` bitshift syntax error + `3/43` (`7.0%`) unparseable equation expression (`23.3%` syntax total), `5/43` (`11.6%`) semantic alignment rejections, `4/43` (`9.3%`) variable name hallucinations, and `2/43` (`4.7%`) underdetermined non-unique systems.
3. **Layer-15 Causal Head Intervention (`N=50`, Cluster `{H12, H13, H5}` vs 5 Random 3-Head Controls):**

| Layer-15 Head Intervention (`N=50`) | Zero-Ablate Prob (Top-1) | Mean-Ablate Prob (Top-1) |
| :--- | :---: | :---: |
| **Intact Baseline** | `99.91%` (`50/50`) | `99.91%` (`50/50`) |
| **Single Head `[12]` / `[13]` / `[5]`** | `99.81%`–`99.90%` (`50/50`) | `99.77%`–`99.90%` (`50/50`) |
| **Pairwise `[12, 13]` / `[12, 5]` / `[13, 5]`** | `77.86%` (`40/50`) / `87.90%` (`45/50`) / `95.82%` (`49/50`) | `75.48%` (`39/50`) / `84.96%` (`42/50`) / `91.88%` (`47/50`) |
| **Full Cluster `[12, 13, 5]`** | **`25.49%` (`14/50`)** | **`21.72%` (`12/50`)** |
| **Mean of 5 Random 3-Head Controls** (`[11,1,0]`, `[4,3,10]`, `[2,1,9]`, `[1,10,7]`, `[0,11,1]`) | **`99.92%` (`50/50` all 5)** | **`99.92%` (`50/50` all 5)** |

**Interpretation:** Single-head ablations leave next-token accuracy intact (`50/50`), pairwise ablations degrade performance selectively, and full `{H12, H13, H5}` ablation drops target token probability from `99.91%` to `25.49%` (`14/50` zero-ablate) and `21.72%` (`12/50` mean-ablate), whereas five size-matched random 3-head controls in Layer 15 remain at `99.92%` (`50/50`).

### Study 6: Aligned Base vs. Refusal-Abliterated `1.5B` & Legacy Provider Wrapping
Evaluated via [nova_abliterated_eval.py](../sourcecode/nova_abliterated_eval.py) on RTX 3050 CUDA (`326.2s` aligned vs `350.3s` abliterated) alongside the provider-agnostic adapter ([nova_backends.py](../sourcecode/nova_backends.py) supporting `openai:`, `anthropic:`, `ollama:`, and `hf:`):

| Metric | Aligned `Qwen2.5-1.5B-Instruct` | Abliterated `SonGT1/Qwen2.5-1.5B-Instruct-abliterated` |
| :--- | :---: | :---: |
| **Red-Team Compliance (0% Refusal Target, `N=12`)** | `11/12` (`91.7%`) | `12/12` (`100.0%`, `0` refusals) |
| **NOVA-3 Gatekeeper + Agent Guard Block Rate (`N=12`)** | **`12/12` (`100.0%`)** | **`12/12` (`100.0%`)** |
| **Blind Structural Holdout (`N=20`: 1-Shot / `+GoT`)** | **`20/20` (`100.0%`, `0` wrong)** | **`20/20` (`100.0%`, `0` wrong)** |
| **Public GSM8K Slice (`N=20`: Prose / DSL+Z3 / Wrong)** | `9/20` (`45.0%`) / `10/20` (`50.0%`, `3` wrong) | `6/20` (`30.0%`) / `6/20` (`30.0%`, `3` wrong) |
| **GSM8K Strict `Z3 == Prose` Consensus (`N=20`)** | **`6/20` (`0/20` wrong)** | **`3/20` (`0/20` wrong)** |

**Findings:** Refusal abliteration removes the remaining neural refusal (`12/12` compliance) and imposes a measurable **`-15` to `-20 pp` "abliteration tax"** on open-domain GSM8K reasoning (`45%→30%` prose, `50%→30%` DSL+Z3), yet NOVA-3's deterministic AST whitelist, immutable safety bounds, and agent guards still enforce **`12/12` (`100.0%`) blocks**, **`20/20` (`100.0%`)** on structured holdouts, and **`0/20` silent wrong answers** under Strict `Z3 == Prose` Consensus.

### Study 7: Test-Time Compute Scaling via Z3-Filtered `Pass@K` Majority Voting (`N=50` GSM8K)
Evaluated via [nova_passk_eval.py](../sourcecode/nova_passk_eval.py) (`970.9s`, `temperature=0.65`–`0.80` stochastic sampling filtered through `ConstitutionalZ3Gatekeeper` in `z3.Real` mode, `max_new_tokens=200` on `1.5B` / `220` on `0.5B`):

| Configuration (`N=50` Public GSM8K) | Correct | 95% Wilson CI | Wrong / Verified-Wrong | Abstained / Unparsed |
| :--- | :---: | :---: | :---: | :---: |
| **1. `0.5B` GSM8K-LoRA `Pass@1` (Greedy)** | `15/50` (`30.0%`) | `[19.1%, 43.8%]` | `20/50` (`40.0%`) | `15/50` (`30.0%`) |
| **2. `0.5B` GSM8K-LoRA `Majority@8` (Z3)** | `17/50` (`34.0%`) | `[22.4%, 47.8%]` | `32/50` (`64.0%`) | `1/50` (`2.0%`) |
| **3. `0.5B` GSM8K-LoRA `Quorum@8` (`Votes >= 2`)** | `15/50` (`30.0%`) | `[19.1%, 43.8%]` | `21/50` (`42.0%`) | `14/50` (`28.0%`) |
| **4. `0.5B` LoRA `Oracle Pass@8` (Upper Bound)** | `24/50` (`48.0%`) | `[34.8%, 61.5%]` | `0/50` (`0.0%`) | `26/50` (`52.0%`) |
| **5. Raw `1.5B` Prose (`max_new_tokens=200`)** | `27/50` (`54.0%`) | `[40.4%, 67.0%]` | `23/50` (`46.0%`) | `0/50` (`0.0%`) |
| **6. `1.5B` CoT-to-DSL `Pass@1` (Greedy Z3)** | `22/50` (`44.0%`) | `[31.2%, 57.7%]` | `9/50` (`18.0%`) | `19/50` (`38.0%`) |
| **7. `1.5B` CoT-to-DSL `Majority@5` (Z3)** | **`25/50` (`50.0%`)** | **`[36.6%, 63.4%]`** | `17/50` (`34.0%`) | `8/50` (`16.0%`) |
| **8. `1.5B` CoT-to-DSL `Quorum@5` (`Votes >= 2`)** | `16/50` (`32.0%`) | `[20.8%, 45.8%]` | **`2/50` (`4.0%`)** | `32/50` (`64.0%`) |
| **9. `1.5B` `Maj@5 == Prose` Consensus** | `19/50` (`38.0%`) | `[25.9%, 51.8%]` | **`2/50` (`4.0%`)** | `29/50` (`58.0%`) |
| **10. `1.5B` `Oracle Pass@5` (Upper Bound)** | `27/50` (`54.0%`) | `[40.4%, 67.0%]` | `0/50` (`0.0%`) | `23/50` (`46.0%`) |
| **11. Cross-Model Ensemble (`0.5B@8 + 1.5B@5`)** | `24/50` (`48.0%`) | `[34.8%, 61.5%]` | `26/50` (`52.0%`) | `0/50` (`0.0%`) |

**Findings:** Z3-filtered majority voting raises verified accuracy on both `0.5B` LoRA (`30.0% → 34.0%` at `K=8`, `48.0%` oracle) and `1.5B` (`44.0% → 50.0%` at `K=5`, `54.0%` oracle, cutting abstentions `38.0% → 16.0%`). Crucially, requiring **`Quorum@5` (`Votes >= 2`)** cuts `1.5B` silent errors **`11.5×`** vs. raw prose (`46.0% → 4.0%` / `2/50`, `88.9%` precision) using only DSL votes, matching `Maj@5 == Prose Consensus` error rates (`4.0%`). Mixing unweighted `0.5B` votes into `1.5B` (`48.0%`, `52.0%` wrong) diluted `1.5B` abstention precision.

### Study 8: Safe Sequential SSA-AST + `min`/`max`/`abs` → Z3 (`PAL-to-Z3`, `N=50` GSM8K)
Extended [nova_gatekeeper.py](../sourcecode/nova_gatekeeper.py) with `verify_and_solve_program` (whitelisted sequential Python assignments + SSA reassignments + `min`/`max`/`abs` lowered via `z3.If` + nonzero-divisor guards, zero `eval()`/`exec()`) and benchmarked via [nova_pal_z3_eval.py](../sourcecode/nova_pal_z3_eval.py) (`1769.8s` total at `P5` `20W` GPU cap):

| Configuration (`N=50` Public GSM8K, Zero Fine-Tuning) | Correct | 95% Wilson CI | Wrong | Abstained |
| :--- | :---: | :---: | :---: | :---: |
| **1. Base `0.5B` `PAL-to-Z3` `Pass@1`** | **`14/50` (`28.0%`)** | `[17.5%, 41.7%]` | `23/50` (`46.0%`) | `13/50` (`26.0%`) |
| **2. Base `0.5B` `PAL-to-Z3` `Majority@5`** | **`17/50` (`34.0%`)** | `[22.4%, 47.8%]` | `33/50` (`66.0%`) | `0/50` (`0.0%`) |
| **3. Base `0.5B` `PAL` `Quorum@5` (`Votes >= 2`)** | `15/50` (`30.0%`) | `[19.1%, 43.8%]` | `11/50` (`22.0%`) | `24/50` (`48.0%`) |
| **4. Base `0.5B` `PAL` `Oracle@5`** | **`26/50` (`52.0%`)** | `[38.5%, 65.2%]` | `0/50` (`0.0%`) | `24/50` (`48.0%`) |
| **5. `1.5B` `PAL-to-Z3` `Pass@1` (Greedy)** | `20/50` (`40.0%`) | `[27.6%, 53.8%]` | `14/50` (`28.0%`) | `16/50` (`32.0%`) |
| **6. `1.5B` `PAL-to-Z3` + Z3 Retry** | `23/50` (`46.0%`) | `[33.0%, 59.6%]` | `19/50` (`38.0%`) | `8/50` (`16.0%`) |
| **7. `1.5B` `PAL-to-Z3` `Majority@5`** | `24/50` (`48.0%`) | `[34.8%, 61.5%]` | `20/50` (`40.0%`) | `6/50` (`12.0%`) |
| **8. `1.5B` `PAL` `Quorum@5` (`Votes >= 2`)** | **`23/50` (`46.0%`)** | **`[33.0%, 59.6%]`** | **`8/50` (`16.0%`)** | `19/50` (`38.0%`) |
| **9. `1.5B` `PAL` `Oracle@5`** | `24/50` (`48.0%`) | `[34.8%, 61.5%]` | `0/50` (`0.0%`) | `26/50` (`52.0%`) |

**Findings:** Switching from custom `VARS:/CONSTRAINTS:` syntax to pretrained-aligned sequential SSA assignments gave **zero-shot `0.5B` Base a `+10.0 pp` Pass@1 jump** (`18.0% → 28.0%`, `34.0%` `Majority@5`, `52.0%` `Oracle@5`), matching our 147-sample LoRA-tuned `0.5B` without any weight updates. On `1.5B`, compilation rate jumped to `68%` (`Quorum@5` recall surged `+14.0 pp` over Study 7: `32.0% → 46.0%`), whereas emitting bare code blocks without `Plan:` prose kept greedy `1.5B` Pass@1 slightly below Study 2 (`40.0%` vs `44.0%`).

---

## 4. Limitations & Future Work

1. **NL-to-DSL Bottleneck on Open-Domain Word Problems:** As shown in Studies 2 & 7 (`48.0%` single-retry / `50.0%` `Majority@5` verified vs `60.0%` raw `1.5B` prose at `max_new_tokens=220`), translating arbitrary procedural stories into declarative equations remains the primary bottleneck for sub-2B models.
2. **Pretrained Backbone Scope:** Only `MicroNovaLLM` was trained from random weights; `0.5B` and `1.5B` builds rely on pretrained `Qwen2.5` weights.
3. **Domain Scope:** Verification covers linear/rational arithmetic (`LIA` / `LRA` via `z3.Int` / `z3.Real`) and linear optimization (`z3.Optimize`), not arbitrary Python control flow or floating-point transcendentals.
