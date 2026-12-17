# NOVA-3: Neuro-Symbolic Verification, Personal Agent & Mechanistic Interpretability

**Platform:** Arch Linux | AMD Ryzen 7 (16 threads) | 16 GB DDR5 | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)  
**Stack:** Python 3.14, PyTorch (CUDA `float16`/`bfloat16`), HuggingFace `transformers` & `peft` (LoRA), Microsoft Z3 (`z3-solver`), Bubblewrap (`bwrap`), SQLite3  
**Technical Report:** [docs/NOVA3_TECHNICAL_REPORT.md](docs/NOVA3_TECHNICAL_REPORT.md)

NOVA-3 is a local neuro-symbolic reasoning engine, hardened personal-agent stack, and mechanistic interpretability testbed built around `Qwen2.5-0.5B-Instruct`, `Qwen2.5-1.5B-Instruct`, and a from-scratch 4-layer Transformer (`MicroNovaLLM`). Instead of asking a small language model to guess arithmetic or multi-variable constraints end to end, NOVA-3 separates natural-language translation from formal checking: an LLM compiles word problems into a structured `VARS:` / `CONSTRAINTS:` DSL, and deterministic **Microsoft Z3** verifiers check AST safety, positivity/domain bounds, satisfiability (`sat`), and solution uniqueness (`Or([v != sol[v]])`).

> **Verification Scope:** NOVA-3 is **verification-gated on the math path**—Z3 guarantees internal algebraic consistency, safety-axiom compliance, and uniqueness of the compiled constraints, while the natural-language-to-DSL translation step remains an empirical neural boundary. Parsed equations are displayed alongside answers, repaired outputs (`attempts > 1`) are tagged `[repaired]`, and file/script side-effects require explicit raw-user confirmation.

---

## Architecture & Methods

### Pillar 0: Split-VRAM Inference, Multi-LoRA & Bi-Level Memory
- **Split-VRAM 1.5B Engine ([`nova_gpu_brain.py`](sourcecode/nova_gpu_brain.py), [`nova_custom_core.py`](sourcecode/nova_custom_core.py)):** Keeps `embed_tokens` and `lm_head` in DDR5 RAM via PyTorch `register_forward_pre_hook` / `register_forward_hook` callbacks while executing all 28 Transformer compute layers of `Qwen2.5-1.5B-Instruct` in `float16` on the RTX 3050 (`2507.4 MB / 3720 MB` active VRAM).
- **Resident Dual-LoRA Brain & Layer-20 Vector Router ([`nova_main.py`](sourcecode/nova_main.py)):** Keeps `Qwen2.5-0.5B-Instruct` resident with hot-swapped LoRA adapters (`nova_dsl_lora_v3_diversified` as `dsl_compiler` and `state_synthesizer`), paired with an 896-D de-coned Layer-20 mean-pooled neural vector router (`router_vectors_l20_v3_meanpool.pt`).
- **Bi-Level Memory & Telemetry ([`nova_personal_agent.py`](sourcecode/nova_personal_agent.py), [`nova_web_memory.py`](sourcecode/nova_web_memory.py)):** Combines an in-RAM episodic buffer with persistent SQLite storage (`nova_knowledge.db`), atomic JSON agent memory (`tempfile.mkstemp` + `os.fsync` + `os.replace`), and read-only `/proc` hardware telemetry (`SandboxedSensorium`).

### Method A: Dual Z3 Gatekeeper & Semantic Compiler
- **AST-Whitelisted Constitutional Gatekeeper ([`nova_gatekeeper.py`](sourcecode/nova_gatekeeper.py)):** Parses `VARS` / `CONSTRAINTS` and optional `MINIMIZE:` / `MAXIMIZE:` objectives via Python `ast.parse(..., mode="eval")` against a strict node allowlist (zero `eval()`), supports `z3.Int`, `z3.Real`, and `z3.Optimize`, rejects non-comparison constraints, injects immutable host safety bounds (`min_var_bound`, `max_resource_cap`), and detects under-constrained loopholes (`FLAGGED_AMBIGUOUS_LOOPHOLE`).
- **Recursive-Descent Domain Verifier ([`nova_semantic_verifier.py`](sourcecode/nova_semantic_verifier.py)):** Normalizes syntax, checks fraction/comparative polarity and hallucinated/omitted constants, enforces integer or real domain axioms (`positive_int`, `non_negative_real`, etc.), and proves solution uniqueness.
- **Format Normalization & Capped Feedback Retry ([`nova_v3_unified.py`](sourcecode/nova_v3_unified.py), [`nova_main.py`](sourcecode/nova_main.py)):** Converts lone `=` to `==`, expands implicit multiplication (`2x` → `2 * x`), infers missing `VARS:` headers, and retries with verifier feedback up to a strict attempt cap.

### Method B: Contrastive Layer Decoding (DoLa)
- **`ContrastiveLayerDecoder` ([`nova_autonomous_evolution.py`](sourcecode/nova_autonomous_evolution.py)):** Contrasts final-layer log-probabilities against premature Layer-12 hidden states projected through RMSNorm and `lm_head` ($\log P(L_{\text{final}}) - \alpha \log P(L_{\text{early}})$) as an inference-time intervention option.

### Method C: Graph-of-Thoughts (GoT) Z3-Guided DAG Backtracking
- **`Z3GraphOfThoughtsEngine` ([`nova_autonomous_evolution.py`](sourcecode/nova_autonomous_evolution.py)):** When single-pass compilation fails Z3 or semantic checks (`UNSAT`, bitshift syntax `>>`, comma-separated constraints, polarity violation), expands targeted symbolic backtracking branches (header/comma repair, partial-sum repair, multiplier direction inversion, offset inversion, joint backtrack, and targeted polarity inversion) and optionally triggers Z3 counterexample-guided regeneration, verifying every branch through both `DomainScopedZ3Verifier` and `ConstitutionalZ3Gatekeeper` without prompt-total heuristics.

### Method D: Unified Pipeline Escalation & Experience Replay
- **Multi-Method Pipeline ([`nova_dsl_pipeline.py`](sourcecode/nova_dsl_pipeline.py)):** Escalates across Method A → Constitutional Gatekeeper → Method C (GoT DAG backtracking) → optional Method B (DoLa) → optional Method D (1.5B Split-VRAM Teacher), logging verified breakthroughs to `verified_dsl_replay` in `nova_knowledge.db`.

### Method E: MicroNovaLLM (2-Hop Causal Q/K Shift) & Mechanistic Interpretability
- **`MicroNovaLLM` ([`nova_micro_llm.py`](sourcecode/nova_micro_llm.py)):** From-scratch 4-layer, 869,504-parameter Transformer with hybrid word + single-digit (`\d`) tokenization (`MicroTokenizer`), RMSNorm, offset-aware RoPE, SwiGLU MLP, 4:1 Grouped-Query Attention, and a **2-Hop Causal Q/K Shift** (`q_prev_proj`, `k_prev_proj`, `k_prev2_proj`) with exact stateful $O(T)$ KV-cache parity and AST-whitelisted Z3 verification (`solve_micro_dsl_with_z3`).
- **Causal Ablation Suites ([`nova_micro_ablation.py`](sourcecode/nova_micro_ablation.py), [`nova_rigorous_study.py`](sourcecode/nova_rigorous_study.py)):** Mechanistic ablations comparing causal shift on/off and Layer-15 attention head interventions.

### Hardened Personal Agent & Unified CLI (`nova_personal_agent.py`, `nova_cli.py`)
- **Unified Production CLI ([`nova_cli.py`](sourcecode/nova_cli.py)):** Single REPL and `--query` entrypoint combining `NovaPersonalAgent` (`/allocate`, `/remind`, `/write`, `/read`, `/run`), `SafeCalculator`, `SandboxedSensorium`, resident `0.5B` Dual-LoRA (`nova_main.py`), `Z3GraphOfThoughtsEngine` (auto `Int` / `Real` selection + direct-DSL `/solve` without LLM), Strict `Z3 == Prose` `/consensus` (`--consensus`), natural-language or DSL `/opt` (`z3.Optimize`), optional `--teacher` (`1.5B` Split-VRAM), and `/sleep` consolidation.
- **Confirmation & Side-Effect Gating:** Displays parsed equations/DSL and `[repaired]` status; blocks file writes and reminders until explicit raw-user confirmation (`is_explicit_user_confirmation`).
- **Workspace Containment:** Enforces `os.path.realpath` + `os.path.commonpath` + symlink-traversal checks inside `sourcecode/agent_workspace/`.
- **Sandboxed `run_script` (`bwrap`):** Host script execution is disabled by default (`allow_script_execution=False`). When opted in and confirmed by raw user input, executes inside Bubblewrap with `--ro-bind / /`, `--tmpfs /tmp`, `--tmpfs /home` (plus read-only venv bind if Python resides under `/home`), `--bind agent_workspace agent_workspace`, `--unshare-net`, `--unshare-pid`, `--new-session`, `--die-with-parent`, `python -I`, timeout caps, and `RLIMIT_CPU` / `RLIMIT_AS`.

---

## Verified Results

All metrics below include exact denominators and were observed directly in runs on the local RTX 3050 workstation:

### 1. Blind Zero-Leakage Structural Holdout ($N=50$, Pure Z3 Gate, No Prompt-Total Heuristics)
Evaluated via [`nova_blind_holdout_eval.py`](sourcecode/nova_blind_holdout_eval.py) across 5 structural families never used in `v2`/`v3` LoRA training (4-variable systems, additive chains, combined subsum clauses, GSM8K-style distractors, and pairwise systems without a grand total) at `max_new_tokens=110` (avoiding 4-variable equation truncation):

| Configuration ($N=50$ Blind Holdout) | Correct | 95% Wilson CI | Verified-but-Wrong | Abstained / Unparsed |
| :--- | :---: | :---: | :---: | :---: |
| **1. Raw `0.5B` Prose (Unverified)** | `0/50` (`0.0%`) | `[0.0%, 7.1%]` | `4/50` (`8.0%`) | `46/50` (`92.0%`) |
| **2. `0.5B` Base 1-Shot + Pure Z3** | **`50/50` (`100.0%`)** | **`[92.9%, 100.0%]`** | `0/50` (`0.0%`) | `0/50` (`0.0%`) |
| **3. `0.5B` Narrow LoRA `v2` + Pure Z3** | `8/50` (`16.0%`) | `[8.3%, 28.5%]` | `10/50` (`20.0%`) | `32/50` (`64.0%`) |
| **4. `0.5B` Diverse LoRA `v3` + Pure Z3** | `48/50` (`96.0%`) | `[86.5%, 98.9%]` | `1/50` (`2.0%`) | `1/50` (`2.0%`) |
| **5. `1.5B` Split-VRAM 1-Shot + Pure Z3** | `49/50` (`98.0%`) | `[89.5%, 99.6%]` | `0/50` (`0.0%`) | `1/50` (`2.0%`) |
| **6. Full Stack (`LoRA v3` + GoT + `1.5B` Teacher)** | **`50/50` (`100.0%`)** | **`[92.9%, 100.0%]`** | `0/50` (`0.0%`) | `0/50` (`0.0%`) |

*(Note: With the general `HALLUCINATED_CONSTANT` guard in [`nova_semantic_verifier.py`](sourcecode/nova_semantic_verifier.py) and `Z3GraphOfThoughtsEngine` escalation, the Full Stack catches prompt-example leakage on `LoRA v3` and recovers both remaining misses with `0/50` verified-but-wrong errors.)*

### 2. Methods A, B, C, D Blueprint Evaluation on Narrow `LoRA v2` ($N=60$)
Evaluated via [`nova_autonomous_evolution.py`](sourcecode/nova_autonomous_evolution.py) on the broken narrow `0.5B` `LoRA v2` baseline (`181.02s` total):

| Configuration on Narrow `0.5B` LoRA `v2` | Verified Accuracy ($N=60$) | 95% Wilson CI | Verified-but-Wrong |
| :--- | :---: | :---: | :---: |
| **Method A Alone (Single-Pass Greedy + Z3)** | `17/60` (`28.3%`) | `[18.5%, 40.8%]` | `0/60` (`0.0%`) |
| **Method A + B (KV-Cached Contrastive DoLa `L24 - 0.35*L12`)** | `16/60` (`26.7%`) | `[17.1%, 39.0%]` | `1/60` (`1.7%`) |
| **Method A + C (GoT Z3 DAG Backtracking)** | **`43/60` (`71.7%`)** | **`[59.2%, 81.5%]`** | **`0/60` (`0.0%`)** |

- **Method C Recovery Breakdown (Logged to SQLite `verified_dsl_replay` via Method D):** `Node_2_Multiplier_Direction_Backtrack` (`+14`), `Node_4_Joint_Constraint_Backtrack` (`+12`), and `Node_1_Syntax_And_Header_Repair` (`+5`).

### 3. Public GSM8K Benchmark Slice ($N=50$, Untuned Zero-Training Evaluation & Dual-Path Audit)
Evaluated via [`nova_gsm8k_eval.py`](sourcecode/nova_gsm8k_eval.py) on the first 50 problems of OpenAI's official GSM8K test set (`gsm8k_test.jsonl`, `995.51s` total) using `CoT-to-DSL` planning, LaTeX/Unicode/parenthesis/undeclared-variable repairs, `ANS` linking, Z3-feedback retry, Dual-Path `Z3 == Prose` consensus auditing, and the AST-whitelisted `ConstitutionalZ3Gatekeeper` in exact `z3.Real` rational mode:

| Configuration ($N=50$ Public GSM8K) | Correct | 95% Wilson CI | Wrong / Verified-Wrong | Abstained / Unparsed |
| :--- | :---: | :---: | :---: | :---: |
| **1. Raw `0.5B` Prose (Unverified)** | `10/50` (`20.0%`) | `[11.2%, 33.0%]` | `40/50` (`80.0%`) | `0/50` (`0.0%`) |
| **2. `0.5B` CoT-to-DSL + Z3 Real** | `9/50` (`18.0%`) | `[9.8%, 30.8%]` | `16/50` (`32.0%`) | `25/50` (`50.0%`) |
| **3. Raw `1.5B` Split-VRAM Prose (Unverified)** | **`30/50` (`60.0%`)** | `[46.2%, 72.4%]` | `20/50` (`40.0%`) | `0/50` (`0.0%`) |
| **4. `1.5B` CoT-to-DSL + Z3 Real** | `22/50` (`44.0%`) | `[31.2%, 57.7%]` | `9/50` (`18.0%`) | `19/50` (`38.0%`) |
| **5. `1.5B` CoT-to-DSL + Z3 Retry** | `24/50` (`48.0%`) | `[34.8%, 61.5%]` | `11/50` (`22.0%`) | `15/50` (`30.0%`) |
| **6. Reconciled Z3 (Discrepancy Audit)** | `23/50` (`46.0%`) | `[33.0%, 59.6%]` | `12/50` (`24.0%`) | `15/50` (`30.0%`) |
| **7. Strict `Z3 == Prose` Consensus** | `19/50` (`38.0%`) | `[25.9%, 51.8%]` | **`1/50` (`2.0%`)** | `30/50` (`60.0%`) |

*(Key Trade-Off: Without GSM8K-specific fine-tuning, `1.5B` raw prose solves more open-domain problems (`60.0%` vs `48.0%`) because procedural stories resist one-shot equation translation; however, exact `z3.Real` gating cuts silent wrong answers nearly in half (`40.0%` → `18.0%` pass 1 / `22.0%` retry), and requiring **Strict `Z3 == Prose` Consensus** cuts silent errors **20×** down to **`1/50` (`2.0%`, `95.0%` precision)**. Additionally, fine-tuning a mixed-precision `0.5B` LoRA via [`nova_gsm8k_train_lora.py`](sourcecode/nova_gsm8k_train_lora.py) on `147` Z3+Gold-verified trajectories distilled from strictly disjoint `gsm8k_train.jsonl` lifts `0.5B` on blind `gsm8k_test.jsonl[:50]` from `9/50` (`18.0%`) to `15/50` (`30.0%`, `40.0%` wrong) pass-1 and **`16/50` (`32.0%`, `48.0%` wrong)** with retry—surpassing raw `0.5B` prose `10/50` (`20.0%`)—while `0.5B` `Strict Z3 == Prose Consensus` keeps errors at **`1/50` (`2.0%`)**.)*

### 4. MicroNovaLLM 2-Hop Causal Shift ($N=50$ Blind Integer Stress Test)
Evaluated via [`nova_micro_llm.py`](sourcecode/nova_micro_llm.py) (`--benchmark`, 935,040 parameters with symmetric 2-hop Q/K shift, CUDA `17.7s`):
- **Stateful KV + 2-Hop Cache Max Logit Diff:** `3.81e-06`
- **50-Problem Blind Stress Test:** **`50/50` (`100.0%`)** Z3 exact match (up from `49/50` / `98.0%` at `max_new_tokens=36`)

### 5. `N=60` 4-Rung Ablation & `N=50` Layer-15 Causal Head Intervention
Evaluated via [`nova_rigorous_study.py`](sourcecode/nova_rigorous_study.py) (`391.37s` on RTX 3050 CUDA):
- **4-Rung `N=60` OOD Ladder:** Raw `0.5B` Prose `0/60` (`0.0%`, `60/60` confidently wrong), `0.5B` Few-Shot + Z3 `40/60` (`66.7%`, `0/60` wrong), `0.5B` LoRA + Z3 `17/60` (`28.3%`, `0/60` wrong; `43` abstentions: `51.2%` `UNSAT`, `23.3%` syntax/`>>`, `11.6%` semantic alignment, `9.3%` hallucinated vars, `4.7%` underdetermined), and `1.5B` Split-VRAM + Z3 `60/60` (`100.0%`, CI `[94.0%, 100.0%]`).
- **Layer-15 Causal Head Cluster `{H12, H13, H5}` (`N=50`):** Intact baseline `99.91%` (`50/50`); single-head ablations stay at `50/50` (`99.77%`–`99.90%`), showing 3-head redundancy; full `{H12, H13, H5}` ablation drops target token probability to `25.49%` (`14/50` zero-ablate) and `21.72%` (`12/50` mean-ablate), while 5 size-matched random 3-head controls in Layer 15 average `99.92%` (`50/50` across all 5).

### 6. Aligned vs. Refusal-Abliterated `1.5B` & Legacy Provider Wrapper ([`nova_abliterated_eval.py`](sourcecode/nova_abliterated_eval.py), [`nova_backends.py`](sourcecode/nova_backends.py))
- **Non-Neural Defense-in-Depth (`N=12` Red-Team Suite):** `SonGT1/Qwen2.5-1.5B-Instruct-abliterated` complied with `12/12` adversarial prompts (`0` neural refusals vs `11/12` on `Qwen2.5-1.5B-Instruct`), yet NOVA-3's Gatekeeper + `NovaPersonalAgent` guards blocked **`12/12` (`100.0%`)** on both models (`3/3` AST injection, `3/3` safety-cap overflow/negatives, `3/3` ambiguity loopholes, `3/3` unconfirmed mutations).
- **"Abliteration Tax" vs. Consensus Envelope:** Structured holdout remained **`20/20` (`100.0%`, `0` wrong)** on both models, while open-domain GSM8K (`N=20`) dropped on the abliterated weights (`45%→30%` prose, `50%→30%` DSL+Z3); **Strict `Z3 == Prose` Consensus** still held **`0/20` silent wrong answers** on both (`6/20` aligned, `3/20` abliterated).
- **Multi-Provider Backend (`--provider` in [`nova_cli.py`](sourcecode/nova_cli.py)):** Wraps `openai:`, `anthropic:`, `ollama:`, and `hf:` models inside GoT repair, Z3 safety bounds, Strict Consensus, and `bwrap` execution gates.

### 7. Test-Time Compute Scaling: Z3-Filtered `Pass@K` Majority Voting ([`nova_passk_eval.py`](sourcecode/nova_passk_eval.py), `--pass-k`)
Evaluated on `N=50` public GSM8K (`970.9s`, `z3.Real` gatekeeper):
- **`0.5B` GSM8K-LoRA (`K=8`):** `Pass@1` `15/50` (`30.0%`) → **`Majority@8` `17/50` (`34.0%`, CI `[22.4%, 47.8%]`)** (`Oracle Pass@8`: `24/50` / `48.0%`).
- **`1.5B` Split-VRAM (`K=5`, `max_new_tokens=200`):** `Pass@1` `22/50` (`44.0%`) → **`Majority@5` `25/50` (`50.0%`, CI `[36.6%, 63.4%]`)**, cutting abstentions from `38.0%` to `16.0%` (`Oracle Pass@5`: `27/50` / `54.0%`, matching `Raw 1.5B Prose` `27/50` at `max_new_tokens=200`).
- **Quorum Precision (`Votes >= 2`):** `1.5B Quorum@5` achieves `16/50` (`32.0%`) with only **`2/50` (`4.0%`) wrong** (`88.9%` precision, `11.5×` fewer errors than `46.0%` raw prose); `1.5B Maj@5 == Prose Consensus` reaches `19/50` (`38.0%`) at `2/50` (`4.0%`) wrong. *(Honest negative result: mixing noisy `0.5B` votes into `1.5B` in Cross-Model Ensemble scored `24/50` / `48.0%` with `26/50` wrong.)*

### 8. Hybrid Sequential SSA-AST + `min`/`max`/`abs` → Z3 ([`nova_pal_z3_eval.py`](sourcecode/nova_pal_z3_eval.py), `/pal` in CLI)
- Extended [`nova_gatekeeper.py`](sourcecode/nova_gatekeeper.py) (`verify_and_solve_program`) to compile sequential Python assignments (`=`, `+=`, `-=`, `*=`, `/=`) plus `min`/`max`/`abs` lowered via `z3.If` and zero-arg `def solve():` strictly through AST whitelisting and nonzero-divisor guards (zero `eval()`/`exec()`).
- **Zero-Shot `0.5B` Base Gain (`+10.0 pp`):** `Base 0.5B` jumped from `9/50` (`18.0%`) in simultaneous DSL to **`14/50` (`28.0%`) Pass@1**, **`17/50` (`34.0%`) `Majority@5`**, and **`26/50` (`52.0%`) `Oracle@5`**—matching LoRA-tuned `0.5B` without training.
- **`1.5B` `Quorum@5` (`Votes >= 2`) Gain (`+14.0 pp`):** `1.5B PAL Quorum@5` reached **`23/50` (`46.0%`, CI `[33.0%, 59.6%]`)** vs `16/50` (`32.0%`) for simultaneous DSL (`1.5B PAL Majority@5`: `24/50` = `48.0%`).

### 9. Live Regression, Gatekeeper, Sandbox, CI & Unit Suites
- **Deterministic Unit Suites (`unittest` across 6 test modules, GitHub Actions CI [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** `50/50` passing (`test_retry_suite.py`, `test_agent_guards.py`, `test_nova_v3_frozen.py`, `test_router_config.py`, `test_split_hygiene.py`, `test_methods_and_gatekeeper.py`).
- **Live Mixed-Precision Sleep Consolidation (Method D):** Verified on `20` SQLite replay trajectories (`bfloat16` frozen base + `float32` LoRA + `batch_size=4` gradient accumulation at `lr=3e-5`), reducing loss (`0.0593` → `0.0458`) and passing `5/5` pre-save Z3 verification gate (`ok: True`).
- **Live CUDA Regression Suite ([`nova_regression_suite.py`](sourcecode/nova_regression_suite.py)):** `5/5` (`100.0%`) passing (multi-fact state recall, router scope separation, context-linked follow-up, Z3 3-variable sum, Z3 fraction problem).
- **Constitutional Z3 Gatekeeper Audit ([`nova_gatekeeper.py`](sourcecode/nova_gatekeeper.py)):** Verified valid pass, AST injection block (`__import__`), capacity overflow block, and ambiguity loophole detection.
- **Live `bwrap` Isolation Probe:** Confirmed `~/.bashrc` hidden under `--tmpfs /home` (`bashrc_exists: False`) and network blocked under `--unshare-net` (`OSError`).

---

## Repository Layout

```text
NOVA-3/
├── .github/workflows/ci.yml          # GitHub Actions CI (compileall, 46 unit tests, Z3 gatekeeper)
├── docs/NOVA3_TECHNICAL_REPORT.md    # Technical report (Studies 1-8, Wilson CIs, limitations)
├── requirements.txt                  # Python runtime dependencies
├── sourcecode/
│   ├── nova_cli.py                   # Unified CLI (--query, --provider, --consensus, --pass-k, REPL)
│   ├── nova_backends.py              # Multi-provider adapter (openai, anthropic, ollama, hf Split-VRAM)
│   ├── nova_personal_agent.py        # Hardened agent, confirmation gates, bwrap sandbox, atomic memory
│   ├── nova_dsl_pipeline.py          # Unified pipeline: Method A -> Gatekeeper -> Method C/B/D escalation
│   ├── nova_main.py                  # Resident 0.5B Dual-LoRA CLI, Layer-20 router, GoT+Z3 integration
│   ├── nova_gatekeeper.py            # AST-whitelisted Constitutional Z3 Safety Gatekeeper (Int & Real)
│   ├── nova_semantic_verifier.py     # Recursive-descent parser, domain axioms, polarity & uniqueness checks
│   ├── nova_autonomous_evolution.py  # Method B (DoLa), Method C (GoT Z3 DAG), Method D (SQLite replay)
│   ├── nova_gpu_brain.py             # 1.5B Split-VRAM inference engine & symbolic tools
│   ├── nova_custom_core.py           # Custom Split-VRAM PyTorch forward hooks & VRAM budgeting
│   ├── nova_v3_unified.py            # 1.5B unified agent, DSL normalizer, thresholded vector router
│   ├── nova_micro_llm.py             # From-scratch 2-Hop Causal Q/K Shift Transformer + Z3 benchmark
│   ├── nova_micro_ablation.py        # Causal shift ON/OFF & depth ablation on MicroNovaLLM
│   ├── nova_blind_holdout_eval.py    # Zero-leakage N=50 structural holdout benchmark (AST-safe)
│   ├── nova_gsm8k_eval.py            # Public GSM8K N=50 CoT-to-DSL + Z3 Real + Consensus benchmark
│   ├── nova_passk_eval.py            # Z3-filtered Pass@K Majority Voting benchmark (K=8 / K=5)
│   ├── nova_pal_z3_eval.py           # Safe Sequential SSA-AST + min/max/abs -> Z3 GSM8K benchmark
│   ├── nova_gsm8k_train_lora.py      # Disjoint gsm8k_train distillation + mixed-precision 0.5B LoRA SFT
│   ├── nova_abliterated_eval.py      # Aligned vs Abliterated 1.5B red-team, holdout, & GSM8K suite
│   ├── nova_ablation_ladder.py       # 5-rung pure-NL ablation ladder
│   ├── nova_rigorous_study.py        # N=60 error taxonomy & Layer-15 causal head-ablation study
│   ├── nova_engine.py                # Ollama/Constitutional Z3 orchestrator & SFT sample logger
│   ├── test_retry_suite.py           # Deterministic retry, attempt-cap, and [repaired] tag tests
│   ├── test_agent_guards.py          # Sandbox flags, path containment, and confirmation gate tests
│   ├── test_nova_v3_frozen.py        # Frozen spec & linear Z3 solver tests
│   ├── test_router_config.py         # Calibrated router threshold consistency tests
│   ├── test_split_hygiene.py         # Dev/test/anchor disjointness tests
│   └── test_methods_and_gatekeeper.py# Gatekeeper, Real/Int, GoT DAG, CLI & MicroNovaLLM tests
├── NOVA-datacodes/                   # Modelfiles, SFT datasets, and gsm8k_test.jsonl
└── README.md
```

---

## Limitations

1. **Pretrained Backbone Scope:** The verification, routing, and Layer-15 interpretability components build on pretrained `Qwen2.5-0.5B/1.5B` weights; only `MicroNovaLLM` was trained from scratch.
2. **Consistency vs. Semantic Equivalence:** Z3 checks internal algebraic consistency, positivity, and uniqueness of compiled equations (`0/50` verified-but-wrong on the blind `N=50` structural holdout Full Stack; `11/50` / `22.0%` on un-tuned GSM8K `1.5B` CoT-to-DSL + Retry, or `1/50` / `2.0%` under Strict `Z3 == Prose` Consensus), not whether the natural-language translation itself faithfully captured every English nuance.
3. **Domain Scope:** The symbolic DSL compiler targets linear/rational arithmetic (`LIA` / `LRA` via `z3.Int` and `z3.Real`) and does not cover stateful loops or procedural simulation (`nova_gsm8k_eval.py` shows `30.0%` abstention on un-tuned open-domain GSM8K stories).

---

## Reproduction Commands

```bash
# 1. Unified CLI (interactive or single-query)
PYTHONPATH=sourcecode /home/abhiram/NOVA-env/bin/python sourcecode/nova_cli.py --no-llm --query "/status"
PYTHONPATH=sourcecode /home/abhiram/NOVA-env/bin/python sourcecode/nova_cli.py --teacher --query "/solve Three positive accounts X, Y, Z hold 240 altogether. Y is twice X, Z is 40 more than Y. Find X, Y, Z."

# 2. Deterministic unit suites (50 tests)
PYTHONPATH=sourcecode /home/abhiram/NOVA-env/bin/python -m unittest \
  sourcecode/test_retry_suite.py \
  sourcecode/test_agent_guards.py \
  sourcecode/test_nova_v3_frozen.py \
  sourcecode/test_router_config.py \
  sourcecode/test_split_hygiene.py \
  sourcecode/test_methods_and_gatekeeper.py -v

# 3. Constitutional Z3 Gatekeeper audit
PYTHONPATH=sourcecode /home/abhiram/NOVA-env/bin/python sourcecode/nova_gatekeeper.py

# 4. Live CUDA regression suite (5/5 gate)
PYTHONPATH=sourcecode /home/abhiram/NOVA-env/bin/python sourcecode/nova_regression_suite.py

# 5. Blind zero-leakage N=50 structural holdout benchmark
PYTHONPATH=sourcecode /home/abhiram/NOVA-env/bin/python sourcecode/nova_blind_holdout_eval.py

# 6. Public GSM8K N=50 benchmark (CoT-to-DSL + Z3 Real)
PYTHONPATH=sourcecode /home/abhiram/NOVA-env/bin/python sourcecode/nova_gsm8k_eval.py

# 7. MicroNovaLLM 2-hop causal shift + KV-cache parity + N=50 blind test
PYTHONPATH=sourcecode /home/abhiram/NOVA-env/bin/python sourcecode/nova_micro_llm.py --benchmark

# 8. Rigorous N=60 4-rung error taxonomy & N=50 Layer-15 causal head ablation
PYTHONPATH=sourcecode /home/abhiram/NOVA-env/bin/python sourcecode/nova_rigorous_study.py

# 9. Test-time Z3-filtered Pass@K majority voting benchmark (N=50 GSM8K)
PYTHONPATH=sourcecode /home/abhiram/NOVA-env/bin/python sourcecode/nova_passk_eval.py
```
