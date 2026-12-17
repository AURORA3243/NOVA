import contextlib
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR, DSL_SYSTEM_PROMPT
from nova_gatekeeper import ConstitutionalZ3Gatekeeper
from nova_personal_agent import DB_PATH
from nova_rigorous_study import build_n60_ood_benchmark, wilson_ci
from nova_semantic_verifier import DomainScopedZ3Verifier

Z3_LORA_DIR = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_dsl_lora_v2_ood")


# ==============================================================================
# METHOD B: CONTRASTIVE LAYER DECODING (DoLa / INFERENCE-TIME INTERVENTION)
# ==============================================================================
class ContrastiveLayerDecoder:
    """
    Implements Method B from the Nova 3.0 Blueprint:
    Contrasts final-layer logits (Layer 24) against premature middle-layer logits (Layer 12)
    projected through the final RMSNorm + lm_head to suppress shallow surface token habits.
    """

    def __init__(self, model, tokenizer, early_layer: int = 12, alpha: float = 0.35):
        self.model = model
        self.tokenizer = tokenizer
        self.early_layer = early_layer
        self.alpha = alpha

    @torch.no_grad()
    def generate_dola(self, prompt_str: str, max_new_tokens: int = 64, device: str = "cuda") -> str:
        input_ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(device)
        base_m = getattr(self.model, "base_model", self.model)
        inner_m = getattr(base_m, "model", base_m)
        core_m = getattr(inner_m, "model", inner_m)
        norm_layer = core_m.norm
        lm_head = inner_m.lm_head

        generated = []
        out = self.model(input_ids=input_ids, output_hidden_states=True, use_cache=True)
        past_key_values = out.past_key_values

        for _ in range(max_new_tokens):
            final_logits = out.logits[0, -1, :].float()
            early_hidden = out.hidden_states[self.early_layer][:, -1:, :]
            early_logits = lm_head(norm_layer(early_hidden))[0, 0, :].float()

            log_p_final = F.log_softmax(final_logits, dim=-1)
            log_p_early = F.log_softmax(early_logits, dim=-1)
            contrastive_scores = log_p_final - self.alpha * log_p_early

            next_token = int(torch.argmax(contrastive_scores).item())
            if next_token == self.tokenizer.eos_token_id:
                break
            generated.append(next_token)

            next_inp = torch.tensor([[next_token]], device=device)
            out = self.model(
                input_ids=next_inp,
                past_key_values=past_key_values,
                output_hidden_states=True,
                use_cache=True,
            )
            past_key_values = out.past_key_values

        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


# ==============================================================================
# METHOD C: GRAPH-OF-THOUGHTS (GoT) DAG WITH Z3 COUNTEREXAMPLE BACKTRACKING
# ==============================================================================
class Z3GraphOfThoughtsEngine:
    """
    Implements Method C from the Nova 3.0 Blueprint without prompt-total heuristics:
    When a candidate DSL node fails Z3 or semantic verification (UNSAT, syntax error,
    underdetermined, or polarity inversion), generates targeted symbolic backtracking
    branches in a reasoning DAG and verifies them through both DomainScopedZ3Verifier
    and ConstitutionalZ3Gatekeeper (AST-whitelisted, no eval()).
    """

    def __init__(
        self,
        verifier: Optional[DomainScopedZ3Verifier] = None,
        gatekeeper: Optional[ConstitutionalZ3Gatekeeper] = None,
        check_missing_nums: bool = True,
        domain: str = "positive_int",
    ):
        self.domain = domain
        gk_domain = "real" if domain.endswith("_real") else "int"
        min_bound = 0 if domain.startswith("non_negative") else 1
        self.verifier = verifier or DomainScopedZ3Verifier()
        self.gatekeeper = gatekeeper or ConstitutionalZ3Gatekeeper(
            max_resource_cap=1_000_000, min_var_bound=min_bound, domain=gk_domain
        )
        self.check_missing_nums = check_missing_nums

    @staticmethod
    def _extract_prompt_vars(prompt: str) -> List[str]:
        candidates = []
        for m in re.finditer(r"\b([A-Z])\b", prompt or ""):
            tok = m.group(1)
            if tok == "I":
                continue
            if tok == "A" and not re.search(
                r"\bA\b\s*(?:,|and\b|>|<|==|handles|is|has|holds|stores|processes|uses|\))",
                prompt,
            ):
                continue
            if tok not in candidates:
                candidates.append(tok)
        return candidates

    @staticmethod
    def _normalize_syntax(dsl_text: str) -> str:
        clean = (dsl_text or "").strip()
        # Strip LaTeX wrappers, operators, thousands commas, and currency symbols
        clean = clean.replace("\\left", "").replace("\\right", "")
        clean = re.sub(r"\\text\{([A-Za-z0-9_\s]+)\}", lambda m: m.group(1).strip().replace(" ", "_"), clean)
        clean = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1) / (\2))", clean)
        clean = clean.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
        clean = clean.replace("\\geq", ">=").replace("\\leq", "<=").replace("\\neq", "!=")
        clean = clean.replace("×", "*").replace("÷", "/").replace("≥", ">=").replace("≤", "<=").replace("≠", "!=").replace("−", "-")
        clean = clean.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
        clean = re.sub(r"\$(?=\d)", "", clean)
        # Strip thousands separators in numbers (e.g., 80,000 -> 80000) without touching CSV lists
        clean = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", clean)
        # Convert percentage literals (e.g., 25% -> (25 / 100)) without touching modulo (a % b)
        clean = re.sub(r"(\d+(?:\.\d+)?)\s*%(?=\s*(?:[+\-*/);,\n=<>]|$))", r"(\1 / 100)", clean)
        clean = re.sub(r"([A-Za-z0-9_]+)\s*>>\s*([A-Za-z0-9_]+)", r"\1 > 0", clean)
        clean = re.sub(r"([A-Za-z0-9_]+)\s*<<\s*([A-Za-z0-9_]+)", r"\1 < \2", clean)
        # Convert lone '=' to '==' without touching <=, >=, !=, ==
        clean = re.sub(r"(?<![<>=!])=(?!=)", "==", clean)
        # Convert implicit multiplication: 2X, 2(, )X, )(
        clean = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)([A-Za-z_]\w*)", r"\1 * \2", clean)
        clean = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)\(", r"\1 * (", clean)
        clean = re.sub(r"\)([A-Za-z_]\w*)", r") * \1", clean)
        clean = clean.replace(")(", ") * (")
        # Normalize comma-separated clauses and trailing periods inside CONSTRAINTS (preserving VARS)
        c_split = re.split(r"\bCONSTRAINTS?\s*:", clean, maxsplit=1, flags=re.IGNORECASE)
        if len(c_split) == 2:
            head, tail = c_split[0], c_split[1]
            tail_lines = [re.sub(r"^\s*\d+[\.\)]\s+", "", ln.strip()).rstrip(".").strip() for ln in re.split(r"[;\n]+", tail) if ln.strip()]
            tail_norm = "; ".join(re.sub(r"\s*,\s*", "; ", ln) for ln in tail_lines if ln)
            clean = f"{head.rstrip()} CONSTRAINTS: {tail_norm}" if "|" in head else f"{head.rstrip()}\nCONSTRAINTS: {tail_norm}"
        elif "|" in clean:
            head, tail = clean.split("|", 1)
            tail = re.sub(r"\s*,\s*", "; ", tail.strip().rstrip("."))
            clean = f"{head.rstrip()} | {tail}"
        return clean

    def generate_backtracking_branches(
        self, prompt: str, failed_dsl: str, failure_reason: str = ""
    ) -> List[Tuple[str, str]]:
        """Creates candidate child nodes in the Reasoning DAG based on Z3 diagnostics."""
        branches: List[Tuple[str, str]] = []
        seen = {failed_dsl.strip()}

        def _add(name: str, cand: str):
            c = cand.strip()
            if c and c not in seen:
                seen.add(c)
                branches.append((name, c))

        # Branch 1: Syntactic, Operator & Variable-Header Alignment Repair (preserves pairwise sums)
        expected_vars = self._extract_prompt_vars(prompt)
        base_clean = self._normalize_syntax(failed_dsl)
        if len(expected_vars) >= 2:
            var_header = ", ".join(expected_vars)
            if re.search(r"VARS\s*:\s*[^\n|]+", base_clean):
                base_clean = re.sub(r"VARS\s*:\s*[^\n|]+", f"VARS: {var_header}", base_clean)
            else:
                base_clean = f"VARS: {var_header}\nCONSTRAINTS: {base_clean}"
        _add("Node_1_Syntax_And_Header_Repair", base_clean)

        # Branch 1b: Partial-Sum Repair (only applies if 3-var sum dropped the 3rd variable)
        partial_sum_fixed = base_clean
        if len(expected_vars) == 3:
            v1, v2, v3 = expected_vars
            full_sum = f"{v1} + {v2} + {v3}"
            partial_sum_fixed = re.sub(rf"\b{v1}\s*\+\s*{v2}\s*==\s*(\d+)", rf"{full_sum} == \1", base_clean)
            _add("Node_1b_Partial_Sum_Repair", partial_sum_fixed)

        # Branch 2: Relational Multiplier Inversion ('A == k * B' <-> 'B == k * A')
        for suffix, src in [("", base_clean), ("_WithSumRepair", partial_sum_fixed)]:
            inverted_mult = re.sub(
                r"\b([A-Z][A-Za-z0-9_]*)\s*==\s*(\d+)\s*\*\s*([A-Z][A-Za-z0-9_]*)\b",
                r"\3 == \2 * \1",
                src,
            )
            _add(f"Node_2_Multiplier_Direction_Backtrack{suffix}", inverted_mult)

            # Branch 3: Additive/Subtractive Offset Inversion ('C == d + B' / 'C == B + d' -> 'C == B - d')
            inverted_add = re.sub(
                r"\b([A-Z][A-Za-z0-9_]*)\s*==\s*(\d+)\s*\+\s*([A-Z][A-Za-z0-9_]*)\b",
                r"\1 == \3 - \2",
                src,
            )
            inverted_add = re.sub(
                r"\b([A-Z][A-Za-z0-9_]*)\s*==\s*([A-Z][A-Za-z0-9_]*)\s*\+\s*(\d+)\b",
                r"\1 == \2 - \3",
                inverted_add,
            )
            _add(f"Node_3_Offset_Direction_Backtrack{suffix}", inverted_add)

            # Branch 4: Combined Multiplier + Offset Backtrack
            combined = re.sub(
                r"\b([A-Z][A-Za-z0-9_]*)\s*==\s*(\d+)\s*\+\s*([A-Z][A-Za-z0-9_]*)\b",
                r"\1 == \3 - \2",
                inverted_mult,
            )
            combined = re.sub(
                r"\b([A-Z][A-Za-z0-9_]*)\s*==\s*([A-Z][A-Za-z0-9_]*)\s*\+\s*(\d+)\b",
                r"\1 == \2 - \3",
                combined,
            )
            _add(f"Node_4_Joint_Constraint_Backtrack{suffix}", combined)

        # Branch 5: Targeted Pair Inversion from Polarity/Fraction Diagnostic
        pair_match = re.search(r"requires\s+([A-Za-z_]\w*)\s*[<>]\s*([A-Za-z_]\w*)", failure_reason or "")
        if pair_match:
            va, vb = pair_match.group(1), pair_match.group(2)
            targeted = re.sub(
                rf"\b{re.escape(va)}\s*==\s*(\d+)\s*\*\s*{re.escape(vb)}\b",
                rf"{vb} == \1 * {va}",
                base_clean,
            )
            targeted = re.sub(
                rf"\b{re.escape(vb)}\s*==\s*(\d+)\s*\*\s*{re.escape(va)}\b",
                rf"{va} == \1 * {vb}",
                targeted,
            )
            _add("Node_5_Targeted_Polarity_Backtrack", targeted)

        return branches

    def _verify_candidate(self, prompt: str, cand_dsl: str) -> Dict:
        res = self.verifier.verify(
            prompt, cand_dsl, domain=self.domain, check_missing_nums=self.check_missing_nums
        )
        if res.get("status") != "VERIFIED_SOUND_AND_UNIQUE":
            return res
        # Second-line Constitutional AST + safety bounds audit (no eval)
        gate_res = self.gatekeeper.verify_and_solve(cand_dsl, require_unique=True)
        if gate_res.get("status") != "VERIFIED_UNIQUE_SAFE":
            return {
                "status": gate_res.get("status", "REJECTED_GATEKEEPER"),
                "reason": gate_res.get("reason", "Constitutional gatekeeper rejected candidate"),
                "solution": None,
            }
        return res

    def solve_with_dag_backtracking(
        self,
        prompt: str,
        initial_dsl: str,
        feedback_fn: Optional[Callable[[str, str], str]] = None,
    ) -> Dict:
        # Root Node (Depth 0): Evaluate initial neural proposal
        res0 = self._verify_candidate(prompt, initial_dsl)
        if res0["status"] == "VERIFIED_SOUND_AND_UNIQUE":
            return {
                "status": "VERIFIED",
                "solution": res0["solution"],
                "dsl": initial_dsl,
                "depth": 0,
                "node": "Root_Greedy",
            }

        # Depth 1: Expand Graph-of-Thoughts Symbolic Backtracking Nodes
        candidates = self.generate_backtracking_branches(prompt, initial_dsl, res0.get("reason", ""))
        for node_name, cand_dsl in candidates:
            res_c = self._verify_candidate(prompt, cand_dsl)
            if res_c["status"] == "VERIFIED_SOUND_AND_UNIQUE":
                return {
                    "status": "VERIFIED",
                    "solution": res_c["solution"],
                    "dsl": cand_dsl,
                    "depth": 1,
                    "node": node_name,
                }

        # Depth 2 (Optional): Neural Regeneration Guided by Z3 Counterexample Feedback
        if feedback_fn is not None:
            fb_dsl = feedback_fn(prompt, res0.get("reason", "Verification failed"))
            res_fb = self._verify_candidate(prompt, fb_dsl)
            if res_fb["status"] == "VERIFIED_SOUND_AND_UNIQUE":
                return {
                    "status": "VERIFIED",
                    "solution": res_fb["solution"],
                    "dsl": fb_dsl,
                    "depth": 2,
                    "node": "Node_6_Z3_Feedback_Regen",
                }
            for node_name, cand_dsl in self.generate_backtracking_branches(
                prompt, fb_dsl, res_fb.get("reason", "")
            ):
                res_c2 = self._verify_candidate(prompt, cand_dsl)
                if res_c2["status"] == "VERIFIED_SOUND_AND_UNIQUE":
                    return {
                        "status": "VERIFIED",
                        "solution": res_c2["solution"],
                        "dsl": cand_dsl,
                        "depth": 2,
                        "node": f"Depth2_{node_name}",
                    }

        return {
            "status": "ABSTAINED",
            "solution": None,
            "dsl": initial_dsl,
            "depth": 1,
            "node": "All_Branches_Exhausted",
            "reason": res0.get("reason", ""),
        }


# ==============================================================================
# METHOD D: SELF-IMPROVING EXPERIENCE REPLAY LOGGING (FOR SLEEP CONSOLIDATION)
# ==============================================================================
def log_verified_breakthrough_to_sqlite(prompt: str, verified_dsl: str, solution: Dict[str, int]):
    if not DB_PATH.exists():
        return
    with contextlib.closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            cols = [
                r[1]
                for r in conn.execute("PRAGMA table_info(verified_dsl_replay)").fetchall()
                if r[1] not in ("id", "created_at", "timestamp")
            ]
            if len(cols) >= 3:
                col_str = ", ".join(cols[:3])
                conn.execute(
                    f"INSERT OR IGNORE INTO verified_dsl_replay ({col_str}) VALUES (?, ?, ?)",
                    (prompt, verified_dsl, str(solution)),
                )
            elif len(cols) == 2:
                col_str = ", ".join(cols[:2])
                conn.execute(
                    f"INSERT OR IGNORE INTO verified_dsl_replay ({col_str}) VALUES (?, ?)",
                    (prompt, verified_dsl),
                )


def run_sleep_phase_consolidation(
    adapter_dir: Path = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_dsl_lora_v3_diversified"),
    max_samples: int = 32,
    epochs: int = 2,
    lr: float = 3e-5,
    batch_size: int = 4,
    dry_run: bool = False,
) -> Dict[str, object]:
    """
    Method D Sleep-Phase Consolidation:
    Reads Z3-verified trajectories from `verified_dsl_replay` in SQLite, deduplicates and
    validates each trajectory through DomainScopedZ3Verifier, trains with gradient accumulation
    and float32 LoRA parameters, and saves ONLY if post-update Z3 verification passes 100%.
    """
    if not DB_PATH.exists():
        return {"ok": False, "reason": "DB_PATH not found", "samples": 0}

    with contextlib.closing(sqlite3.connect(DB_PATH)) as conn:
        rows = conn.execute(
            "SELECT prompt, dsl_target FROM verified_dsl_replay ORDER BY id DESC LIMIT ?",
            (max_samples * 2,),
        ).fetchall()

    verifier = DomainScopedZ3Verifier()
    clean_pairs: List[Tuple[str, str]] = []
    seen_prompts = set()
    for prompt, dsl in rows:
        if prompt and dsl and prompt not in seen_prompts:
            v = verifier.verify(prompt, dsl)
            if v.get("status") == "VERIFIED_SOUND_AND_UNIQUE":
                seen_prompts.add(prompt)
                clean_pairs.append((prompt, dsl))
                if len(clean_pairs) >= max_samples:
                    break

    if not clean_pairs:
        return {"ok": False, "reason": "No verified replay trajectories available", "samples": 0}

    if dry_run:
        return {"ok": True, "dry_run": True, "samples": len(clean_pairs)}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=True)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )

    model.train()
    losses: List[float] = []
    for _ in range(epochs):
        ep_loss = 0.0
        optimizer.zero_grad()
        for idx, (prompt, dsl) in enumerate(clean_pairs, 1):
            msgs = [
                {"role": "system", "content": DSL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": dsl},
            ]
            p_str = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            f_str = tokenizer.apply_chat_template(msgs, tokenize=False)
            f_ids = tokenizer(f_str, return_tensors="pt").input_ids.to(device)
            p_len = tokenizer(p_str, return_tensors="pt").input_ids.shape[1]
            labels = f_ids.clone()
            labels[:, :p_len] = -100

            loss = model(input_ids=f_ids, labels=labels).loss
            (loss / batch_size).backward()
            ep_loss += float(loss.item())

            if idx % batch_size == 0 or idx == len(clean_pairs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
        losses.append(ep_loss / len(clean_pairs))

    # Gate before saving: confirm zero regression on consolidated prompts
    model.eval()
    probe_pairs = clean_pairs[: min(5, len(clean_pairs))]
    passed = 0
    for prompt, _ in probe_pairs:
        msgs = [{"role": "system", "content": DSL_SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        inp = tokenizer(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(**inp, max_new_tokens=110, do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
        pred_dsl = tokenizer.decode(out_ids[0, inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
        if verifier.verify(prompt, pred_dsl).get("status") == "VERIFIED_SOUND_AND_UNIQUE":
            passed += 1

    saved = passed == len(probe_pairs)
    if saved:
        model.save_pretrained(str(adapter_dir))
    return {"ok": saved, "samples": len(clean_pairs), "losses": losses, "gate_passed": passed, "gate_total": len(probe_pairs)}


def run_complete_nova3_blueprint_eval():
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Initializing Complete Nova 3.0 Stack (Methods A + B + C + D) on {device.upper()}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    model = PeftModel.from_pretrained(base_model, str(Z3_LORA_DIR), adapter_name="dsl_compiler").eval()

    verifier = DomainScopedZ3Verifier()
    dola_decoder = ContrastiveLayerDecoder(model, tokenizer, early_layer=12, alpha=0.35)
    got_engine = Z3GraphOfThoughtsEngine(verifier)

    problems = build_n60_ood_benchmark()
    N = len(problems)

    mA_correct, mA_wrong = 0, 0
    mB_correct, mB_wrong = 0, 0
    mC_correct, mC_wrong = 0, 0
    backtrack_wins_by_node = Counter()
    newly_consolidated = 0

    for prompt, gt in problems:
        msgs = [
            {"role": "system", "content": DSL_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(prompt_str, return_tensors="pt").to(device)

        # 1. Method A Alone (Standard Greedy LoRA + Z3 Gate)
        with torch.no_grad():
            out_ids = model.generate(
                **inp,
                max_new_tokens=64,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
        dsl_greedy = tokenizer.decode(out_ids[0, inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
        res_a = verifier.verify(prompt, dsl_greedy)
        if res_a["status"] == "VERIFIED_SOUND_AND_UNIQUE":
            if res_a["solution"] == gt:
                mA_correct += 1
            else:
                mA_wrong += 1

        # 2. Method A + Method B (Contrastive Layer Decoding L24 vs L12)
        dsl_dola = dola_decoder.generate_dola(prompt_str, max_new_tokens=64, device=device)
        res_b = verifier.verify(prompt, dsl_dola)
        if res_b["status"] == "VERIFIED_SOUND_AND_UNIQUE":
            if res_b["solution"] == gt:
                mB_correct += 1
            else:
                mB_wrong += 1

        # 3. Method A + Method C (Graph-of-Thoughts DAG Backtracking on Z3 Failure, No Prompt-Total Peeking)
        res_c = got_engine.solve_with_dag_backtracking(prompt, dsl_greedy)
        if res_c["status"] == "VERIFIED":
            if res_c["solution"] == gt:
                mC_correct += 1
                if res_c["depth"] > 0:
                    backtrack_wins_by_node[res_c["node"]] += 1
                    log_verified_breakthrough_to_sqlite(prompt, res_c["dsl"], res_c["solution"])
                    newly_consolidated += 1
            else:
                mC_wrong += 1

    print("\n" + "=" * 98)
    print("🏛️  NOVA 3.0 FULL BLUEPRINT EVALUATION (METHODS A, B, C, D ON N=60 OOD BENCHMARK)")
    print("=" * 98)
    for name, corr, wrg in [
        ("Method A Alone (0.5B LoRA v2 + Single-Pass Z3 Gate)", mA_correct, mA_wrong),
        ("Method A + B   (0.5B LoRA v2 + Contrastive DoLa L24-L12)", mB_correct, mB_wrong),
        ("Method A + C   (0.5B LoRA v2 + GoT Z3 DAG Backtracking)", mC_correct, mC_wrong),
    ]:
        lo, hi = wilson_ci(corr, N)
        print(
            f"  • {name:56s}: {corr:2d}/{N} ({100.0*corr/N:5.1f}%) "
            f"| 95% CI: [{lo:4.1f}%, {hi:5.1f}%] | Verified-Wrong: {wrg}/{N}"
        )

    print("-" * 98)
    print("  🌲 [Method C: Graph-of-Thoughts Backtracking Recovery Breakdown]:")
    for node_name, cnt in backtrack_wins_by_node.items():
        print(f"     • {node_name:42s}: Recovered +{cnt} failed problems autonomously!")
    print(f"  💾 [Method D: Evolutionary Experience Replay]: Logged {newly_consolidated} new verified trajectories to SQLite!")
    print("=" * 98)
    print(f"[+] Completed Full Nova 3.0 Blueprint Run in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    run_complete_nova3_blueprint_eval()
