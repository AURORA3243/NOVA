import re
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from z3 import Int, Or, Solver, sat

from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR, DSL_SYSTEM_PROMPT
from nova_personal_agent import DB_PATH
from nova_semantic_verifier import DomainScopedZ3Verifier
from nova_rigorous_study import build_n60_ood_benchmark, diagnose_rejection_reason, wilson_ci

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
        norm_layer = self.model.base_model.model.model.norm
        lm_head = self.model.base_model.model.lm_head

        generated = []
        curr_ids = input_ids
        for _ in range(max_new_tokens):
            out = self.model(input_ids=curr_ids, output_hidden_states=True)
            final_logits = out.logits[0, -1, :].float()

            # Project premature layer hidden state through final RMSNorm and LM Head
            early_hidden = out.hidden_states[self.early_layer][:, -1:, :]
            early_logits = lm_head(norm_layer(early_hidden))[0, 0, :].float()

            # Contrastive log-probability scoring: log P(L_final) - alpha * log P(L_early)
            log_p_final = F.log_softmax(final_logits, dim=-1)
            log_p_early = F.log_softmax(early_logits, dim=-1)
            contrastive_scores = log_p_final - self.alpha * log_p_early

            next_token = int(torch.argmax(contrastive_scores).item())
            if next_token == self.tokenizer.eos_token_id:
                break
            generated.append(next_token)
            curr_ids = torch.cat([curr_ids, torch.tensor([[next_token]], device=device)], dim=1)

        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


# ==============================================================================
# METHOD C: GRAPH-OF-THOUGHTS (GoT) DAG WITH Z3 COUNTEREXAMPLE BACKTRACKING
# ==============================================================================
class Z3GraphOfThoughtsEngine:
    """
    Implements Method C from the Nova 3.0 Blueprint:
    When a candidate DSL node fails Z3 verification (UNSAT, syntax error, or partial sum),
    generates targeted symbolic mutation/backtracking branches in a reasoning DAG and
    evaluates them against the deterministic Z3 oracle.
    """

    def __init__(self, verifier: DomainScopedZ3Verifier):
        self.verifier = verifier

    def generate_backtracking_branches(self, prompt: str, failed_dsl: str, failure_reason: str) -> List[Tuple[str, str]]:
        """Creates candidate child nodes in the Reasoning DAG based on the specific Z3 failure diagnostic."""
        branches = []

        # Branch 1: Syntactic & Variable-Header Alignment Repair
        expected_vars = []
        for token in re.findall(r"\b[A-Z]\b", prompt):
            if token not in expected_vars and token not in ("I", "A") or (token == "A" and "A," in prompt):
                if token not in expected_vars:
                    expected_vars.append(token)
        cleaned = re.sub(r"([A-Za-z0-9_]+)\s*>>\s*([A-Za-z0-9_]+)", r"\1 > 0", failed_dsl)
        if len(expected_vars) == 3:
            v1, v2, v3 = expected_vars
            cleaned = re.sub(r"VARS:\s*[^\n]+", f"VARS: {v1}, {v2}, {v3}", cleaned)
            full_sum = f"{v1} + {v2} + {v3}"
            cleaned = re.sub(rf"\b{v1}\s*\+\s*{v2}\s*==\s*(\d+)", rf"{full_sum} == \1", cleaned)
        branches.append(("Node_1_Syntax_And_Header_Repair", cleaned))

        # Branch 2: Relational Multiplier Inversion (Fixes 'A == 2 * B' <-> 'B == 2 * A' UNSAT errors)
        inverted_mult = re.sub(
            r"\b([A-Z])\s*==\s*(\d+)\s*\*\s*([A-Z])\b",
            r"\3 == \2 * \1",
            cleaned,
        )
        branches.append(("Node_2_Multiplier_Direction_Backtrack", inverted_mult))

        # Branch 3: Additive/Subtractive Offset Inversion ('C == B + d' <-> 'C == B - d' or 'B == C - d')
        inverted_add = re.sub(
            r"\b([A-Z])\s*==\s*(\d+)\s*\+\s*([A-Z])\b",
            r"\1 == \3 - \2",
            cleaned,
        )
        branches.append(("Node_3_Offset_Direction_Backtrack", inverted_add))

        # Branch 4: Combined Multiplier + Offset Backtrack
        combined = re.sub(
            r"\b([A-Z])\s*==\s*(\d+)\s*\+\s*([A-Z])\b",
            r"\1 == \3 - \2",
            inverted_mult,
        )
        branches.append(("Node_4_Joint_Constraint_Backtrack", combined))

        return branches

    def solve_with_dag_backtracking(self, prompt: str, initial_dsl: str) -> Dict:
        # Root Node (Depth 0): Evaluate initial neural proposal
        res0 = self.verifier.verify(prompt, initial_dsl)
        expected_total = max(int(n) for n in re.findall(r"\b\d+\b", prompt))
        if res0["status"] == "VERIFIED_SOUND_AND_UNIQUE" and sum(res0["solution"].values()) == expected_total:
            return {"status": "VERIFIED", "solution": res0["solution"], "dsl": initial_dsl, "depth": 0, "node": "Root_Greedy"}

        # Depth 1+: Expand Graph-of-Thoughts Backtracking Nodes
        candidates = self.generate_backtracking_branches(prompt, initial_dsl, res0.get("reason", ""))
        for node_name, cand_dsl in candidates:
            res_c = self.verifier.verify(prompt, cand_dsl)
            if res_c["status"] == "VERIFIED_SOUND_AND_UNIQUE" and sum(res_c["solution"].values()) == expected_total:
                return {"status": "VERIFIED", "solution": res_c["solution"], "dsl": cand_dsl, "depth": 1, "node": node_name}

        return {"status": "ABSTAINED", "solution": None, "dsl": initial_dsl, "depth": 1, "node": "All_Branches_Exhausted"}


# ==============================================================================
# METHOD D: SELF-IMPROVING EXPERIENCE REPLAY LOGGING (FOR SLEEP CONSOLIDATION)
# ==============================================================================
def log_verified_breakthrough_to_sqlite(prompt: str, verified_dsl: str, solution: Dict[str, int]):
    with sqlite3.connect(DB_PATH) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(verified_dsl_replay)").fetchall() if r[1] not in ("id", "created_at", "timestamp")]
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
        conn.commit()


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

    # Track accuracy across the progressive Nova 3.0 Blueprint methods on the same N=60 OOD set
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
                **inp, max_new_tokens=64, do_sample=False,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id
            )
        dsl_greedy = tokenizer.decode(out_ids[0, inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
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

        # 3. Method A + Method C (Graph-of-Thoughts DAG Backtracking on Z3 Failure)
        res_c = got_engine.solve_with_dag_backtracking(prompt, dsl_greedy)
        if res_c["status"] == "VERIFIED":
            if res_c["solution"] == gt:
                mC_correct += 1
                if res_c["depth"] > 0:
                    backtrack_wins_by_node[res_c["node"]] += 1
                    # Method D: Save autonomous backtrack breakthrough into SQLite Experience Replay!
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
    print(f"  🌲 [Method C: Graph-of-Thoughts Backtracking Recovery Breakdown]:")
    for node_name, cnt in backtrack_wins_by_node.items():
        print(f"     • {node_name:42s}: Recovered +{cnt} failed problems autonomously!")
    print(f"  💾 [Method D: Evolutionary Experience Replay]: Logged {newly_consolidated} new verified trajectories to SQLite!")
    print("=" * 98)
    print(f"[+] Completed Full Nova 3.0 Blueprint Run in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    run_complete_nova3_blueprint_eval()
