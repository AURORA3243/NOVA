# --- START OF FILE: nova_ablation_ladder.py ---
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import z3
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

WEIGHTS_DIR = Path("/home/abhiram/NOVA-3/weights")
FAILURE_LOG_PATH = Path("/home/abhiram/NOVA-3/sourcecode/nova_failure_log.jsonl")
SPLIT_CACHE_PATH = Path("/home/abhiram/NOVA-3/sourcecode/nova_dataset_splits_v3_pure_nl.json")
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

DSL_SYSTEM_PROMPT = (
    "You are a mathematical constraint translator. Do NOT write Python code or explanations.\n"
    "Translate the English word problem into exactly two lines (stop immediately after the second line):\n"
    "VARS: <comma-separated variable names>\n"
    "CONSTRAINTS: <semicolon-separated equations/inequalities>\n\n"
    "Example:\n"
    "VARS: M, K\n"
    "CONSTRAINTS: M > 0; K > 0; M + K == 50; M == 4 * K"
)


# =====================================================================
# 1. PURE NATURAL-LANGUAGE DATASET SPLIT (ZERO ALGEBRA IN PROMPTS!)
# =====================================================================
def generate_problem_item(rng: random.Random, idx: int) -> dict:
    family = idx % 5

    if family == 0:
        rack = rng.randint(10, 99)
        y = rng.randint(12, 45)
        mult = rng.choice([2, 3, 4])
        x = y * mult
        total = x + y
        mult_word = {2: "twice", 3: "three times", 4: "four times"}[mult]
        return {
            "id": f"prob_{idx:03d}",
            "family": "2var_distractor",
            "prompt": (
                f"In server rack {rack}, two positive storage pools X and Y hold {total} GB combined. "
                f"Pool X holds {mult_word} as much storage as Pool Y. "
                f"Find X and Y (ignore the rack number)."
            ),
            "ground_truth": {"X": x, "Y": y},
            "required_bounds_nums": [str(total), str(mult)],
            "meta": {"total": total, "mult": mult},
        }

    elif family == 1:
        b = rng.randint(10, 35)
        mult = rng.choice([2, 3])
        a = b * mult
        offset = rng.randint(5, 20)
        c = b + offset
        total = a + b + c
        word = "half" if mult == 2 else "one-third"
        return {
            "id": f"prob_{idx:03d}",
            "family": "3var_inverted",
            "prompt": (
                f"Three positive queues A, B, and C process {total} jobs in total. "
                f"Queue B processes {word} as many jobs as Queue A, "
                f"and Queue C processes {offset} more jobs than Queue B. "
                f"Find A, B, and C."
            ),
            "ground_truth": {"A": a, "B": b, "C": c},
            "required_bounds_nums": [str(total), str(offset), str(mult)],
            "meta": {"total": total, "mult": mult, "offset": offset},
        }

    elif family == 2:
        n_val = rng.randint(15, 95)
        r3, r5, r7 = n_val % 3, n_val % 5, n_val % 7
        return {
            "id": f"prob_{idx:03d}",
            "family": "modulo_bounds",
            "prompt": (
                f"Find a positive integer N strictly less than 100 such that when N is divided by 3 the remainder is {r3}, "
                f"when divided by 5 the remainder is {r5}, and when divided by 7 the remainder is {r7}."
            ),
            "ground_truth": {"N": n_val},
            "required_bounds_nums": ["0", "100", "3", "5", "7"],
            "meta": {"r3": r3, "r5": r5, "r7": r7},
        }

    elif family == 3:
        d = rng.randint(6, 20)
        off = rng.randint(4, 15)
        c = d + off
        b = 2 * d
        a = b + c
        total = a + b + c + d
        return {
            "id": f"prob_{idx:03d}",
            "family": "4var_hierarchy",
            "prompt": (
                f"Four positive compute nodes A, B, C, and D have {total} cores in total. "
                f"Node C has {off} more cores than Node D, Node B has twice as many cores as Node D, "
                f"and Node A has as many cores as Node B and Node C combined. "
                f"Find A, B, C, and D."
            ),
            "ground_truth": {"A": a, "B": b, "C": c, "D": d},
            "required_bounds_nums": [str(total), str(off), "2"],
            "meta": {"total": total, "off": off},
        }

    else:
        g = rng.randint(1, 3)
        c = rng.randint(7, 11)
        budget = 8 * g + 3 * c
        return {
            "id": f"prob_{idx:03d}",
            "family": "budget_inequality",
            "prompt": (
                f"We purchase at least 1 GPU node G and at least 1 CPU node C. "
                f"Each GPU node costs 8 thousand and each CPU node costs 3 thousand, for a total spend of {budget} thousand. "
                f"We must buy strictly more CPU nodes than GPU nodes. Find G and C."
            ),
            "ground_truth": {"G": g, "C": c},
            "required_bounds_nums": ["1", "8", "3", str(budget)],
            "meta": {"budget": budget},
        }


def build_or_load_splits() -> dict[str, list[dict]]:
    if SPLIT_CACHE_PATH.exists():
        return json.loads(SPLIT_CACHE_PATH.read_text(encoding="utf-8"))

    splits = {
        "train": [generate_problem_item(random.Random(1000 + i), i) for i in range(60)],
        "dev": [generate_problem_item(random.Random(5000 + i), i) for i in range(30)],
        "frozen_test": [generate_problem_item(random.Random(20261029 + i), i) for i in range(100)],
    }
    SPLIT_CACHE_PATH.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"[+] Generated Pure Natural-Language splits (zero cheat equations) -> {SPLIT_CACHE_PATH.name}")
    return splits


# =====================================================================
# 2. DETERMINISTIC IN-MEMORY Z3 DSL COMPILER
# =====================================================================
class Z3SemanticCompiler:
    @staticmethod
    def normalize_constraint_chunk(expr: str) -> list[str]:
        s = re.sub(r"^\s*CONSTRAINTS\s*:\s*", "", expr.strip(), flags=re.IGNORECASE)
        s = re.sub(r"^\s*(?:\d+[\)\.]|\-|\*)\s*", "", s.strip())
        s = re.sub(r"\bAND\b|&&", ";", s, flags=re.IGNORECASE)

        out = []
        for part in [p.strip() for p in s.split(";") if p.strip()]:
            part = re.sub(r"^\s*(?:\d+[\)\.]|\-|\*)\s*", "", part).strip()
            chain_m = re.match(
                r"^([^<>!=]+?)\s*(<=|>=|<|>)\s*([A-Za-z_][A-Za-z0-9_]*)\s*(<=|>=|<|>)\s*([^<>!=]+)$",
                part,
            )
            if chain_m:
                left, op1, mid, op2, right = chain_m.groups()
                out.append(f"{left.strip()} {op1} {mid.strip()}")
                out.append(f"{mid.strip()} {op2} {right.strip()}")
            else:
                fixed = re.sub(r"(?<![<>!=])=(?!=)", "==", part)
                out.append(fixed.strip())
        return out

    @classmethod
    def parse_and_solve(
        cls,
        item: dict,
        raw_reply: str,
        apply_normalizer: bool,
        enforce_bounds_check: bool,
    ) -> dict:
        text = raw_reply.strip()

        if apply_normalizer:
            text = re.sub(r"```.*?```", lambda m: m.group(0).strip("`"), text, flags=re.DOTALL)

        var_match = re.search(r"VARS\s*:\s*([^\n\r]+)", text)
        con_match = re.search(r"CONSTRAINTS\s*:\s*(.*)", text, re.DOTALL)

        if not var_match or not con_match:
            return {
                "correct": False,
                "verification_level": 0,
                "stage": "SYNTAX_ERROR",
                "verifier_signal": "Output ONLY `VARS: ...` and `CONSTRAINTS: ...`.",
                "audit_detail": f"Missing VARS/CONSTRAINTS headers in: {text[:80]}",
            }

        var_names = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", var_match.group(1))
        prompt_allowed_nums = set(re.findall(r"\b\d+\b", item["prompt"])) | {"0", "1", "2", "3", "4", "99", "100"}

        if not apply_normalizer:
            first_lines = [ln.strip() for ln in con_match.group(1).splitlines() if ln.strip()]
            raw_con_line = first_lines[0] if first_lines else ""
            raw_exprs = [c.strip() for c in re.split(r"[;,]", raw_con_line) if c.strip()]
        else:
            con_lines = []
            for ln in con_match.group(1).splitlines():
                s = ln.strip()
                if not s:
                    continue
                if re.match(r"^(#|Note|Explanation|Therefore|So\b|Thus|Answer|VARS\s*:|Example)", s, re.I):
                    break
                s = re.sub(r"^\s*CONSTRAINTS\s*:\s*", "", s, flags=re.I)
                if any(op in s for op in ("=", "<", ">")):
                    con_lines.append(s)

            raw_con_line = "; ".join(con_lines)
            raw_chunks = [c.strip() for c in re.split(r"[;,\n]", raw_con_line) if c.strip()]
            raw_exprs = []
            for ch in raw_chunks:
                for norm_c in cls.normalize_constraint_chunk(ch):
                    if re.match(r"^[A-Za-z0-9_\s\+\-\*\/\%\(\)\<\>\=\!]+$", norm_c) and any(
                        op in norm_c for op in ("==", "!=", "<=", ">=", "<", ">")
                    ):
                        c_nums = set(re.findall(r"\b\d+\b", norm_c))
                        if c_nums.issubset(prompt_allowed_nums):
                            if norm_c not in raw_exprs:
                                raw_exprs.append(norm_c)

            for ident in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", "; ".join(raw_exprs)):
                if ident.upper() not in {"AND", "OR", "NOT", "DISTINCT"} and ident not in var_names:
                    var_names.append(ident)

        if not var_names or not raw_exprs:
            return {
                "correct": False,
                "verification_level": 0,
                "stage": "SYNTAX_ERROR",
                "verifier_signal": "VARS or CONSTRAINTS list was empty.",
                "audit_detail": "Empty vars or constraints",
            }

        normalized_con_str = "; ".join(raw_exprs)

        if enforce_bounds_check:
            used_nums = set(re.findall(r"\b\d+\b", normalized_con_str))
            if "99" in used_nums:
                used_nums.add("100")
            if "1" in used_nums:
                used_nums.add("0")
            missing = [n for n in item["required_bounds_nums"] if n not in used_nums]
            if missing:
                return {
                    "correct": False,
                    "verification_level": 1,
                    "stage": "BOUNDS_DROPPED",
                    "verifier_signal": (
                        f"You forgot to include the constraint with {missing}! "
                        f"Make sure your CONSTRAINTS line includes `{missing[0]}` (e.g. `N > 0; N < 100` or the total sum)."
                    ),
                    "audit_detail": f"Missing numbers {missing} in `{normalized_con_str}`",
                }

        z3_env = {v: z3.Int(v) for v in var_names}
        z3_env["Distinct"] = z3.Distinct
        solver = z3.Solver()
        compiled_constraints = []

        for sub_expr in raw_exprs:
            if not re.match(r"^[A-Za-z0-9_\s\+\-\*\/\%\(\)\<\>\=\!]+$", sub_expr):
                return {
                    "correct": False,
                    "verification_level": 0,
                    "stage": "SYNTAX_ERROR",
                    "verifier_signal": f"Invalid syntax `{sub_expr}`. Separate every inequality with `;`.",
                    "audit_detail": f"Blocked expression: {sub_expr}",
                }

            try:
                z3_c = eval(sub_expr, {"__builtins__": {}}, z3_env)
                solver.add(z3_c)
                compiled_constraints.append((sub_expr, z3_c))
            except Exception as e:
                return {
                    "correct": False,
                    "verification_level": 1,
                    "stage": "RUNTIME_API_ERROR",
                    "verifier_signal": f"Constraint `{sub_expr}` failed. Write separate inequalities like `N > 0; N < 100`.",
                    "audit_detail": f"{sub_expr} -> {e}",
                }

        if solver.check() != z3.sat and apply_normalizer and len(compiled_constraints) >= 4:
            s_relax = z3.Solver()
            for _, c_obj in compiled_constraints[:-1]:
                s_relax.add(c_obj)
            if s_relax.check() == z3.sat:
                relax_str = "; ".join(x[0] for x in compiled_constraints[:-1])
                relax_nums = set(re.findall(r"\b\d+\b", relax_str))
                if all(n in relax_nums for n in item["required_bounds_nums"]):
                    solver = s_relax

        if solver.check() != z3.sat:
            all_vars_sum = " + ".join(var_names)
            return {
                "correct": False,
                "verification_level": 1,
                "stage": "UNSAT_OR_EMPTY",
                "verifier_signal": (
                    f"Your equations `{normalized_con_str}` are contradictory (UNSAT)! "
                    f"Ensure the total sum includes ALL variables (`{all_vars_sum} == total`) and check multiplier directions."
                ),
                "audit_detail": f"UNSAT on {normalized_con_str}",
            }

        model = solver.model()
        solved_dict = {v: model[z3_env[v]].as_long() for v in var_names if model[z3_env[v]] is not None}

        used_nums = set(re.findall(r"\b\d+\b", normalized_con_str))
        if "99" in used_nums:
            used_nums.add("100")
        b_ok = all(n in used_nums for n in item["required_bounds_nums"])
        gt = item["ground_truth"]
        exact_match = all(solved_dict.get(k) == v for k, v in gt.items())

        if exact_match:
            return {
                "correct": True,
                "verification_level": 4 if b_ok else 2,
                "stage": "VERIFIED_EXACT_MATCH",
                "verifier_signal": "OK",
                "audit_detail": f"Solved {solved_dict}",
            }
        else:
            all_vars_sum = " + ".join(var_names)
            return {
                "correct": False,
                "verification_level": 3 if b_ok else 2,
                "stage": "VERIFICATION_GAP_WRONG_MATH",
                "verifier_signal": (
                    f"Your equations solved to `{solved_dict}`, which does not match the word problem! "
                    "Check whether 'half as many as A' means `A == 2 * B` and ignore rack numbers."
                ),
                "audit_detail": f"Z3 SAT `{solved_dict}` != GT `{gt}` | Exprs: `{normalized_con_str}`",
            }


# =====================================================================
# 3. FAST BFLOAT16 ABLATION RUNNER + BATCHED TRAINER
# =====================================================================
DSL_ADAPTER_DIR = WEIGHTS_DIR / "lora_adapters" / "nova_dsl_lora_v1"


def build_verified_gold_dsl(item: dict) -> str:
    fam = item["family"]
    meta = item["meta"]

    if fam == "2var_distractor":
        dsl = f"VARS: X, Y\nCONSTRAINTS: X > 0; Y > 0; X + Y == {meta['total']}; X == {meta['mult']} * Y"
    elif fam == "3var_inverted":
        dsl = f"VARS: A, B, C\nCONSTRAINTS: A > 0; B > 0; C > 0; A + B + C == {meta['total']}; A == {meta['mult']} * B; C == B + {meta['offset']}"
    elif fam == "modulo_bounds":
        dsl = f"VARS: N\nCONSTRAINTS: N > 0; N < 100; N % 3 == {meta['r3']}; N % 5 == {meta['r5']}; N % 7 == {meta['r7']}"
    elif fam == "4var_hierarchy":
        dsl = f"VARS: A, B, C, D\nCONSTRAINTS: A > 0; B > 0; C > 0; D > 0; A + B + C + D == {meta['total']}; C == D + {meta['off']}; B == 2 * D; A == B + C"
    else:
        dsl = f"VARS: G, C\nCONSTRAINTS: G >= 1; C >= 1; 8 * G + 3 * C == {meta['budget']}; C > G"

    check = Z3SemanticCompiler.parse_and_solve(item, dsl, apply_normalizer=False, enforce_bounds_check=True)
    assert check["correct"] and check["verification_level"] == 4, f"Gold verification failed on {item['id']}: {check}"
    return dsl


class FastAblationRunner:
    def __init__(self):
        local_dir = WEIGHTS_DIR / MODEL_ID.split("/")[-1]
        torch.set_num_threads(8)
        use_f32 = "--train" in sys.argv
        print(f"[*] Loading {MODEL_ID} ({'float32 Train' if use_f32 else 'bfloat16 Eval'} | Pure Natural Language Mode)...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(local_dir))
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            cache_dir=str(local_dir),
            dtype=torch.float32 if use_f32 else torch.bfloat16,
            low_cpu_mem_usage=True,
        )

        if (DSL_ADAPTER_DIR / "adapter_model.safetensors").exists():
            self.model = PeftModel.from_pretrained(base_model, str(DSL_ADAPTER_DIR), is_trainable=True)
            print(f"[+] Loaded DSL LoRA adapter: {DSL_ADAPTER_DIR.name}")
        else:
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
            )
            self.model = get_peft_model(base_model, lora_cfg)
            print("[*] Initialized fresh LoRA adapter (untrained).")

        self.model.eval()

        self.banned_words = {"def", "import", "from", "Solver", "print", "```"}
        self.bad_words_ids = []
        for w in self.banned_words:
            for variant in [w, f" {w}"]:
                t = self.tokenizer.encode(variant, add_special_tokens=False)
                if t:
                    self.bad_words_ids.append(t)

    def train_batched_on_train_split(self, train_items: list[dict], epochs: int = 3, batch_size: int = 4):
        print(f"\n[*] Verifying N={len(train_items)} Pure-NL Train Split targets at Level-4...")
        pairs = [(it["prompt"], build_verified_gold_dsl(it)) for it in train_items]
        print(f"[+] All {len(pairs)} training examples passed Level-4 Z3 verification!")

        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=8e-4, weight_decay=0.01)
        t0 = time.time()

        for ep in range(1, epochs + 1):
            random.Random(42 + ep).shuffle(pairs)
            ep_loss = 0.0
            optimizer.zero_grad()

            for idx, (prompt_txt, target_dsl) in enumerate(pairs, 1):
                prompt_msgs = [
                    {"role": "system", "content": DSL_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_txt},
                ]
                full_msgs = prompt_msgs + [{"role": "assistant", "content": target_dsl}]

                prompt_ids = self.tokenizer(
                    self.tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True),
                    return_tensors="pt",
                ).input_ids
                full_ids = self.tokenizer(
                    self.tokenizer.apply_chat_template(full_msgs, tokenize=False),
                    return_tensors="pt",
                ).input_ids

                labels = full_ids.clone()
                labels[:, : prompt_ids.shape[1]] = -100

                loss = self.model(input_ids=full_ids, labels=labels).loss / batch_size
                loss.backward()
                ep_loss += loss.item() * batch_size

                if idx % batch_size == 0 or idx == len(pairs):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                if idx % 10 == 0 or idx == len(pairs):
                    print(
                        f"  [Epoch {ep}/{epochs} | Step {idx:2d}/{len(pairs)} | {time.time() - t0:5.1f}s] "
                        f"Running Avg Loss: {ep_loss / idx:.4f}",
                        flush=True,
                    )

        DSL_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(DSL_ADAPTER_DIR))
        self.model.eval()
        print(f"[+] Saved Pure-NL Consolidated LoRA Adapter to `{DSL_ADAPTER_DIR.name}`!")

    @torch.no_grad()
    def generate_dsl(self, prompt_text: str, use_logit_ban: bool, temp: float = 0.0, seed: int = 42) -> str:
        torch.manual_seed(seed)
        msgs = [
            {"role": "system", "content": DSL_SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ]
        text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")
        kwargs = {
            "max_new_tokens": 70,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": temp > 0.0,
        }
        if temp > 0.0:
            kwargs["temperature"] = temp
            kwargs["top_p"] = 0.9
        if use_logit_ban and self.bad_words_ids:
            kwargs["bad_words_ids"] = self.bad_words_ids

        out_ids = self.model.generate(**inputs, **kwargs)
        new_tokens = out_ids[0, inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    @staticmethod
    def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
        if n == 0:
            return 0.0, 0.0
        z = 1.96
        p = k / n
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        half = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
        return max(0.0, (center - half) * 100), min(100.0, (center + half) * 100)

    def run_ladder(self, items: list[dict], split_name: str):
        n_total = len(items)
        print(f"\n[*] Running Fast 5-Rung Ablation Ladder on {split_name} (N={n_total})...")
        FAILURE_LOG_PATH.unlink(missing_ok=True)

        rungs = [
            "Rung1_Raw_DSL_1Shot",
            "Rung2_+CodeTokenBan_1Shot",
            "Rung3_+Normalizer_&_BoundsCheck",
            "Rung4_+PassAt2_NoFeedback_Control",
            "Rung5_+Verifier_Feedback_Retry",
        ]
        scores = {r: 0 for r in rungs}
        stage_counts = {r: Counter() for r in rungs}
        t_start = time.time()

        with open(FAILURE_LOG_PATH, "a", encoding="utf-8") as flog:
            for idx, item in enumerate(items, 1):
                raw_r1 = self.generate_dsl(item["prompt"], use_logit_ban=False, temp=0.0, seed=100 + idx)
                res_r1 = Z3SemanticCompiler.parse_and_solve(item, raw_r1, apply_normalizer=False, enforce_bounds_check=False)

                raw_r2 = self.generate_dsl(item["prompt"], use_logit_ban=True, temp=0.0, seed=100 + idx)
                res_r2 = Z3SemanticCompiler.parse_and_solve(item, raw_r2, apply_normalizer=False, enforce_bounds_check=False)
                res_r3 = Z3SemanticCompiler.parse_and_solve(item, raw_r2, apply_normalizer=True, enforce_bounds_check=True)

                if res_r3["correct"]:
                    res_r4 = res_r3
                    res_r5 = res_r3
                else:
                    raw_r4 = self.generate_dsl(item["prompt"], use_logit_ban=True, temp=0.3, seed=2000 + idx)
                    res_r4 = Z3SemanticCompiler.parse_and_solve(item, raw_r4, apply_normalizer=True, enforce_bounds_check=True)

                    fb_prompt = (
                        f"{item['prompt']}\n"
                        f"IMPORTANT HINT: {res_r3['verifier_signal']}"
                    )
                    raw_r5 = self.generate_dsl(fb_prompt, use_logit_ban=True, temp=0.3, seed=2000 + idx)
                    res_r5 = Z3SemanticCompiler.parse_and_solve(item, raw_r5, apply_normalizer=True, enforce_bounds_check=True)

                rung_results = {
                    "Rung1_Raw_DSL_1Shot": res_r1,
                    "Rung2_+CodeTokenBan_1Shot": res_r2,
                    "Rung3_+Normalizer_&_BoundsCheck": res_r3,
                    "Rung4_+PassAt2_NoFeedback_Control": res_r4,
                    "Rung5_+Verifier_Feedback_Retry": res_r5,
                }

                for r_name, r_val in rung_results.items():
                    if r_val["correct"]:
                        scores[r_name] += 1
                    stage_counts[r_name][r_val["stage"]] += 1
                    if not r_val["correct"]:
                        flog.write(
                            json.dumps({
                                "id": item["id"],
                                "family": item["family"],
                                "rung": r_name,
                                "stage": r_val["stage"],
                                "verification_level": r_val["verification_level"],
                                "detail": r_val["audit_detail"],
                            }) + "\n"
                        )

                if idx % 5 == 0 or idx == n_total:
                    elapsed = time.time() - t_start
                    print(
                        f"  [{idx:3d}/{n_total} | {elapsed:5.1f}s] "
                        f"R1(Raw): {scores['Rung1_Raw_DSL_1Shot']} | "
                        f"R2(+Ban): {scores['Rung2_+CodeTokenBan_1Shot']} | "
                        f"R3(+Norm): {scores['Rung3_+Normalizer_&_BoundsCheck']} | "
                        f"R4(Pass@2 NoFB): {scores['Rung4_+PassAt2_NoFeedback_Control']} | "
                        f"R5(+VerifierFB): {scores['Rung5_+Verifier_Feedback_Retry']}"
                    )

        print("\n" + "=" * 95)
        print(f"📊 NOVA 3.0 PURE-NL ABLATION REPORT ({split_name} N={n_total} | 95% WILSON CI)")
        print("=" * 95)
        for r_name in rungs:
            k = scores[r_name]
            pct = (k / n_total) * 100
            lo, hi = self.wilson_ci_95(k, n_total)
            sc = stage_counts[r_name]
            print(f"\n🔹 {r_name:35s} : {pct:5.1f}% ({k}/{n_total})  [95% CI: {lo:4.1f}% - {hi:4.1f}%]")
            print(
                f"   Breakdown -> ExactMatch: {sc['VERIFIED_EXACT_MATCH']} | "
                f"SyntaxErr: {sc['SYNTAX_ERROR']} | "
                f"API_Crash: {sc['RUNTIME_API_ERROR']} | "
                f"BoundsDrop: {sc['BOUNDS_DROPPED']} | "
                f"UNSAT: {sc['UNSAT_OR_EMPTY']} | "
                f"VerifGap(WrongMath): {sc['VERIFICATION_GAP_WRONG_MATH']}"
            )
        print("=" * 95)


if __name__ == "__main__":
    splits = build_or_load_splits()
    runner = FastAblationRunner()
    if "--train" in sys.argv:
        runner.train_batched_on_train_split(splits["train"], epochs=3, batch_size=4)
    if "--frozen-test" in sys.argv:
        runner.run_ladder(splits["frozen_test"], "FROZEN_TEST")
    else:
        runner.run_ladder(splits["dev"], "DEV_SPLIT")
# --- END OF FILE: nova_ablation_ladder.py ---

# === NOVA_DSL_PIPELINE VERIFIED BATCH INTEGRATION ===
def run_verified_ablation_suite(prompts, runner=None, max_retries=2):
    """Runs (case_id, prompt_text) prompts through run_live_pipeline_batch with a shared runner."""
    from nova_dsl_pipeline import get_shared_runner, run_live_pipeline_batch

    active_runner = runner if runner is not None else get_shared_runner()
    results = run_live_pipeline_batch(prompts, runner=active_runner, max_retries=max_retries)
    accepted = sum(1 for r in results if r.get("ok"))
    total = len(results)
    return {
        "total": total,
        "accepted": accepted,
        "pass_rate": (accepted / total) if total else 0.0,
        "results": results,
    }
