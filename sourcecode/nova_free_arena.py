# --- START OF FILE: nova_free_arena.py ---
import ast
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from nova_foundation import ASTSecurityInterceptor

WEIGHTS_DIR = Path("/home/abhiram/NOVA-3/weights")
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

FREE_SYSTEM_PROMPT = (
    "You are an autonomous Python + Z3 problem solver.\n"
    "Valid Z3 syntax reference:\n"
    "```python\n"
    "from z3 import *\n"
    "A, B = Ints('A B')  # or N = Int('N')\n"
    "s = Solver()\n"
    "s.add(A >= 1, B >= 1)\n"
    "s.add(A + B == 10, A > B)\n"
    "if s.check() == sat:\n"
    "    print(s.model())\n"
    "```\n"
    "Important rules:\n"
    "- Write flat top-level code. Do NOT define `def` functions or loops.\n"
    "- Use uppercase `Int('N')` or `Ints('A B')`, NEVER lowercase `int('N')`.\n"
    "- Always check `if s.check() == sat:` and `print(s.model())`.\n"
    "Write ONLY a valid Python 3 script using `from z3 import *` inside ```python ... ```."
)

# Known non-Z3 hallucinated identifiers (SymPy / fake SMT methods)
KNOWN_NON_Z3_HALLUCINATIONS = {
    "Eq",
    "Var",
    "Symbol",
    "symbols",
    "Integers",
    "Integer",
    "IntRange",
    "int_vars",
    "Satisfiable",
    "satisfiable",
}

# NEVER allow the dynamic error parser to ban real Z3 methods or problem variables!
PROTECTED_Z3_TOKENS = {
    "add",
    "check",
    "model",
    "sat",
    "unsat",
    "Solver",
    "Int",
    "Ints",
    "Bool",
    "Bools",
    "Distinct",
    "And",
    "Or",
    "Not",
    "If",
    "print",
    "s",
    "solver",
    "N",
    "G",
    "C",
    "X",
    "Y",
    "Z",
    "J1",
    "J2",
    "J3",
    "J4",
    "S1",
    "S2",
    "S3",
}


def parse_z3_model_dict(stdout: str) -> dict[str, int]:
    pairs = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(-?\d+)\b", stdout)
    return {var: int(val) for var, val in pairs}


def scan_ast_for_hallucinated_calls(code: str) -> tuple[list[str], bool]:
    found_bad = []
    used_lowercase_int_on_str = False
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in KNOWN_NON_Z3_HALLUCINATIONS:
                if node.id not in found_bad:
                    found_bad.append(node.id)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "int":
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        if not node.args[0].value.isdigit():
                            used_lowercase_int_on_str = True
                elif isinstance(node.func, ast.Attribute) and node.func.attr in {"solve", "satisfiable"}:
                    if node.func.attr not in found_bad:
                        found_bad.append(node.func.attr)
    except SyntaxError:
        pass
    return found_bad, used_lowercase_int_on_str


UNSEEN_ARENA_PUZZLES = [
    {
        "name": "Puzzle 1: Remainder / Modulo Number Theory",
        "expected_vars": {"N"},
        "prompt": (
            "Find an integer N (where N > 0 and N < 100) such that:\n"
            "- N % 3 == 2\n"
            "- N % 5 == 3\n"
            "- N % 7 == 2\n"
            "Use `N = Int('N')` and `s = Solver()` in Z3, add `N > 0, N < 100` and the remainder constraints, "
            "and run `if s.check() == sat: print(s.model())`."
        ),
        "verify_fn": lambda m: (
            "N" in m
            and 0 < m["N"] < 100
            and m["N"] % 3 == 2
            and m["N"] % 5 == 3
            and m["N"] % 7 == 2
        ),
        "invariant_hint": "Expected `N` between 1 and 99 satisfying N%3==2, N%5==3, N%7==2.",
    },
    {
        "name": "Puzzle 2: Task Scheduling & Strict Inequalities",
        "expected_vars": {"J1", "J2", "J3", "J4"},
        "prompt": (
            "Four backup jobs (J1, J2, J3, J4) must be scheduled into time slots 1, 2, 3, and 4.\n"
            "- Use `J1, J2, J3, J4 = Ints('J1 J2 J3 J4')`\n"
            "- Every job must be between 1 and 4: `J1 >= 1, J1 <= 4, J2 >= 1, J2 <= 4, J3 >= 1, J3 <= 4, J4 >= 1, J4 <= 4`\n"
            "- All four jobs must be in distinct slots: `Distinct(J1, J2, J3, J4)`\n"
            "- J1 > J2\n"
            "- J3 < J2\n"
            "- J4 == 2\n"
            "Solve with Z3 `Solver()` and run `if s.check() == sat: print(s.model())`."
        ),
        "verify_fn": lambda m: (
            set(m.keys()) >= {"J1", "J2", "J3", "J4"}
            and {m["J1"], m["J2"], m["J3"], m["J4"]} == {1, 2, 3, 4}
            and m["J1"] > m["J2"] > m["J3"]
            and m["J4"] == 2
        ),
        "invariant_hint": "Variables J1..J4 must be assigned slots {1, 2, 3, 4} with J1 > J2 > J3 and J4 == 2.",
    },
    {
        "name": "Puzzle 3: Inequality Budget & Hardware Balancing",
        "expected_vars": {"G", "C"},
        "prompt": (
            "We are buying GPU nodes (G) and CPU nodes (C) using `G, C = Ints('G C')`.\n"
            "- G >= 1 and C >= 1\n"
            "- 8 * G + 3 * C == 43\n"
            "- C > G\n"
            "Use Z3 `s = Solver()`, add the constraints, and run `if s.check() == sat: print(s.model())`."
        ),
        "verify_fn": lambda m: (
            "G" in m
            and "C" in m
            and m["G"] >= 1
            and m["C"] >= 1
            and 8 * m["G"] + 3 * m["C"] == 43
            and m["C"] > m["G"]
        ),
        "invariant_hint": "Use exact variable names `G, C = Ints('G C')` where G>=1, C>=1, 8*G + 3*C == 43, and C > G.",
    },
    {
        "name": "Puzzle 4: Coupled 3-Variable System with Multiplication",
        "expected_vars": {"X", "Y", "Z"},
        "prompt": (
            "Find three positive integers X, Y, Z using `X, Y, Z = Ints('X Y Z')` such that:\n"
            "- X >= 1, Y >= 1, Z >= 1\n"
            "- X + Y + Z == 50\n"
            "- X == 3 * Y - 2\n"
            "- Z == Y + 7\n"
            "Use Z3 `s = Solver()` and run `if s.check() == sat: print(s.model())`."
        ),
        "verify_fn": lambda m: (
            set(m.keys()) >= {"X", "Y", "Z"}
            and m["X"] + m["Y"] + m["Z"] == 50
            and m["X"] == 3 * m["Y"] - 2
            and m["Z"] == m["Y"] + 7
        ),
        "invariant_hint": "X, Y, Z must be >= 1 with X + Y + Z == 50, X == 3*Y - 2, and Z == Y + 7.",
    },
    {
        "name": "Puzzle 5: Knights & Knaves (Server Truth/Lie Diagnosis)",
        "expected_vars": {"S1", "S2", "S3"},
        "prompt": (
            "Three servers (S1, S2, S3) each have a status integer of either 1 (Truthful) or 0 (Liar).\n"
            "Use `S1, S2, S3 = Ints('S1 S2 S3')` and `s = Solver()`:\n"
            "- S1 >= 0, S1 <= 1, S2 >= 0, S2 <= 1, S3 >= 0, S3 <= 1\n"
            "- S1 + S2 + S3 == 1\n"
            "- S1 + S2 == 1\n"
            "- S3 == 0\n"
            "- S2 == 1\n"
            "Add all constraints using `s.add(...)` and run `if s.check() == sat: print(s.model())`."
        ),
        "verify_fn": lambda m: (
            set(m.keys()) >= {"S1", "S2", "S3"}
            and m["S1"] == 0
            and m["S2"] == 1
            and m["S3"] == 0
        ),
        "invariant_hint": "You forgot `s.add(S2 == 1)` or `s.add(S3 == 0)`! Make sure `S2 == 1` is added to `s`.",
    },
]


class FreeExplorationArena:
    def __init__(self):
        local_dir = WEIGHTS_DIR / MODEL_ID.split("/")[-1]
        torch.set_num_threads(8)
        print(f"[*] Loading {MODEL_ID} with Protected Z3 Tokens + Live LoRA Synapses...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(local_dir))
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            cache_dir=str(local_dir),
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        )
        self.model = get_peft_model(base_model, lora_cfg)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=4e-4)
        # Ban 'def', 'itertools', and 'while' from the start so it never writes infinite loops
        self.banned_words: set[str] = {"def", "itertools", "while"}

    @staticmethod
    def extract_code_robust(raw_text: str) -> str:
        closed_blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", raw_text, re.DOTALL)
        if closed_blocks:
            return closed_blocks[-1].strip()

        if "```python" in raw_text:
            return raw_text.split("```python")[-1].split("```")[0].strip()
        if "```" in raw_text:
            return raw_text.split("```")[1].strip()

        code_lines = []
        started = False
        for ln in raw_text.splitlines():
            s = ln.strip()
            if s.startswith(("from z3", "import z3", "#")):
                started = True
            if started:
                code_lines.append(ln)
        return "\n".join(code_lines).strip() if code_lines else raw_text.strip()

    @staticmethod
    def salvage_working_prefix(code: str) -> str:
        lines = [ln for ln in code.splitlines() if ln.strip()]
        best_prefix = ""

        for i in range(1, len(lines)):
            candidate = "\n".join(lines[:i])
            safe, _ = ASTSecurityInterceptor.verify_code(candidate)
            if not safe:
                continue
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", candidate],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if proc.returncode == 0:
                    best_prefix = candidate
            except Exception:
                break

        if "Int(" in best_prefix or "Ints(" in best_prefix:
            return best_prefix
        return ""

    def build_bad_words_ids(self) -> list[list[int]]:
        bad_ids = []
        for word in self.banned_words:
            for variant in [word, f" {word}", f".{word}", f"{word}("]:
                toks = self.tokenizer.encode(variant, add_special_tokens=False)
                if toks:
                    bad_ids.append(toks)
        return bad_ids

    @torch.no_grad()
    def generate_attempt(self, messages: list[dict], temperature: float = 0.0) -> str:
        self.model.eval()
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")

        gen_kwargs = {
            "max_new_tokens": 280,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        bad_ids = self.build_bad_words_ids()
        if bad_ids:
            gen_kwargs["bad_words_ids"] = bad_ids

        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9
        else:
            gen_kwargs["do_sample"] = False

        out_ids = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = out_ids[0, inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def absorb_winning_solution(self, prompt: str, winning_code: str, steps: int = 3):
        print("  🧠 [LIVE SYNAPSE UPDATE] Absorbing verified code into LoRA weights (3 gradient steps)...")
        self.model.train()
        clean_target = f"```python\n{winning_code}\n```"
        msgs = [
            {"role": "system", "content": FREE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": clean_target},
        ]
        full_text = self.tokenizer.apply_chat_template(msgs, tokenize=False)
        inputs = self.tokenizer(full_text, return_tensors="pt")

        for _ in range(steps):
            self.optimizer.zero_grad()
            loss = self.model(input_ids=inputs.input_ids, labels=inputs.input_ids).loss
            loss.backward()
            self.optimizer.step()
        print(f"  ✨ [LEVEL UP] Neural Loss on this skill dropped to {loss.item():.4f}!")
        self.model.eval()

    def run_struggle_session(self, max_attempts: int = 4):
        solved_first_try = 0
        solved_after_struggle = 0
        total_failed = 0

        for puzzle in UNSEEN_ARENA_PUZZLES:
            print("\n" + "=" * 75)
            print(f"🥊 {puzzle['name']}")
            print("=" * 75)

            temps = [0.0, 0.2, 0.35, 0.45]
            puzzle_solved = False
            last_error_hint = ""
            salvaged_prefix = ""

            for attempt in range(1, max_attempts + 1):
                temp = temps[min(attempt - 1, len(temps) - 1)]

                user_content = puzzle["prompt"]
                if last_error_hint:
                    user_content += f"\n\n[PREVIOUS ATTEMPT FEEDBACK]: {last_error_hint}"
                if salvaged_prefix:
                    user_content += (
                        "\n\n[WORKING Z3 CODE FROM LAST ATTEMPT - KEEP THIS AND FINISH THE SCRIPT]:\n"
                        f"```python\n{salvaged_prefix}\n"
                        "if s.check() == sat:\n"
                        "    print(s.model())\n```"
                    )

                messages = [
                    {"role": "system", "content": FREE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ]

                t0 = time.time()
                raw_reply = self.generate_attempt(messages, temperature=temp)
                elapsed = time.time() - t0
                code = self.extract_code_robust(raw_reply)

                print(
                    f"\n  --- [Attempt {attempt}/{max_attempts} | Temp={temp} | {elapsed:.1f}s | Banned: {sorted(self.banned_words)}] ---"
                )
                for ln in code.splitlines()[:10]:
                    print(f"     {ln}")
                if len(code.splitlines()) > 10:
                    print(f"     ... ({len(code.splitlines())} lines total)")

                safe, ast_msg = ASTSecurityInterceptor.verify_code(code)
                if not safe:
                    salvaged_prefix = ""
                    last_error_hint = f"SyntaxError ({ast_msg}). Write complete, valid Python inside ```python ... ```."
                    print(f"  ❌ [CRASH - SYNTAX] {ast_msg}")
                    continue

                ast_bad_syms, bad_lowercase_int = scan_ast_for_hallucinated_calls(code)
                for sym in ast_bad_syms:
                    if sym not in PROTECTED_Z3_TOKENS and sym not in self.banned_words:
                        self.banned_words.add(sym)
                        print(f"  ⚡ [AST FULL-SCAN BAN] Hallucinated symbol `{sym}` suppressed across entire script!")

                try:
                    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=6)
                    stdout = proc.stdout.strip()
                    stderr = proc.stderr.strip()

                    if proc.returncode != 0:
                        last_err = stderr.splitlines()[-1] if stderr else "Runtime crash"
                        print(f"  ❌ [CRASH - PYTHON ERROR] {last_err}")

                        salvaged = self.salvage_working_prefix(code)
                        if salvaged:
                            salvaged_prefix = salvaged
                            print(
                                f"  🛠️ [PREFIX SALVAGED] Kept {len(salvaged.splitlines())} verified Z3 lines!"
                            )

                        name_match = re.search(r"NameError: name '([A-Za-z0-9_]+)' is not defined", last_err)
                        attr_match = re.search(r"has no attribute '([A-Za-z0-9_]+)'", last_err)
                        bad_sym = (
                            name_match.group(1)
                            if name_match
                            else (attr_match.group(1) if attr_match else None)
                        )
                        if bad_sym and bad_sym not in PROTECTED_Z3_TOKENS and bad_sym not in self.banned_words:
                            self.banned_words.add(bad_sym)
                            print(f"  ⚡ [LOGIT PUNISHMENT] Neural token `{bad_sym}` suppressed to -infinity!")

                        if bad_lowercase_int or "invalid literal for int()" in last_err:
                            last_error_hint = (
                                "CRITICAL FIX: You wrote lowercase `int('...')` which crashes Python! "
                                "Use uppercase `Int('...')` or `Ints('...')` from Z3!"
                            )
                        else:
                            last_error_hint = (
                                f"Crashed with `{last_err}`. Use `s = Solver()`, `s.add(...)`, "
                                "and `if s.check() == sat: print(s.model())`."
                            )
                    elif not stdout or "unsat" in stdout.lower() or "none" in stdout.lower():
                        print(f"  ⚠️ [LOGIC FAIL - UNSAT/EMPTY] Output: {stdout or '(empty)'}")
                        salvaged_prefix = ""
                        last_error_hint = (
                            f"Script produced `{stdout or 'EMPTY'}`. "
                            "Make sure you call `s.add(...)` and `if s.check() == sat: print(s.model())`."
                        )
                    else:
                        solved_dict = parse_z3_model_dict(stdout)
                        if puzzle["verify_fn"](solved_dict):
                            print(f"  ✅ [VERIFIED BREAKTHROUGH ON ATTEMPT {attempt}!] Parsed Z3 Solution: {solved_dict}")
                            if attempt == 1:
                                solved_first_try += 1
                            solved_after_struggle += 1
                            puzzle_solved = True
                            self.absorb_winning_solution(puzzle["prompt"], code, steps=3)
                            break
                        else:
                            print(
                                f"  ⚠️ [VERIFICATION GAP CAUGHT!] Z3 solved `{solved_dict}`, which violates puzzle invariants!"
                            )
                            salvaged_prefix = ""
                            if not solved_dict:
                                last_error_hint = (
                                    f"Your script printed `{stdout}` instead of a Z3 model! "
                                    "Use `s = Solver()`, `s.add(...)`, and `print(s.model())`."
                                )
                            elif not (set(solved_dict.keys()) >= puzzle["expected_vars"]):
                                last_error_hint = (
                                    f"Wrong variable names! You solved for `{list(solved_dict.keys())}`, "
                                    f"but the problem requires exact variable names `{sorted(puzzle['expected_vars'])}`!"
                                )
                            else:
                                last_error_hint = (
                                    f"Z3 output `{solved_dict}`, which is missing a constraint! "
                                    f"{puzzle['invariant_hint']}"
                                )
                except subprocess.TimeoutExpired:
                    salvaged_prefix = ""
                    print("  ❌ [TIMEOUT] Code took >6s!")
                    last_error_hint = "Timeout! Do NOT use `for` or `itertools` loops; use Z3 `Solver()`."

            if not puzzle_solved:
                total_failed += 1
                print(f"\n  💀 [DEFEAT] Could not crack {puzzle['name']} after {max_attempts} attempts.")

        print("\n" + "=" * 75)
        print("     📊 UPGRADED ARENA SUMMARY (PROTECTED Z3 + AST MULTI-SCAN)             ")
        print("=" * 75)
        print(f"  * Total Unseen Puzzles           : {len(UNSEEN_ARENA_PUZZLES)}")
        print(f"  * Solved on 1st Try (No Struggle): {solved_first_try}/{len(UNSEEN_ARENA_PUZZLES)}")
        print(f"  * Solved After Struggling (1-4x) : {solved_after_struggle}/{len(UNSEEN_ARENA_PUZZLES)}")
        print(f"  * Defeated                       : {total_failed}/{len(UNSEEN_ARENA_PUZZLES)}")
        print(f"  * Suppressed Hallucinated Tokens : {sorted(self.banned_words)}")
        print("=" * 75)


if __name__ == "__main__":
    arena = FreeExplorationArena()
    arena.run_struggle_session(max_attempts=4)
# --- END OF FILE: nova_free_arena.py ---
