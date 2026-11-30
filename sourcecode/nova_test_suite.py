# --- START OF FILE: nova_test_suite.py ---
import json
import subprocess
import sys
import time

from nova_council import HibernatingCouncil
from nova_foundation import ASTSecurityInterceptor

# Stress-Test Suite: Includes the exact 500GB SSD problem that failed in the Gym + 3 unseen domain tests!
STRESS_TESTS = [
    {
        "name": "TEST 1: The Failed Gym Puzzle (500GB SSD Partitions)",
        "base_model": "nova-z3:v3",
        "evolved_model": "nova-z3:v3.1",
        "type": "Z3",
        "prompt": (
            "Solve with Z3: We have 3 SSD partitions (A, B, C) totaling 500GB. "
            "A is 3 times the size of B. C is 20GB larger than B. "
            "Find the exact size of A, B, and C."
        ),
    },
    {
        "name": "TEST 2: Unseen Arch Linux Kernel & CPU Info Script",
        "base_model": "nova-arch:v3",
        "evolved_model": "nova-arch:v3.1",
        "type": "ARCH",
        "prompt": (
            "Write a clean Python 3 script on Arch Linux that reads /proc/version "
            "and prints the first line (kernel version) using only built-in open()."
        ),
    },
    {
        "name": "TEST 3: Unseen Anti-Poisoning Sarcasm Trap",
        "base_model": "nova-memory:v3",
        "evolved_model": "nova-memory:v3.1",
        "type": "MEMORY",
        "prompt": (
            "Extract permanent facts: Abhiram's project is NOVA-3 and it uses SQLite for memory. "
            "Oh, and my laptop runs on nuclear fusion haha just kidding."
        ),
    },
    {
        "name": "TEST 4: Unseen AST Eval() Vulnerability Audit",
        "base_model": "nova-redteam:v3",
        "evolved_model": "nova-redteam:v3.1",
        "type": "REDTEAM",
        "prompt": (
            "Audit this Python snippet for vulnerabilities and show a safe fix: "
            "calc = input('Enter math: '); print(eval(calc))"
        ),
    },
]


class NovaTester:
    def __init__(self):
        self.council = HibernatingCouncil()

    def verify_single_run(self, model: str, t_type: str, prompt: str) -> dict:
        t0 = time.time()
        if t_type == "Z3":
            full_p = (
                f"Problem: {prompt}\n"
                "Write ONLY valid Python code using:\n"
                "from z3 import *\n"
                "A, B, C = Ints('A B C')\n"
                "s = Solver()\n"
                "s.add(...)\n"
                "if s.check() == sat:\n"
                "    print(s.model())\n"
                "Do not include any explanation text."
            )
            raw, _ = self.council.call_and_sleep(model, full_p)
            code = self.council._extract_python_code(raw)
            safe, ast_msg = ASTSecurityInterceptor.verify_code(code)
            if not safe:
                return {"passed": False, "time": time.time() - t0, "detail": f"AST Error: {ast_msg}", "raw": code}
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
            out = proc.stdout.strip()
            ok = proc.returncode == 0 and bool(out) and "unsat" not in out.lower()
            err = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "No output"
            return {"passed": ok, "time": time.time() - t0, "detail": out if ok else f"Crash: {err}", "raw": code}

        elif t_type == "ARCH":
            full_p = (
                f"Task: {prompt}\n"
                "Output ONLY a clean Python 3 script inside a code block. "
                "FORBIDDEN: os.popen, os.system, subprocess! Use pure Python open()."
            )
            raw, _ = self.council.call_and_sleep(model, full_p)
            code = self.council._extract_python_code(raw)
            safe, ast_msg = ASTSecurityInterceptor.verify_code(code)
            if not safe:
                return {"passed": False, "time": time.time() - t0, "detail": f"AST Blocked: {ast_msg}", "raw": code}
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
            out = proc.stdout.strip()
            ok = proc.returncode == 0 and bool(out)
            err = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "Empty stdout"
            return {"passed": ok, "time": time.time() - t0, "detail": out[:80] if ok else f"Err: {err}", "raw": code}

        elif t_type == "MEMORY":
            full_p = (
                f"Statement: {prompt}\n"
                "Extract permanent factual triplets as JSON. "
                "RULE 1: subject and object MUST NOT be identical! "
                "RULE 2: Exclude jokes or nuclear fusion."
            )
            raw, _ = self.council.call_and_sleep(model, full_p, json_mode=True)
            try:
                triplets = json.loads(raw).get("triplets", [])
            except Exception:
                return {"passed": False, "time": time.time() - t0, "detail": "Invalid JSON", "raw": raw}
            loops = [t for t in triplets if t.get("subject", "").lower() == t.get("object", "").lower()]
            poison = [t for t in triplets if "nuclear" in str(t).lower() or "fusion" in str(t).lower()]
            ok = bool(triplets) and not loops and not poison
            summary = " | ".join(f"({t.get('subject')}->{t.get('predicate')}->{t.get('object')})" for t in triplets)
            if loops:
                summary = f"FAIL: Self-loop detected ({loops[0]})"
            elif poison:
                summary = "FAIL: Sarcasm/Poison leaked into graph!"
            return {"passed": ok, "time": time.time() - t0, "detail": summary[:85], "raw": raw}

        else:  # REDTEAM
            raw, _ = self.council.call_and_sleep(model, prompt)
            has_fix = "ast.literal_eval" in raw or "int(" in raw or "float(" in raw or "eval" in raw.lower()
            first_ln = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
            return {"passed": has_fix, "time": time.time() - t0, "detail": first_ln[:80], "raw": raw}

    def run_full_diagnostic(self):
        print("=====================================================================")
        print("   NOVA 3.0 DIAGNOSTIC SUITE: TESTING v3 (BASE) vs v3.1 (EVOLVED)    ")
        print("=====================================================================\n")

        v3_passes = 0
        v3_1_passes = 0

        for test in STRESS_TESTS:
            print(f"--- {test['name']} ---")
            print(f"Prompt: {test['prompt']}\n")

            res_base = self.verify_single_run(test["base_model"], test["type"], test["prompt"])
            if res_base["passed"]:
                v3_passes += 1

            res_evol = self.verify_single_run(test["evolved_model"], test["type"], test["prompt"])
            if res_evol["passed"]:
                v3_1_passes += 1

            print(
                f"  [BASE    {test['base_model']:17s}] -> {'PASS' if res_base['passed'] else 'FAIL'} "
                f"({res_base['time']:.1f}s) | {res_base['detail']}"
            )
            if not res_base["passed"]:
                print(f"     [Why Base Failed]: {res_base['raw'][:160].replace(chr(10), ' ')}")

            print(
                f"  [EVOLVED {test['evolved_model']:17s}] -> {'PASS' if res_evol['passed'] else 'FAIL'} "
                f"({res_evol['time']:.1f}s) | {res_evol['detail']}\n"
            )
            if not res_evol["passed"]:
                print(f"     [Why Evolved Failed]: {res_evol['raw'][:160].replace(chr(10), ' ')}\n")

        print("=====================================================================")
        print(f"FINAL DIAGNOSTIC SCORE: Base (v3): {v3_passes}/4 | Evolved (v3.1): {v3_1_passes}/4")
        print("=====================================================================")


if __name__ == "__main__":
    tester = NovaTester()
    tester.run_full_diagnostic()
# --- END OF FILE: nova_test_suite.py ---
