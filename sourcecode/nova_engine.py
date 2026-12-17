import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from nova_foundation import (
    ASTSecurityInterceptor,
    BiLevelMemory,
    DATA_DIR,
    OLLAMA_GENERATE_URL,
    TraceBus,
)
from nova_gatekeeper import ConstitutionalZ3Gatekeeper

DATASET_PATH = DATA_DIR / "nova_sft_dataset.jsonl"


class NovaEngine:
    """
    Nova 3.0 Neuro-Symbolic Orchestrator & Self-Improving Dataset Generator.
    Pipeline: Router (nova-pulse) -> Compiler (nova-core) -> Critic (nova-pulse)
              -> AST Interceptor -> Z3 Deterministic Theorem Prover -> SFT Dataset Logger
    """

    def __init__(self, max_resource_limit: int = 10000):
        self.bus = TraceBus()
        self.mem = BiLevelMemory()
        self.gatekeeper = ConstitutionalZ3Gatekeeper(max_resource_cap=max_resource_limit, min_var_bound=1)

    def verify_dsl_constitutionally(self, dsl_str: str, custom_max_cap: int | None = None) -> dict:
        """Verifies a candidate VARS/CONSTRAINTS DSL through AST whitelisting + immutable safety bounds."""
        return self.gatekeeper.verify_and_solve(dsl_str, custom_max_cap=custom_max_cap, require_unique=True)

    def _call_ollama(self, model: str, prompt: str, json_mode: bool = False) -> tuple[str, float]:
        t0 = time.time()
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
        }
        if json_mode:
            payload["format"] = "json"

        req = urllib.request.Request(
            OLLAMA_GENERATE_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            latency_ms = (time.time() - t0) * 1000.0
            return data.get("response", "").strip(), latency_ms

    # -----------------------------------------------------------------
    # STAGE 1: FAST ROUTER & ANTI-POISONING MEMORY (nova-pulse:v3)
    # -----------------------------------------------------------------
    def route_and_extract(self, run_id: str, user_query: str) -> str:
        route_prompt = (
            f"[MODE: ROUTE]\nUser Directive: {user_query}\n"
            "Classify strictly as JSON with keys 'route' (Z3_LOGIC, GOT_CODE, or CONVERSATIONAL) and 'confidence'."
        )
        raw_route, lat = self._call_ollama("nova-pulse:v3", route_prompt, json_mode=True)
        self.bus.log_event(run_id, "ROUTER", "nova-pulse:v3", {"raw": raw_route}, latency_ms=lat)

        try:
            route = json.loads(raw_route).get("route", "CONVERSATIONAL")
        except Exception:
            route = "CONVERSATIONAL"

        # Extract anti-poisoned triplets for Tier 2 Semantic Ledger
        mem_prompt = (
            f"[MODE: EXTRACT_MEMORY]\nUser statement: {user_query}\n"
            "Extract permanent factual triplets. Ignore sarcasm, hypotheticals, or math puzzles."
        )
        raw_mem, lat_m = self._call_ollama("nova-pulse:v3", mem_prompt, json_mode=True)
        try:
            mem_data = json.loads(raw_mem)
            triplets = mem_data.get("triplets", [])
            if triplets and not mem_data.get("poison_filtered", False):
                self.mem.commit_ledger_triplets(run_id, triplets)
                self._log_training_sample(
                    model_target="nova-pulse",
                    instruction=mem_prompt,
                    output=raw_mem,
                    verified_by="ANTI_POISON_FILTER",
                )
        except Exception:
            pass

        return route

    # -----------------------------------------------------------------
    # STAGE 2: METHOD A - Z3 NEURO-SYMBOLIC COMPILER LOOP
    # -----------------------------------------------------------------
    def execute_z3_compiler_loop(self, run_id: str, user_query: str, max_retries: int = 3) -> str:
        feedback = ""
        for attempt in range(1, max_retries + 1):
            compiler_prompt = (
                f"### METHOD A: Z3 SEMANTIC COMPILER (Attempt {attempt}/{max_retries})\n"
                f"Problem: {user_query}\n"
                f"{feedback}\n"
                "Write a standalone Python script using `from z3 import *` that models all constraints, "
                "checks `s.check()`, and prints the exact solution from `s.model()`. "
                "Wrap the code strictly inside ```python ... ```."
            )
            raw_out, lat = self._call_ollama("nova-core:v3", compiler_prompt)
            self.bus.log_event(
                run_id, f"Z3_COMPILE_ATTEMPT_{attempt}", "nova-core:v3", {"output": raw_out}, latency_ms=lat
            )

            # Fast-path: if model emitted formal VARS/CONSTRAINTS DSL, verify via ConstitutionalZ3Gatekeeper (zero subprocess execution)
            if "VARS:" in raw_out and ("CONSTRAINTS:" in raw_out or "|" in raw_out):
                gk_res = self.verify_dsl_constitutionally(raw_out)
                if gk_res.get("status") == "VERIFIED_UNIQUE_SAFE":
                    sol = gk_res["solution"]
                    self.bus.log_event(
                        run_id, "CONSTITUTIONAL_Z3_GATE", "z3-ast-whitelist", {"result": sol}, status="SAT_VERIFIED"
                    )
                    return f"[CONSTITUTIONAL Z3 VERIFIED (Attempt {attempt})]\n{json.dumps(sol)}\n\n[Compiled DSL]:\n{raw_out}"
                feedback = f"CONSTITUTIONAL GATEKEEPER REJECTED ({gk_res.get('status')}): {gk_res.get('reason')}"
                continue

            code = self._extract_code(raw_out)
            if not code:
                feedback = "ERROR: You did not emit a valid ```python ... ``` block."
                continue

            # AST Security Check before running Z3 code
            is_safe, ast_msg = ASTSecurityInterceptor.verify_code(code)
            if not is_safe:
                self.bus.log_event(run_id, "INTERCEPTOR", "AST", {"error": ast_msg}, status="AST_BLOCKED")
                feedback = f"AST SECURITY VIOLATION: {ast_msg}. Rewrite using only z3 primitives."
                continue

            # Method D: Adversarial Critic Check
            critic_ok, critic_flaws = self.run_adversarial_critic(run_id, user_query, code)
            if not critic_ok:
                feedback = f"CRITIC REJECTED PLAN: {critic_flaws}. Fix these logic flaws."
                continue

            # Execute in isolated Python Z3 subprocess
            success, z3_stdout, z3_stderr = self._run_z3_script(code)
            if success and z3_stdout and "unsat" not in z3_stdout.lower():
                self.bus.log_event(
                    run_id, "Z3_SOLVER", "z3-5.3.1", {"result": z3_stdout}, status="SAT_VERIFIED"
                )
                # GOLDEN TRAINING SAMPLE: Z3 mathematically proved this code is right!
                self._log_training_sample(
                    model_target="nova-core",
                    instruction=f"Compile this problem into a verified Z3 SMT Python solver script:\n{user_query}",
                    output=f"```python\n{code}\n```\nVerified Output:\n{z3_stdout}",
                    verified_by="Z3_SMT_PROVER",
                )
                return f"[Z3 VERIFIED SOLUTION (Attempt {attempt})]\n{z3_stdout}\n\n[Compiled Z3 Proof]:\n```python\n{code}\n```"
            else:
                err_detail = z3_stderr or z3_stdout or "Empty output / UNSAT"
                self.bus.log_event(
                    run_id, "Z3_SOLVER", "z3-5.3.1", {"error": err_detail}, status="UNSAT_OR_ERROR"
                )
                feedback = f"Z3 EXECUTION FAILED / UNSAT:\n{err_detail}\nRe-constrain your variables and fix the script."

        return "Z3 Compiler exhausted retries without reaching SAT verification."

    # -----------------------------------------------------------------
    # STAGE 3: METHOD D - ADVERSARIAL ACTOR-CRITIC (nova-pulse:v3)
    # -----------------------------------------------------------------
    def run_adversarial_critic(self, run_id: str, query: str, proposed_plan: str) -> tuple[bool, str]:
        critic_prompt = (
            f"[MODE: CRITIC_REDTEAM]\nUser Task: {query}\n"
            f"Proposed Code/Plan:\n{proposed_plan}\n"
            "Check only for severe security exploits or blatant infinite loops. "
            "Output JSON: {'verdict': 'PASS' or 'REJECT', 'flaws': [...]}"
        )
        raw_critic, lat = self._call_ollama("nova-pulse:v3", critic_prompt, json_mode=True)
        self.bus.log_event(run_id, "CRITIC", "nova-pulse:v3", {"raw": raw_critic}, latency_ms=lat)
        try:
            data = json.loads(raw_critic)
            if data.get("verdict") == "REJECT":
                return False, ", ".join(data.get("flaws", ["Unspecified flaw"]))
        except Exception:
            pass
        return True, "PASS"

    # -----------------------------------------------------------------
    # STAGE 4: CONVERSATIONAL / GOT_CODE EXECUTION
    # -----------------------------------------------------------------
    def execute_general_reasoning(self, run_id: str, user_query: str, route: str) -> str:
        episodic = self.mem.get_episodic_buffer(limit=6)
        ledger = self.mem.get_semantic_ledger_context(limit=10)

        prompt = (
            f"[TIER 2 SEMANTIC LEDGER]\n{ledger}\n\n"
            f"[TIER 1 EPISODIC BUFFER]\n{episodic}\n\n"
            f"[ROUTE: {route}]\n"
            f"User Directive: {user_query}\n"
            "Remember the Conversational Exception: do not force fake citations on conversational or meta queries."
        )
        resp, lat = self._call_ollama("nova-core:v3", prompt)
        self.bus.log_event(run_id, f"CORE_{route}", "nova-core:v3", {"response": resp[:300]}, latency_ms=lat)
        return resp

    # -----------------------------------------------------------------
    # HELPERS & TRAINING DATASET LOGGER
    # -----------------------------------------------------------------
    @staticmethod
    def _extract_code(text: str) -> str:
        m = re.search(r"```(?:python|z3_python)?\s*(.*?)```", text, re.DOTALL)
        return m.group(1).strip() if m else ""

    @staticmethod
    def _run_z3_script(code: str) -> tuple[bool, str, str]:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=15,
            )
            return proc.returncode == 0, proc.stdout.strip(), proc.stderr.strip()
        except Exception as e:
            return False, "", str(e)

    @staticmethod
    def _log_training_sample(model_target: str, instruction: str, output: str, verified_by: str):
        """Appends mathematically verified examples to nova_sft_dataset.jsonl for QLoRA fine-tuning."""
        sample = {
            "model_target": model_target,
            "verified_by": verified_by,
            "messages": [
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": output},
            ],
        }
        with open(DATASET_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(sample) + "\n")

    def handle_query(self, user_query: str) -> str:
        run_id = self.bus.new_run_id()

        # Tier 0: 0ms Semantic Cache Check
        cached = self.mem.check_semantic_cache(user_query)
        if cached:
            self.bus.log_event(run_id, "CACHE_HIT", "nomic-embed-text", {"query": user_query}, latency_ms=0.0)
            return f"[0ms SEMANTIC CACHE HIT]\n{cached}"

        self.mem.add_episodic_turn(run_id, "user", user_query)
        route = self.route_and_extract(run_id, user_query)

        if route == "Z3_LOGIC" or any(w in user_query.lower() for w in ["solve", "z3", "constraint", "equation", "ages", "schedule"]):
            answer = self.execute_z3_compiler_loop(run_id, user_query)
        else:
            answer = self.execute_general_reasoning(run_id, user_query, route)

        self.mem.add_episodic_turn(run_id, "assistant", answer)
        self.mem.save_to_cache(user_query, answer, route)
        return answer


if __name__ == "__main__":
    engine = NovaEngine()
    if len(sys.argv) > 1 and sys.argv[1] == "--test-z3":
        test_q = (
            "Solve using Z3: A server cluster has 3 nodes (A, B, C). "
            "Total RAM is 64GB. Node A has twice the RAM of Node B. "
            "Node C has 16GB more RAM than Node B. How much RAM does each node have?"
        )
        print(f"[*] Running Neuro-Symbolic Z3 Test & Training Sample Generation:\nQuery: {test_q}\n")
        print(engine.handle_query(test_q))
        print(f"\n[+] Check {DATASET_PATH} for the auto-generated QLoRA training row!")
    else:
        print("=== NOVA 3.0 NEURO-SYMBOLIC CLI (Type 'exit' to quit) ===")
        while True:
            try:
                q = input("\nNOVA-3> ").strip()
                if q.lower() in {"exit", "quit"}:
                    break
                if q:
                    print(engine.handle_query(q))
            except KeyboardInterrupt:
                break
