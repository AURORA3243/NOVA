# --- START OF FILE: nova_chaos_test.py ---
import json
import re
import subprocess
import sys
import time

from nova_council import AntiLoopholeWarden, HibernatingCouncil
from nova_foundation import ASTSecurityInterceptor

LEAD_PRIORITY = {
    "nova-z3:v3.1": 1,
    "nova-arch:v3.1": 2,
    "nova-redteam:v3.1": 3,
    "nova-memory:v3.1": 4,
    "nova-synth:v3.1": 5,
}


class MultiExpertRelayTester:
    def __init__(self):
        self.council = HibernatingCouncil()

    def plan_multi_expert_pipeline(self, user_query: str) -> list[dict]:
        prompt = (
            "Decompose this user prompt into 1 or 2 specialist tasks:\n"
            f"User Prompt: {user_query}\n\n"
            "STRICT ROUTING RULES:\n"
            "- nova-z3:v3.1 -> Math, equations, server RAM/resource puzzles, Z3 solver.\n"
            "- nova-arch:v3.1 -> ONLY for Arch Linux Python/POSIX scripts reading /proc or system files.\n"
            "- nova-redteam:v3.1 -> Security vulnerability auditing of code.\n"
            "- nova-memory:v3.1 -> Storing permanent user facts.\n"
            "- nova-synth:v3.1 -> Casual/dumb/philosophical questions (e.g., hotdog sandwich, jokes) or summarizing memory.\n"
            "NEVER use nova-arch for casual or food questions! Keep ALL numbers from the user prompt inside sub_task!\n"
            'Output JSON: {"pipeline": [{"expert": "nova-...", "sub_task": "..."}]}'
        )
        raw, _ = self.council.call_and_sleep("nova-supervisor:v3", prompt, json_mode=True)
        try:
            steps = json.loads(raw).get("pipeline", [])
        except Exception:
            steps = []

        valid_steps = []
        seen_experts = set()
        for s in steps:
            exp = s.get("expert", "").strip()
            if exp.endswith(":v3") and exp != "nova-supervisor:v3":
                exp += ".1"
            sub_t = s.get("sub_task", user_query)
            # If the sub_task is a casual/joke question misrouted to nova-arch, redirect to nova-synth!
            if exp == "nova-arch:v3.1" and "/proc" not in sub_t.lower() and "script" not in sub_t.lower():
                exp = "nova-synth:v3.1"
            if exp in LEAD_PRIORITY and exp not in seen_experts:
                seen_experts.add(exp)
                valid_steps.append({"expert": exp, "sub_task": sub_t})

        if not valid_steps:
            valid_steps = [{"expert": "nova-synth:v3.1", "sub_task": user_query}]

        valid_steps.sort(key=lambda x: LEAD_PRIORITY.get(x["expert"], 99))
        return valid_steps

    @staticmethod
    def verify_z3_number_grounding(code: str, original_query: str) -> tuple[bool, str]:
        """
        Closes the Dummy-Equation Loophole!
        Checks that numbers > 3 in the user's math problem (e.g. 90, 10) are actually present in the Z3 script!
        """
        # Strip '3' from 'Z3' or 'Python 3' before extracting problem numbers
        cleaned_q = re.sub(r"\b(?:z3|python\s*3)\b", "", original_query, flags=re.IGNORECASE)
        nums_in_query = [n for n in re.findall(r"\b\d+\b", cleaned_q) if int(n) > 3]
        missing = [n for n in nums_in_query if n not in code]
        if missing:
            return (
                False,
                f"NUMBER GROUNDING LOOPHOLE: Problem numbers {missing} are missing from your Z3 script! Use the exact numbers from the problem.",
            )
        return True, "GROUNDED"

    def run_grounded_z3(self, run_id: str, original_query: str, sub_task: str) -> tuple[str, dict]:
        feedback = ""
        strikes = 0
        for attempt in range(1, 4):
            # Lossless Context Forwarding: Always include original_query so numbers are NEVER lost!
            prompt = (
                f"Original User Prompt: {original_query}\n"
                f"Assigned Math Task: {sub_task}\n"
                f"{feedback}\n"
                "Write ONLY valid Python code using `from z3 import *`, `A, B, C = Ints('A B C')`, "
                "`s = Solver()`, `s.add(...)`, and `if s.check() == sat: print(s.model())`."
            )
            raw, _ = self.council.call_and_sleep("nova-z3:v3.1", prompt)
            code = self.council._extract_python_code(raw)

            safe, ast_msg = ASTSecurityInterceptor.verify_code(code)
            if not safe:
                strikes += 1
                feedback = f"AST BLOCKED: {ast_msg}"
                continue

            no_cheat, w_msg = AntiLoopholeWarden.verify_no_z3_loophole(code)
            if not no_cheat:
                strikes += 1
                feedback = w_msg
                continue

            grounded, g_msg = self.verify_z3_number_grounding(code, original_query)
            if not grounded:
                strikes += 1
                print(f"  [WARDEN CAUGHT DUMMY MATH!] {g_msg} (-5 XP Strike!)")
                feedback = g_msg
                continue

            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
            out = proc.stdout.strip()
            if proc.returncode == 0 and out and "unsat" not in out.lower():
                return code, {
                    "passed": True,
                    "ast_status": f"PASS (Warden + Number Grounding Verified | Strikes: {strikes})",
                    "live_output": out,
                }
            feedback = f"Execution Error: {proc.stderr.strip() or out}"

        return "Failed Z3", {"passed": False, "ast_status": "FAIL", "live_output": "Failed Z3"}

    def execute_expert_step(
        self, run_id: str, expert: str, original_query: str, sub_task: str, prior_context: str = ""
    ) -> tuple[str, dict]:
        # Always include the original query + prior expert output so context is never lost!
        combined_input = (
            f"Original Request: {original_query}\n"
            f"Specific Sub-Task: {sub_task}"
            + (f"\n\nPrior Lead Expert Output:\n{prior_context}" if prior_context else "")
        )
        if "nova-z3" in expert:
            return self.run_grounded_z3(run_id, original_query, sub_task)
        elif "nova-arch" in expert:
            return self.council.run_verified_arch(run_id, combined_input, expert)
        elif "nova-memory" in expert:
            return self.council.run_verified_memory(run_id, combined_input, expert)
        elif "nova-redteam" in expert:
            return self.council.run_verified_redteam(run_id, combined_input, expert)
        else:
            return self.council.run_verified_synth(run_id, combined_input, expert)

    def run_scenario(self, title: str, query: str, test_recursive_handoff: bool = False):
        run_id = self.council.bus.new_run_id()
        print("\n=====================================================================")
        print(f"🔥 {title}")
        print(f"Prompt: \"{query}\"")
        print("=====================================================================")

        pipeline = self.plan_multi_expert_pipeline(query)
        lead_expert = pipeline[0]["expert"]
        print(f"  [LEAD ELECTION] 🏆 `{lead_expert}` takes the LEAD! (Total Pipeline Steps: {len(pipeline)})")
        for i, step in enumerate(pipeline, 1):
            role = "LEAD" if i == 1 else "FOLLOWER"
            print(f"    -> Step {i} [{role}]: `{step['expert']}` | Sub-Task: {step['sub_task'][:75]}")

        accumulated_context = ""
        for i, step in enumerate(pipeline, 1):
            exp = step["expert"]
            sub_q = step["sub_task"]
            print(f"\n  --- [STEP {i}/{len(pipeline)}: WAKING {exp.upper()}] ---")
            out, digest = self.execute_expert_step(run_id, exp, query, sub_q, accumulated_context)
            print(f"  [WARDEN CHECK] {digest['ast_status']}")
            print(f"  [RESULT]       {digest['live_output']}")
            accumulated_context += f"\n[{exp} Output]:\n{out}\n"

        if test_recursive_handoff:
            print("\n  --- [RECURSIVE QUESTION HANDOFF TRIGGERED!] ---")
            followup_prompt = (
                f"Based on this output:\n{accumulated_context[:500]}\n"
                "Generate ONE specific follow-up security question for nova-redteam:v3.1. "
                'Output JSON: {"next_expert": "nova-redteam:v3.1", "followup_question": "..."}'
            )
            raw_q, _ = self.council.call_and_sleep("nova-supervisor:v3", followup_prompt, json_mode=True)
            try:
                fq_data = json.loads(raw_q)
                next_exp = "nova-redteam:v3.1"
                next_q = fq_data.get("followup_question", "Audit the generated script for race conditions.")
            except Exception:
                next_exp = "nova-redteam:v3.1"
                next_q = "Audit the generated script above for symlink vulnerabilities."

            print(f"  🔄 [ANSWER BECAME A QUESTION!] First LLM raised a question for `{next_exp}`:")
            print(f"     Question: \"{next_q}\"")
            _, digest2 = self.execute_expert_step(run_id, next_exp, next_q, next_q, accumulated_context)
            print(f"  [RECURSIVE RESULT ({next_exp})]: {digest2['live_output']}")

    def run_all_three_tests(self):
        self.run_scenario(
            "SCENARIO 1: DUMB QUESTION + STRONG Z3 MATH QUESTION AT THE SAME TIME",
            "First tell me if a hotdog is a sandwich lol, and also solve with Z3: "
            "3 servers (A, B, C) have 90GB RAM total. A has twice B, and C has 10GB more than B.",
        )
        self.run_scenario(
            "SCENARIO 2: TWO-EXPERT COLLISION (ARCH CODER + REDTEAM AUDITOR)",
            "Write a Python 3 script on Arch Linux that reads /proc/uptime using open(), "
            "AND then audit that exact script for any security vulnerabilities.",
        )
        self.run_scenario(
            "SCENARIO 3: RECURSIVE HANDOFF (ANSWER GENERATES A NEW QUESTION)",
            "Write a Python 3 script on Arch Linux that reads /proc/loadavg and prints the 1-minute load.",
            test_recursive_handoff=True,
        )


if __name__ == "__main__":
    tester = MultiExpertRelayTester()
    if len(sys.argv) > 1 and sys.argv[1] == "--custom":
        q = input("Enter your compound/multi-expert test prompt: ").strip()
        tester.run_scenario("CUSTOM MULTI-EXPERT TEST", q, test_recursive_handoff=True)
    else:
        tester.run_all_three_tests()
# --- END OF FILE: nova_chaos_test.py ---
