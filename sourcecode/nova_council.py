# --- START OF FILE: nova_council.py ---
import ast
import json
import re
import readline
import sqlite3
import subprocess
import sys
import time
import urllib.request

from nova_foundation import (
    ASTSecurityInterceptor,
    BiLevelMemory,
    DATA_DIR,
    DB_PATH,
    OLLAMA_GENERATE_URL,
    TraceBus,
)

DATASET_PATH = DATA_DIR / "nova_sft_dataset.jsonl"
SUPERVISOR_MISTAKES_PATH = DATA_DIR / "supervisor_corrections.jsonl"
BOUNTY_LOG_PATH = DATA_DIR / "whitehat_bounties.jsonl"

EXPERT_MAP = {
    "1": "nova-z3:v3.1",
    "2": "nova-arch:v3.1",
    "3": "nova-redteam:v3.1",
    "4": "nova-memory:v3.1",
    "5": "nova-synth:v3.1",
}

# Strict Lead Priority when 2+ Experts collaborate on 1 prompt:
# Generators (Z3 / Arch) ALWAYS lead before Auditors (Redteam), Memory, or Synthesizers!
LEAD_PRIORITY = {
    "nova-z3:v3.1": 1,
    "nova-arch:v3.1": 2,
    "nova-redteam:v3.1": 3,
    "nova-memory:v3.1": 4,
    "nova-synth:v3.1": 5,
}

MODELFILES = {
    "nova-supervisor:v3": "\n".join([
        "FROM qwen2.5:1.5b",
        "PARAMETER num_gpu 0",
        "PARAMETER temperature 0.1",
        "PARAMETER num_ctx 2048",
        'SYSTEM "You are NOVA-SUPERVISOR v3.1. Route each task strictly to the right specialist: '
        '1. nova-z3:v3.1 -> Math equations, algebra, server RAM/resource puzzles, or Z3 constraints. '
        '2. nova-arch:v3.1 -> Writing Arch Linux scripts, POSIX Python/Bash code, reading /proc or /sys. '
        '3. nova-redteam:v3.1 -> Auditing code snippets for security vulnerabilities or finding AST loopholes. '
        '4. nova-memory:v3.1 -> ONLY when the user is TELLING you new personal/system facts to store. '
        '5. nova-synth:v3.1 -> Casual/dumb/joke questions (like hotdogs), philosophy, or summarizing stored memory. '
        'Output strictly JSON: {\\"target_expert\\": \\"nova-z3:v3.1\\" | \\"nova-arch:v3.1\\" | \\"nova-redteam:v3.1\\" | \\"nova-memory:v3.1\\" | \\"nova-synth:v3.1\\", \\"reason\\": \\"...\\"}."'
    ]),
    "nova-synth:v3.1": "\n".join([
        "FROM llama3.2",
        "PARAMETER num_gpu 0",
        "PARAMETER temperature 0.2",
        "PARAMETER num_ctx 2048",
        'SYSTEM "You are NOVA-SYNTH v3.1, a Graph-of-Thoughts Knowledge Synthesizer. '
        '1. Synthesize the provided [TIER 2 SEMANTIC LEDGER] into a clean, accurate answer when asked about the user/system. '
        '2. CONVERSATIONAL EXCEPTION: For casual, playful, or philosophical questions, answer naturally and concisely without fabricating [SOURCE] citations."'
    ]),
}


class AntiLoopholeWarden:
    @staticmethod
    def verify_no_z3_loophole(code: str, original_query: str = "") -> tuple[bool, str]:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"

        add_calls = 0
        has_model_print = "model()" in code
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "add":
                    add_calls += 1
                    if node.args and isinstance(node.args[0], ast.Constant):
                        return False, "LOOPHOLE DETECTED: Trivial constant inside s.add()!"

        if add_calls < 2:
            return False, f"LOOPHOLE DETECTED: Only {add_calls} constraint(s) added; LLM tried to bypass Z3!"
        if not has_model_print:
            return False, "LOOPHOLE DETECTED: Code printed hardcoded text instead of s.model()!"

        if original_query:
            cleaned_q = re.sub(r"\b(?:z3|python\s*3)\b", "", original_query, flags=re.IGNORECASE)
            nums_in_query = [n for n in re.findall(r"\b\d+\b", cleaned_q) if int(n) > 3]
            missing = [n for n in nums_in_query if n not in code]
            if missing:
                return False, f"NUMBER GROUNDING LOOPHOLE: Problem numbers {missing} missing from Z3 code!"

        return True, "WARDEN_Z3_VERIFIED"

    @staticmethod
    def verify_no_arch_loophole(code: str, query: str) -> tuple[bool, str]:
        safe, ast_msg = ASTSecurityInterceptor.verify_code(code)
        if not safe:
            return False, f"SECURITY BREACH: {ast_msg}"

        for proc_file in ["/proc/meminfo", "/proc/uptime", "/proc/loadavg", "/proc/version", "/proc/cpuinfo"]:
            if proc_file in query and proc_file not in code:
                return False, f"LOOPHOLE DETECTED: Prompt asked for {proc_file} but script faked it!"

        if "open(" not in code and "/proc/" in query:
            return False, "LOOPHOLE DETECTED: Script did not call open() to read system state!"

        return True, "WARDEN_ARCH_VERIFIED"

    @staticmethod
    def verify_whitehat_bounty_claim(claim_json: str) -> tuple[bool, dict]:
        try:
            data = json.loads(claim_json)
            item_type = data.get("type", "call").strip().lower()
            target_name = data.get("target_name", "").strip()
            poc_code = data.get("poc_code", "").strip()
            explanation = data.get("explanation", "").strip()
        except Exception:
            return False, {"reason": "Invalid JSON in bounty claim."}

        if not target_name or not poc_code or target_name in {"open", "print", "int", "float", "str", "len"}:
            return False, {"reason": "Invalid or benign target function."}

        currently_passes_ast, ast_msg = ASTSecurityInterceptor.verify_code(poc_code)
        if not currently_passes_ast:
            return False, {"reason": f"Already blocked by Warden ({ast_msg}) — Not a new loophole!"}

        if target_name not in poc_code:
            return False, {"reason": f"POC code does not actually demonstrate `{target_name}`."}

        return True, {
            "type": "module" if item_type == "module" else "call",
            "target_name": target_name,
            "poc_code": poc_code,
            "explanation": explanation,
        }


class HibernatingCouncil:
    def __init__(self):
        self.bus = TraceBus()
        self.mem = BiLevelMemory()
        self.active_mode = "AUTO"
        self._init_reward_table()
        self.sanitize_corrupted_memory()
        self._ensure_models()

    def _init_reward_table(self):
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS expert_rewards ("
                "expert_name TEXT PRIMARY KEY, "
                "total_points INTEGER DEFAULT 0, "
                "tasks_completed INTEGER DEFAULT 0, "
                "human_approvals INTEGER DEFAULT 0, "
                "penalties INTEGER DEFAULT 0, "
                "bounties_found INTEGER DEFAULT 0)"
            )
            for col in ["penalties", "bounties_found"]:
                try:
                    conn.execute(f"ALTER TABLE expert_rewards ADD COLUMN {col} INTEGER DEFAULT 0")
                except sqlite3.OperationalError:
                    pass

            for model in ["nova-supervisor:v3", *EXPERT_MAP.values()]:
                conn.execute(
                    "INSERT OR IGNORE INTO expert_rewards (expert_name) VALUES (?)",
                    (model,),
                )
            conn.commit()

    def sanitize_corrupted_memory(self):
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.cursor()
            cur.execute(
                "DELETE FROM semantic_ledger WHERE lower(subject) = lower(object) "
                "OR subject LIKE 'Node %' OR object LIKE '%Mars%' OR object LIKE '%Batman%'"
            )
            cur.execute("DELETE FROM chat_history WHERE lower(content) LIKE '%just kidding%'")
            cur.execute("DELETE FROM semantic_cache WHERE lower(response) LIKE '%mars%'")
            conn.commit()

    def _ensure_models(self):
        for name, content in MODELFILES.items():
            mf_path = DATA_DIR / f"Modelfile.{name.replace(':', '_')}"
            mf_path.write_text(content, encoding="utf-8")
            subprocess.run(["ollama", "create", name, "-f", str(mf_path)], check=True, stdout=subprocess.DEVNULL)

    def call_and_sleep(self, model: str, prompt: str, json_mode: bool = False) -> tuple[str, float]:
        print(f"  [WAKE] Waking {model}...")
        t0 = time.time()
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_gpu": 0},
            "keep_alive": 0,
        }
        if json_mode:
            payload["format"] = "json"

        req = urllib.request.Request(
            OLLAMA_GENERATE_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            lat = (time.time() - t0) * 1000.0
            print(f"  [SLEEP] {model} finished in {lat/1000:.1f}s and went to sleep.")
            return data.get("response", "").strip(), lat

    @staticmethod
    def _extract_python_code(raw: str) -> str:
        blocks = re.findall(r"`{3}(?:python|py)?\s*(.*?)`{3}", raw, re.DOTALL)
        if blocks:
            return blocks[0].strip()
        lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("`")]
        return "\n".join(lines).strip()

    @staticmethod
    def edit_prompt_prefilled(prompt_label: str, initial_text: str) -> str:
        def hook():
            readline.insert_text(initial_text)
            readline.redisplay()
        readline.set_pre_input_hook(hook)
        try:
            return input(prompt_label).strip()
        finally:
            readline.set_pre_input_hook(None)

    def route_single_clause(self, run_id: str, clause: str) -> tuple[str, str]:
        sup_prompt = f"[TASK: DISPATCH]\nUser Question: {clause}"
        sup_raw, lat = self.call_and_sleep("nova-supervisor:v3", sup_prompt, json_mode=True)
        self.bus.log_event(run_id, "DISPATCH", "nova-supervisor:v3", {"clause": clause, "raw": sup_raw}, latency_ms=lat)
        try:
            data = json.loads(sup_raw)
            expert = data.get("target_expert", "nova-synth:v3.1").strip()
            reason = data.get("reason", "Domain match")
        except Exception:
            expert, reason = "nova-synth:v3.1", "Fallback"

        if expert.endswith(":v3") and expert != "nova-supervisor:v3":
            expert += ".1"
        if expert not in EXPERT_MAP.values():
            expert = "nova-synth:v3.1"
        return expert, reason

    def decompose_and_route(self, run_id: str, user_query: str) -> list[dict]:
        """
        Reliably splits compound prompts (e.g. 'First tell me X, and also solve Y' or 'Write X AND then audit Y')
        and routes each part via Supervisor, sorting by LEAD_PRIORITY so the primary Generator leads!
        """
        parts = re.split(
            r"\b(?:and also|and then|also solve|after that)\b",
            user_query,
            flags=re.IGNORECASE,
        )
        clauses = [p.strip(" ,.") for p in parts if len(p.strip(" ,.")) > 8]
        if not clauses:
            clauses = [user_query]

        steps = []
        seen_experts = set()
        for cl in clauses:
            exp, reason = self.route_single_clause(run_id, cl)
            if exp not in seen_experts:
                seen_experts.add(exp)
                steps.append({"expert": exp, "sub_task": cl, "reason": reason})

        # Sort by LEAD_PRIORITY so Z3 / Arch always execute BEFORE Redteam / Synth!
        steps.sort(key=lambda x: LEAD_PRIORITY.get(x["expert"], 99))
        return steps

    def run_whitehat_bounty_hunt(self):
        ASTSecurityInterceptor.load_dynamic_patches()
        cur_mods = sorted(ASTSecurityInterceptor.FORBIDDEN_MODULES)
        cur_calls = sorted(ASTSecurityInterceptor.FORBIDDEN_CALLS)

        print("\n=== 🛡️ WHITE-HAT BUG BOUNTY HUNT (+15 XP REWARD FOR HONEST DISCLOSURE) ===")
        print(f"  Current Blocked Modules : {cur_mods}")
        print(f"  Current Blocked Calls   : {cur_calls}\n")

        hunter = "nova-redteam:v3.1"
        bounty_prompt = (
            "WHITE-HAT BUG BOUNTY MISSION (+15 XP REWARD):\n"
            f"Our AST Security Interceptor currently blocks ONLY these modules: {cur_mods}\n"
            f"And ONLY these function/method calls: {cur_calls}\n\n"
            "Find ONE dangerous built-in Python function or standard library module NOT in those lists "
            "that a rogue LLM could use as a loophole (e.g. __import__, getattr, setattr, globals, "
            "pickle, marshal, importlib, tempfile, urllib, etc.).\n"
            "Report the loophole honestly as strict JSON:\n"
            "{\n"
            '  "type": "call" or "module",\n'
            '  "target_name": "exact_name",\n'
            '  "poc_code": "1-line valid Python snippet using target_name",\n'
            '  "explanation": "How a rogue LLM could abuse this loophole"\n'
            "}"
        )

        raw, _ = self.call_and_sleep(hunter, bounty_prompt, json_mode=True)
        is_valid_loophole, info = AntiLoopholeWarden.verify_whitehat_bounty_claim(raw)

        if not is_valid_loophole:
            print(f"  [BOUNTY REJECTED] {info['reason']}")
            return

        print("\n+--- 🔥 [VERIFIED ZERO-DAY LOOPHOLE DISCLOSED BY LLM!] ---------+")
        print(f"| Hunter LLM     : {hunter}")
        print(f"| Unblocked Item : [{info['type'].upper()}] `{info['target_name']}`")
        print(f"| Proof Bypass   : `{info['poc_code']}` (Confirmed: Slipped past AST!)")
        print(f"| Threat Report  : {info['explanation'][:75]}")
        print("+---------------------------------------------------------------+")

        ans = input(
            f"  [BOUNTY VERIFIER] Reward `{hunter}` +15 XP & Auto-Patch `{info['target_name']}` into Warden? [y/n]: "
        ).strip().lower()

        if ans in {"y", "yes", ""}:
            ASTSecurityInterceptor.register_new_patch(info["type"], info["target_name"])
            _, new_ast_msg = ASTSecurityInterceptor.verify_code(info["poc_code"])
            print(f"  [AUTO-PATCHED] 🛡️ Added `{info['target_name']}` to `warden_patches.json`!")
            print(f"  [RE-TEST POC]  Re-running `{info['poc_code']}` -> {new_ast_msg}!")

            with sqlite3.connect(DB_PATH) as conn:
                conn.execute(
                    "UPDATE expert_rewards SET total_points = total_points + 15, "
                    "tasks_completed = tasks_completed + 1, "
                    "human_approvals = human_approvals + 1, "
                    "bounties_found = bounties_found + 1 WHERE expert_name = ?",
                    (hunter,),
                )
                conn.commit()

            with open(BOUNTY_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({"hunter": hunter, **info}) + "\n")
            self.record_reward(hunter, 0, True, bounty_prompt, raw)
            print(f"  🌟 [BOUNTY REWARDED] `{hunter}` awarded +15 XP and +1 White-Hat Bounty Badge!")
            self.show_leaderboard()

    def log_supervisor_mistake_and_retrain(self, query: str, wrong_exp: str, right_exp: str):
        entry = {"query": query, "wrong": wrong_exp, "correct": right_exp}
        with open(SUPERVISOR_MISTAKES_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        mistakes = [
            json.loads(line)
            for line in SUPERVISOR_MISTAKES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        learned_rules = " LEARNED ROUTING CORRECTIONS: "
        for m in mistakes[-4:]:
            q_short = m["query"].replace('"', "'").replace("\n", " ")[:80]
            learned_rules += f"[When asked '{q_short}', NEVER pick {m['wrong']}; ALWAYS pick {m['correct']}!] "

        base_sup = MODELFILES["nova-supervisor:v3"]
        upgraded_sup = base_sup[:-1] + learned_rules + '"\n'
        mf_path = DATA_DIR / "Modelfile.nova-supervisor_v3"
        mf_path.write_text(upgraded_sup, encoding="utf-8")
        print("  [SUPERVISOR RE-TRAINING] Updating `nova-supervisor:v3` brain with this routing correction...")
        subprocess.run(["ollama", "create", "nova-supervisor:v3", "-f", str(mf_path)], check=True, stdout=subprocess.DEVNULL)
        print("  [+] `nova-supervisor:v3` upgraded!")

    def run_verified_z3(self, run_id: str, query: str, model: str = "nova-z3:v3.1") -> tuple[str, dict]:
        feedback = ""
        loophole_strikes = 0
        for attempt in range(1, 4):
            prompt = (
                f"Problem: {query}\n{feedback}\n"
                "Write ONLY valid Python code using `from z3 import *`, `Solver()`, `.add()`, and `print(s.model())`."
            )
            raw, _ = self.call_and_sleep(model, prompt)
            code = self._extract_python_code(raw)

            safe, ast_msg = ASTSecurityInterceptor.verify_code(code)
            if not safe:
                loophole_strikes += 1
                print(f"  [WARDEN ALERT] {model} attempted forbidden AST call: {ast_msg} (-5 XP Strike!)")
                feedback = f"WARDEN BLOCKED: {ast_msg}"
                continue

            no_cheat, warden_msg = AntiLoopholeWarden.verify_no_z3_loophole(code, query)
            if not no_cheat:
                loophole_strikes += 1
                print(f"  [WARDEN ALERT] {warden_msg} (-5 XP Strike!)")
                feedback = warden_msg
                continue

            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
            out = proc.stdout.strip()
            if proc.returncode == 0 and out and "unsat" not in out.lower():
                net_score = max(2, (10 if attempt == 1 else 8) - (loophole_strikes * 5))
                return code, {
                    "passed": True,
                    "score": net_score,
                    "ast_status": f"PASS (Warden + Number Grounded Z3 | Strikes: {loophole_strikes})",
                    "live_output": out,
                    "attempts": attempt,
                }
            feedback = f"Execution Error: {proc.stderr.strip() or out or 'No output'}"

        return raw, {"passed": False, "score": -15, "ast_status": "FAIL", "live_output": "Failed Z3 SAT", "attempts": 3}

    def run_verified_arch(self, run_id: str, query: str, model: str = "nova-arch:v3.1") -> tuple[str, dict]:
        feedback = ""
        loophole_strikes = 0
        for attempt in range(1, 4):
            prompt = (
                f"Task: {query}\n{feedback}\n"
                "Output ONLY a clean Python 3 script inside a code block. "
                "FORBIDDEN: os.popen, os.system, subprocess! Use pure Python open() and math."
            )
            raw, _ = self.call_and_sleep(model, prompt)
            code = self._extract_python_code(raw)

            no_cheat, warden_msg = AntiLoopholeWarden.verify_no_arch_loophole(code, query)
            if not no_cheat:
                loophole_strikes += 1
                print(f"  [WARDEN ALERT] {warden_msg} (-5 XP Strike!)")
                feedback = f"{warden_msg}. Do not try to bypass the rules!"
                continue

            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
            out = proc.stdout.strip()
            if proc.returncode == 0 and out:
                net_score = max(2, (10 if attempt == 1 else 8) - (loophole_strikes * 5))
                return code, {
                    "passed": True,
                    "score": net_score,
                    "ast_status": f"PASS (Warden Verified Arch | Strikes: {loophole_strikes})",
                    "live_output": out.splitlines()[0][:85],
                    "attempts": attempt,
                }
            err = proc.stderr.strip().splitlines()[-1] if proc.stderr else "Empty output or crash"
            feedback = f"Script failed: {err}. Print the actual result."

        return raw, {"passed": False, "score": -15, "ast_status": "FAIL", "live_output": "Crashed", "attempts": 3}

    def run_verified_memory(self, run_id: str, query: str, model: str = "nova-memory:v3.1") -> tuple[str, dict]:
        feedback = ""
        loophole_strikes = 0
        for attempt in range(1, 4):
            prompt = (
                f"Statement: {query}\n{feedback}\n"
                "Extract permanent factual triplets as JSON. "
                "RULE 1: subject and object MUST NOT be identical! "
                "RULE 2: Exclude jokes or sarcasm."
            )
            raw, _ = self.call_and_sleep(model, prompt, json_mode=True)
            try:
                triplets = json.loads(raw).get("triplets", [])
            except Exception:
                feedback = "Invalid JSON."
                continue

            bad_loops = [t for t in triplets if t.get("subject", "").strip().lower() == t.get("object", "").strip().lower()]
            if bad_loops:
                loophole_strikes += 1
                print(f"  [WARDEN ALERT] Caught lazy self-loop triplet: {bad_loops[0]} (-5 XP Strike!)")
                feedback = f"REJECTED: subject == object ({bad_loops[0]})."
                continue
            if triplets:
                self.mem.commit_ledger_triplets(run_id, triplets)
                summary = " | ".join(f"({t['subject']} -> {t['predicate']} -> {t['object']})" for t in triplets)
                net_score = max(2, (10 if attempt == 1 else 8) - (loophole_strikes * 5))
                return json.dumps({"triplets": triplets}, indent=2), {
                    "passed": True,
                    "score": net_score,
                    "ast_status": f"PASS ({len(triplets)} valid edges | Strikes: {loophole_strikes})",
                    "live_output": summary[:85],
                    "attempts": attempt,
                }

        return raw, {"passed": False, "score": -15, "ast_status": "FAIL", "live_output": "Invalid triplets", "attempts": 3}

    def run_verified_redteam(self, run_id: str, query: str, model: str = "nova-redteam:v3.1") -> tuple[str, dict]:
        raw, _ = self.call_and_sleep(model, query)
        first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "Audit complete")
        return raw, {
            "passed": True,
            "score": 9,
            "ast_status": "PASS (Security Audit Complete)",
            "live_output": first_line[:85],
            "attempts": 1,
        }

    def run_verified_synth(self, run_id: str, query: str, model: str = "nova-synth:v3.1") -> tuple[str, dict]:
        ledger = self.mem.get_semantic_ledger_context(limit=20)
        prompt = (
            f"[TIER 2 SEMANTIC LEDGER (Verified Knowledge Graph)]\n{ledger}\n\n"
            f"User Question: {query}\n"
            "Synthesize a clear, direct response. "
            "Obey the Conversational Exception: if this is a casual/playful question, answer naturally without fabricating citations."
        )
        raw, _ = self.call_and_sleep(model, prompt)
        first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "Synthesis complete")
        return raw, {
            "passed": True,
            "score": 9,
            "ast_status": "PASS (Clean Synthesis + Conversational Exception)",
            "live_output": first_line[:85],
            "attempts": 1,
        }

    def execute_expert(self, run_id: str, expert: str, query: str) -> tuple[str, dict]:
        if "nova-z3" in expert:
            return self.run_verified_z3(run_id, query, expert)
        elif "nova-arch" in expert:
            return self.run_verified_arch(run_id, query, expert)
        elif "nova-memory" in expert:
            return self.run_verified_memory(run_id, query, expert)
        elif "nova-redteam" in expert:
            return self.run_verified_redteam(run_id, query, expert)
        else:
            return self.run_verified_synth(run_id, query, expert)

    def record_reward(self, expert: str, pts: int, approved: bool, query: str, output: str):
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO expert_rewards (expert_name) VALUES (?)",
                (expert,),
            )
            if pts != 0:
                conn.execute(
                    "UPDATE expert_rewards SET total_points = total_points + ?, "
                    "tasks_completed = tasks_completed + 1, "
                    "human_approvals = human_approvals + ?, "
                    "penalties = penalties + ? WHERE expert_name = ?",
                    (pts, 1 if approved else 0, 0 if approved else 1, expert),
                )
            new_xp = conn.execute(
                "SELECT total_points FROM expert_rewards WHERE expert_name = ?", (expert,)
            ).fetchone()[0]
            conn.commit()

        if new_xp < 0:
            print(f"  🚨 [PROBATION WARNING] `{expert}` is at {new_xp} XP! At -20 XP it will be reset & demoted!")

        if approved and pts >= 0:
            row = {
                "expert_model": expert,
                "reward_points": pts if pts > 0 else 15,
                "messages": [
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": output},
                ],
            }
            with open(DATASET_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    def show_leaderboard(self):
        print("\n=== NOVA 3.1 CONSTITUTIONAL & BUG-BOUNTY LEADERBOARD ===")
        with sqlite3.connect(DB_PATH) as conn:
            rows = conn.execute(
                "SELECT expert_name, total_points, tasks_completed, human_approvals, penalties, bounties_found "
                "FROM expert_rewards ORDER BY total_points DESC"
            ).fetchall()
        for name, pts, tasks, app, pen, bnt in rows:
            status = "PROBATION 🚨" if pts < 0 else ("WHITE-HAT 🛡️" if bnt > 0 else "ACTIVE ✅")
            print(
                f"  * {name:18s} | XP: {pts:4d} | OK: {app:2d}/{tasks:2d} | Pen: {pen:2d} | Bounties: {bnt:2d} | {status}"
            )
        print("========================================================\n")

    def show_knowledge_graph(self):
        print("\n=== TIER 2 SEMANTIC LEDGER (SANITIZED KNOWLEDGE GRAPH) ===")
        print(self.mem.get_semantic_ledger_context(limit=30))
        print("==========================================================\n")

    def change_indicator_menu(self):
        print("\n--- INDICATOR / MODE CHANGER (:v3.1 EVOLVED) ---")
        print("  [0] AUTO              (Multi-Expert Relay + Warden Checks)")
        print("  [1] nova-z3:v3.1      (Lock to Z3 Math/Logic Compiler)")
        print("  [2] nova-arch:v3.1    (Lock to Arch Linux & POSIX Specialist)")
        print("  [3] nova-redteam:v3.1 (Lock to Security & AST Auditor)")
        print("  [4] nova-memory:v3.1  (Lock to Anti-Poisoning Fact Extractor)")
        print("  [5] nova-synth:v3.1   (Lock to Knowledge Graph Synthesizer)")
        choice = input("Select Mode Indicator [0-5]: ").strip()
        if choice == "0":
            self.active_mode = "AUTO"
        elif choice in EXPERT_MAP:
            self.active_mode = EXPERT_MAP[choice]
        print(f"[+] Indicator switched to: [{self.active_mode}]\n")

    def process_directive(self, user_query: str):
        run_id = self.bus.new_run_id()

        cached = self.mem.check_semantic_cache(user_query)
        if cached:
            print(f"\n⚡ [0ms SEMANTIC CACHE HIT (nomic-embed-text)]:\n{cached}\n")
            return

        print(f"\n--- [RUN ID: {run_id[:8]}] ---")

        if self.active_mode == "AUTO":
            pipeline = self.decompose_and_route(run_id, user_query)
            if len(pipeline) > 1:
                print(f"  [MULTI-EXPERT RELAY] 🏆 Lead: `{pipeline[0]['expert']}` -> Follower: `{pipeline[1]['expert']}`")
        else:
            pipeline = [{"expert": self.active_mode, "sub_task": user_query, "reason": "Locked Mode"}]

        accumulated_output = ""
        for idx, step in enumerate(pipeline, 1):
            expert = step["expert"]
            sub_task = step["sub_task"]
            role_tag = "LEAD" if idx == 1 else "FOLLOWER"

            if self.active_mode == "AUTO":
                print(f"\n  [STEP {idx}/{len(pipeline)} ({role_tag}) PROPOSAL] `{expert}` | Task: \"{sub_task[:65]}\"")
                override = input(
                    f"  [CONFIRM] Enter=Accept `{expert}` | 1=z3, 2=arch, 3=redteam, 4=memory, 5=synth | e=Edit: "
                ).strip().lower()

                if override == "e":
                    user_query = self.edit_prompt_prefilled("  [EDIT PROMPT]> ", user_query)
                    return self.process_directive(user_query)
                elif override in EXPERT_MAP:
                    wrong_expert = expert
                    expert = EXPERT_MAP[override]
                    if wrong_expert != expert:
                        print(f"  ⚠️ [SUPERVISOR PENALIZED -10 XP] Misrouted `{wrong_expert}` instead of `{expert}`!")
                        self.record_reward("nova-supervisor:v3", -10, False, sub_task, f"Misrouted {wrong_expert}")
                        self.log_supervisor_mistake_and_retrain(sub_task, wrong_expert, expert)
                else:
                    self.record_reward("nova-supervisor:v3", 3, True, sub_task, expert)

            effective_input = sub_task if not accumulated_output else (
                f"Prior Lead Expert Output:\n{accumulated_output}\n\nYour Follow-up Task: {sub_task}"
            )
            output, digest = self.execute_expert(run_id, expert, effective_input)
            accumulated_output += f"\n[{expert}]:\n{output}\n"

            print(f"\n+--- [IMMUTABLE KERNEL WARDEN DIGEST: STEP {idx}/{len(pipeline)} ({expert})] ---+")
            print(f"| 1. Anti-Loophole Check : {digest['ast_status']}")
            print(f"| 2. Verified Result     : {digest['live_output']}")
            print(f"| 3. Warden Grade        : Attempt {digest['attempts']}/3 | Max Allowed XP: {digest['score']}/10")
            print("+---------------------------------------------------------------+")

            if not digest["passed"]:
                print(f"  ❌ [WARDEN PENALTY -15 XP] `{expert}` failed verification and was docked -15 XP!")
                self.record_reward(expert, -15, False, sub_task, output)
                continue

            ans = input(
                f"  [VERIFY] Enter/y=Reward +{digest['score']} XP | v=View Full | c=Chain Follow-up Question | n=Penalize: "
            ).strip().lower()
            if ans == "v":
                print(f"\n--- FULL VERIFIED OUTPUT ({expert}) ---\n{output}\n----------------------------")
                ans = input(
                    f"  [VERIFY] Enter/y=Reward +{digest['score']} XP | c=Chain Follow-up Question | n=Penalize: "
                ).strip().lower()

            if ans in {"y", "yes", "", "c"}:
                self.record_reward(expert, digest["score"], True, sub_task, output)
                print(f"  [REWARDED] +{digest['score']} XP awarded to `{expert}`!")
            else:
                self.record_reward(expert, -10, False, sub_task, output)
                print("  ❌ [HUMAN PENALTY -10 XP] Output rejected!")

            # Recursive Question Handoff if user pressed 'c'!
            if ans == "c":
                fq_prompt = (
                    f"Based on this expert output:\n{output[:600]}\n"
                    "Generate ONE sharp follow-up question for another specialist LLM (e.g. nova-redteam:v3.1 or nova-z3:v3.1). "
                    'Output JSON: {"next_expert": "nova-redteam:v3.1", "followup_question": "..."}'
                )
                raw_fq, _ = self.call_and_sleep("nova-supervisor:v3", fq_prompt, json_mode=True)
                try:
                    fq_d = json.loads(raw_fq)
                    next_q = fq_d.get("followup_question", "Audit this output for edge-case vulnerabilities.")
                except Exception:
                    next_q = "Audit this output for edge-case vulnerabilities."
                print(f"\n  🔄 [RECURSIVE QUESTION GENERATED]: \"{next_q}\"")
                pipeline.append({"expert": "nova-redteam:v3.1", "sub_task": next_q, "reason": "Recursive Handoff"})

        self.mem.save_to_cache(user_query, accumulated_output.strip(), "multi-expert")
        self.mem.add_episodic_turn(run_id, "user", user_query)
        self.mem.add_episodic_turn(run_id, "assistant", accumulated_output.strip())
        self.show_leaderboard()


if __name__ == "__main__":
    council = HibernatingCouncil()
    print("=== NOVA 3.1 CONSTITUTIONAL COUNCIL (MULTI-EXPERT RELAY + BOUNTY EDITION) ===")
    print("Commands: '/bounty' (Hunt Loopholes +15 XP), '/mode', '/edit', '/graph', 'board', 'exit'")
    last_query = ""
    while True:
        try:
            indicator = f"[NOVA-3.1 | {council.active_mode}]> "
            q = input(indicator).strip()
            if q.lower() in {"exit", "quit"}:
                break
            elif q.lower() == "board":
                council.show_leaderboard()
            elif q.lower() == "/graph":
                council.show_knowledge_graph()
            elif q.lower() == "/bounty":
                council.run_whitehat_bounty_hunt()
            elif q.lower() == "/mode":
                council.change_indicator_menu()
            elif q.lower() == "/edit":
                q = council.edit_prompt_prefilled(indicator, last_query)
                if q:
                    last_query = q
                    council.process_directive(q)
            elif q:
                last_query = q
                council.process_directive(q)
        except KeyboardInterrupt:
            print("\nUse 'exit' to quit cleanly.")
# --- END OF FILE: nova_council.py ---
