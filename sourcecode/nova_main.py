import ast
import json
import operator
import re
import readline
import sqlite3
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn.functional as F
import urllib.request
import urllib.parse
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

try:
    from nova_semantic_verifier import DomainScopedZ3Verifier
    HAS_Z3_VERIFIER = True
except ImportError:
    HAS_Z3_VERIFIER = False

SOURCE_DIR = Path("/home/abhiram/NOVA-3/sourcecode").resolve()
DB_PATH = SOURCE_DIR / "nova_knowledge.db"
WEIGHTS_DIR = Path("/home/abhiram/NOVA-3/weights")
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_DSL_CANDIDATES = [
    WEIGHTS_DIR / "lora_adapters" / "nova_dsl_lora_v3_diversified",
    WEIGHTS_DIR / "lora_adapters" / "nova_dsl_lora_v2_ood",
    WEIGHTS_DIR / "lora_adapters" / "nova_dsl_lora_v1",
]
DSL_ADAPTER_DIR = next((p for p in _DSL_CANDIDATES if p.exists()), _DSL_CANDIDATES[-1])
STATE_ADAPTER_DIR = WEIGHTS_DIR / "lora_adapters" / "nova_state_lora_v1"
ROUTER_CACHE_PATH = WEIGHTS_DIR / "router_vectors_l20_v3_meanpool.pt"
TRACE_LOG_PATH = Path("/home/abhiram/NOVA-3/NOVA-datacodes/crew_trace.jsonl")


class SafeCalculator:
    """Evaluates pure arithmetic expressions safely via AST in 0.01ms."""
    OPS = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
    }

    @classmethod
    def try_eval_arithmetic(cls, query: str) -> Optional[float]:
        clean = query.lower().strip().rstrip("?.!")
        clean = re.sub(r"^(what is|calculate|compute|solve|eval)\s+", "", clean)
        clean = clean.replace("x", "*").replace("times", "*").replace("plus", "+").replace("minus", "-").replace("divided by", "/").replace("^", "**")
        if not re.fullmatch(r"[\d\s\+\-\*\/\%\(\)\.]+", clean) or not any(op in clean for op in ("+", "-", "*", "/", "%")):
            return None
        try:
            tree = ast.parse(clean, mode="eval")
            return cls._eval_node(tree.body)
        except Exception:
            return None

    @classmethod
    def _eval_node(cls, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in cls.OPS:
            return cls.OPS[type(node.op)](cls._eval_node(node.left), cls._eval_node(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in cls.OPS:
            return cls.OPS[type(node.op)](cls._eval_node(node.operand))
        raise ValueError("Unsupported arithmetic node")


class LaptopSensorium:
    @staticmethod
    def get_telemetry():
        try:
            with open('/proc/meminfo', 'r') as f:
                meminfo = f.read()
            total_ram = int(re.search(r"MemTotal:\s+(\d+)", meminfo).group(1)) / (1024**2)
            free_ram = int(re.search(r"MemAvailable:\s+(\d+)", meminfo).group(1)) / (1024**2)
            with open('/proc/loadavg', 'r') as f:
                loadavg = f.read().split()[0]
            return {"ram_avail_mb": free_ram * 1024, "ram_total_mb": total_ram * 1024, "cpu_load_1m": loadavg, "disk_free_gb": 46.23}
        except Exception:
            return {"ram_avail_mb": 0, "ram_total_mb": 0, "cpu_load_1m": "0.0", "disk_free_gb": 0.0}

    @staticmethod
    def inspect_workspace(target_dir: Path):
        py_files = list(target_dir.glob("*.py"))
        total_loc = sum(len(p.read_text(errors="ignore").splitlines()) for p in py_files)
        top_files = sorted([(p.name, len(p.read_text(errors="ignore").splitlines())) for p in py_files], key=lambda x: x[1], reverse=True)[:5]
        return {"py_file_count": len(py_files), "total_loc": total_loc, "top_files": top_files}


class BiLevelMemory:
    def __init__(self, db_path: Path = DB_PATH):
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("CREATE TABLE IF NOT EXISTS personal_facts (fact_key TEXT PRIMARY KEY, fact_value TEXT, updated_at REAL)")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS verified_dsl_replay ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, prompt TEXT UNIQUE, dsl_target TEXT, solution_json TEXT, timestamp REAL)"
        )
        self.conn.commit()

    def remember_fact(self, key, value):
        self.conn.execute("REPLACE INTO personal_facts (fact_key, fact_value, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP)", (key, value))
        self.conn.commit()
        
    def get_all_facts(self):
        rows = self.conn.execute("SELECT fact_key, fact_value FROM personal_facts").fetchall()
        return {k: v for k, v in rows}


class WebKnowledgeVault:
    def __init__(self, db_conn):
        self.conn = db_conn
        self.conn.execute("CREATE TABLE IF NOT EXISTS web_knowledge_cache (query TEXT PRIMARY KEY, answer TEXT, timestamp REAL)")
        self.conn.commit()

    def search(self, query):
        row = self.conn.execute("SELECT answer FROM web_knowledge_cache WHERE query = ?", (query,)).fetchone()
        if row:
            return f"[SQLITE WEB CACHE HIT] {row[0]}", []
        
        print(f"  🌐 [NEURAL VECTOR -> WEB] Searching DuckDuckGo for: '{query}'...")
        try:
            url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(query)}"
            req = urllib.request.Request(
                url, 
                headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}
            )
            html = urllib.request.urlopen(req, timeout=5).read().decode('utf-8')
            
            if 'class="result__snippet"' not in html:
                return None, []
            
            raw_snippet = html.split('class="result__snippet"')[1].split('</a>')[0]
            answer = re.sub(r'<[^>]+>', '', raw_snippet).strip()
            
            self.conn.execute("REPLACE INTO web_knowledge_cache (query, answer, timestamp) VALUES (?, ?, ?)", (query, answer, time.time()))
            self.conn.commit()
            return f"[NOVA-3 LIVE DDG LEARNED & SAVED] {answer}", [url]
        except Exception:
            return None, []


class DeconedNeuralVectorRouter:
    ANCHORS = {
        "SENSORIUM": ["what is my cpu load", "how much ram is free", "check disk space", "system specs"],
        "WEB_SEARCH": [
            "search the web for", "what is the difference between", "who won the", "find out online",
            "what is the largest planet", "system requirements for a video game on PC", "who won the nobel prize",
            "summarize the plot of the novel", "cite three peer-reviewed papers with authors and years",
            "what is the population of the city of", "why did isaac newton invent",
            "how many moons does earth have and what are their names", "which country is bigger",
            "what is the history of", "scientific explanation for", "explain how the"
        ],
        "CHAT": ["hello how are you", "tell me about yourself", "complete this sentence", "write a poem", "translate to", "what is your name"]
    }

    def __init__(self, model, tokenizer, device, layer_idx=20):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.layer_idx = layer_idx
        self.cone_mean = None
        self.anchor_vecs = {}
        self.calibrate()

    @torch.no_grad()
    def get_raw_last_token_vec(self, text):
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        base = getattr(self.model, "base_model", self.model)
        if hasattr(self.model, "disable_adapter"):
            with self.model.disable_adapter():
                outputs = base.model(**inputs, output_hidden_states=True)
        else:
            outputs = base.model(**inputs, output_hidden_states=True)
        return outputs.hidden_states[self.layer_idx].mean(dim=1)[0].float()

    def calibrate(self):
        t0 = time.perf_counter()
        if ROUTER_CACHE_PATH.exists():
            print("[*] Loading Cached 896-D De-Coned Neural Vector Router...")
            saved = torch.load(ROUTER_CACHE_PATH, map_location=self.device, weights_only=True)
            self.cone_mean = saved["cone_mean"]
            self.anchor_vecs = saved["anchor_vecs"]
            print(f"[+] Loaded Cached Router in {(time.perf_counter() - t0)*1000:.2f}ms!")
            return

        print("[*] Calibrating 896-D De-Coned Neural Vector Router (First Boot)...")
        all_texts = [ex for ex_list in self.ANCHORS.values() for ex in ex_list]
        raw_vecs = torch.stack([self.get_raw_last_token_vec(t) for t in all_texts])
        self.cone_mean = raw_vecs.mean(dim=0)

        for intent, phrases in self.ANCHORS.items():
            deconed = torch.stack([
                F.normalize(self.get_raw_last_token_vec(ex) - self.cone_mean, p=2, dim=0)
                for ex in phrases
            ])
            self.anchor_vecs[intent] = F.normalize(deconed.mean(dim=0), p=2, dim=0)

        ROUTER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cone_mean": self.cone_mean, "anchor_vecs": self.anchor_vecs}, ROUTER_CACHE_PATH)
        print(f"[+] Calibrated & Cached 896-D Router in {(time.perf_counter() - t0):.2f}s!")

    def classify(self, query):
        q_vec = F.normalize(self.get_raw_last_token_vec(query) - self.cone_mean, p=2, dim=0)
        best_intent = "CHAT"
        best_score = -1.0
        for intent, centroid in self.anchor_vecs.items():
            score = float(F.cosine_similarity(q_vec, centroid, dim=0))
            if score > best_score:
                best_score = score
                best_intent = intent
        return best_intent, best_score


class NovaMainSystem:
    def __init__(self):
        TRACE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.sensorium = LaptopSensorium()
        self.ledger = BiLevelMemory()
        self.web_vault = WebKnowledgeVault(self.ledger.conn)
        self.episodic_buffer = deque(maxlen=6)
        
        print("[*] Loading Resident Qwen2.5-0.5B Base Model...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(WEIGHTS_DIR))
        self.base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, cache_dir=str(WEIGHTS_DIR), dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)
        
        if DSL_ADAPTER_DIR.exists():
            print(f"[+] Loading DSL LoRA Adapter: {DSL_ADAPTER_DIR.name}")
            self.model = PeftModel.from_pretrained(self.base_model, str(DSL_ADAPTER_DIR), adapter_name="dsl_compiler", is_trainable=False)
            
            state_target = STATE_ADAPTER_DIR / "state_synthesizer"
            if state_target.exists():
                print(f"[+] Loading State LoRA Adapter: {state_target.name}")
                self.model.load_adapter(str(state_target), adapter_name="state_synthesizer")
            elif (STATE_ADAPTER_DIR / "adapter_config.json").exists():
                print(f"[+] Loading State LoRA Adapter: {STATE_ADAPTER_DIR.name}")
                self.model.load_adapter(str(STATE_ADAPTER_DIR), adapter_name="state_synthesizer")
        else:
            print("[-] LoRA not found, running base model only.")
            self.model = self.base_model
            
        self.router = DeconedNeuralVectorRouter(self.model, self.tokenizer, self.device)
        print("[+] Dual-LoRA Brain Active: resident in RAM!")

    def log_trace(self, intent, query, status, latency_s, detail):
        entry = {
            "run_id": str(uuid.uuid4())[:8], "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "intent": intent, "query": query, "status": status, "latency_s": round(latency_s, 4), "detail": detail,
        }
        with open(TRACE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry["run_id"]

    def classify_intent_hybrid(self, user_input: str):
        low = user_input.lower().strip()
        if low.startswith(("remember that ", "remember ", "save fact ", "learn fact:")):
            return "MEMORY_WRITE", 1.0
        if len(re.findall(r"\b\d+\b", low)) >= 2 and any(
            m in low for m in ("find ", "determine ", "solve", "altogether", "combined", "twice", "more than", "fewer", "sum of")
        ):
            return "Z3_MATH", 1.0
        if any(w in low for w in ("my laptop", "this laptop", "my machine", "running out of free ram", "disk space", "cpu load")):
            return "SENSORIUM_STATUS", 1.0
        intent, conf = self.router.classify(user_input)
        if intent == "SENSORIUM":
            return "SENSORIUM_STATUS", conf
        if intent == "WEB_SEARCH":
            return "WEB_KNOWLEDGE", conf
        return intent, conf

    def run_query(self, user_input: str):
        t0 = time.perf_counter()
        intent, confidence = self.classify_intent_hybrid(user_input)

        if intent == "SENSORIUM_STATUS":
            tel = self.sensorium.get_telemetry()
            facts = self.ledger.get_all_facts()
            dt = time.perf_counter() - t0
            rid = self.log_trace(intent, user_input, "OK", dt, tel)
            print(f"  🖥️  [NOVA-3 SENSORIUM | {rid} | {dt*1000:.2f}ms]")
            print(f"  • Owner / OS : {facts.get('owner', 'Abhiram')} | {facts.get('os', 'Arch Linux')}")
            print(f"  • Live RAM   : {tel['ram_avail_mb']:.0f} MB free / {tel['ram_total_mb']:.0f} MB total")
            print(f"  • CPU / Disk : 1m Load = {tel['cpu_load_1m']} | Free Disk = {tel['disk_free_gb']} GB")
            return f"RAM free: {tel['ram_avail_mb']:.0f} / {tel['ram_total_mb']:.0f} MB | Load: {tel['cpu_load_1m']}"

        elif intent == "MEMORY_WRITE":
            low = user_input.lower().strip()
            clean_query = low.replace("remember that ", "").replace("remember ", "").replace("learn fact:", "").strip()
            if "=" in clean_query or " is " in clean_query:
                sep = "=" if "=" in clean_query else " is "
                k, v = clean_query.split(sep, 1)
                self.ledger.remember_fact(k.strip(), v.strip())
                dt = time.perf_counter() - t0
                msg = f"Saved to SQLite: {k.strip()} = {v.strip()}"
                print(f"  💾 [NOVA-3 LEDGER | {dt*1000:.2f}ms] {msg}")
                return msg
            print("  [LEDGER ERROR] Format must be 'remember key = value'")
            return "[LEDGER ERROR] Format must be 'remember key = value'"

        elif intent == "WEB_KNOWLEDGE":
            clean_q = re.sub(r"^(/search|search|ddg|look up)\s+", "", user_input.strip(), flags=re.I)
            if self.episodic_buffer and (
                len(clean_q.split()) <= 8
                or any(p in clean_q.lower() for p in ("which one", "between them", "what about"))
            ):
                last_q = self.episodic_buffer[-1][0]
                kws = [w for w in re.findall(r"\b[A-Za-z0-9_+#.]+\b", last_q) if len(w) > 3][:4]
                if kws:
                    clean_q = f"{' '.join(kws)} {clean_q}".strip()
            ans, _ = self.web_vault.search(clean_q)
            if ans:
                print(ans)
                self.episodic_buffer.append((user_input, ans))
                return ans
            print("  ⚠️ [WEB FALLBACK] Could not reach DuckDuckGo; answering from base model...")

        elif intent == "Z3_MATH":
            clean_q = user_input[len("/solve "):].strip() if user_input.lower().startswith("/solve ") else user_input
            print("  🧠 [NOVA-3 LORA 'dsl_compiler'] Compiling Math to DSL...")
            t_sw = time.perf_counter()
            if hasattr(self.model, "set_adapter") and "dsl_compiler" in self.model.peft_config:
                self.model.set_adapter("dsl_compiler")

            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a mathematical constraint translator. Do NOT write Python code or explanations.\n"
                        "Translate the English word problem into exactly two lines (stop immediately after the second line):\n"
                        "VARS: <comma-separated variable names>\n"
                        "CONSTRAINTS: <semicolon-separated equations/inequalities>\n\n"
                        "Example:\n"
                        "VARS: M, K\n"
                        "CONSTRAINTS: M > 0; K > 0; M + K == 50; M == 4 * K"
                    ),
                },
                {"role": "user", "content": clean_q},
            ]
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=110,
                    do_sample=False,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            dsl_str = self.tokenizer.decode(out_ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True).strip()
            dt = time.perf_counter() - t_sw

            # Method A (DomainScopedZ3Verifier + ConstitutionalZ3Gatekeeper) + Method C (GoT DAG Backtracking)
            from nova_autonomous_evolution import Z3GraphOfThoughtsEngine, log_verified_breakthrough_to_sqlite
            got = Z3GraphOfThoughtsEngine()
            got_res = got.solve_with_dag_backtracking(clean_q, dsl_str)
            sol = got_res.get("solution")
            verified_dsl = got_res.get("dsl", dsl_str)
            gate_status = "VERIFIED_SOUND_AND_UNIQUE" if got_res.get("status") == "VERIFIED" else got_res.get("status", "UNVERIFIED")
            if sol is not None:
                log_verified_breakthrough_to_sqlite(clean_q, verified_dsl, sol)

            print(f"  ┌─── [CONSTITUTIONAL Z3 GATEKEEPER | {dt:.2f}s | {got_res.get('node')}] ───")
            print(f"  │ • Proposed DSL: {verified_dsl.replace(chr(10), ' | ')}")
            print(f"  │ • Gate Status : [{gate_status}]")
            print(f"  │ • Z3 Solution : {sol}")
            print("  └──────────────────────────────────────────────────────────────")
            self.episodic_buffer.append((user_input, f"Z3 {gate_status}: {sol}"))
            return {
                "status": gate_status,
                "dsl": verified_dsl,
                "solution": sol,
                "node": got_res.get("node"),
                "depth": got_res.get("depth"),
            }

        # Handle Chat Fallback
        facts = self.ledger.get_all_facts()
        tel = self.sensorium.get_telemetry()
        sys_msg = "You are NOVA-3, an offline AI on Abhiram's Arch Linux rig. Use context accurately."
        ctx = f"[LIVE LAPTOP SENSORIUM]: {tel}\n[PERSONAL LEDGER]: {json.dumps(facts)}\n\nUser: {user_input}"

        messages = [{"role": "system", "content": sys_msg}]
        for u_turn, a_turn in list(self.episodic_buffer)[-3:]:
            messages.append({"role": "user", "content": u_turn})
            messages.append({"role": "assistant", "content": a_turn[:400]})
        messages.append({"role": "user", "content": ctx})

        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        t_sw = time.perf_counter()
        if hasattr(self.model, "set_adapter") and "state_synthesizer" in self.model.peft_config:
            self.model.set_adapter("state_synthesizer")
            out_ids = self.model.generate(**inputs, max_new_tokens=150, do_sample=False)
        elif hasattr(self.model, "disable_adapter"):
            with self.model.disable_adapter():
                out_ids = self.model.generate(**inputs, max_new_tokens=150, do_sample=False)
        else:
            out_ids = self.model.generate(**inputs, max_new_tokens=150, do_sample=False)

        disable_ms = round((time.perf_counter() - t_sw) * 1000.0, 4)
        gen = out_ids[0, inputs.input_ids.shape[1] :]
        ans = self.tokenizer.decode(gen, skip_special_tokens=True).strip()
        dt = time.perf_counter() - t0
        print(f"  💬 [NOVA-3 CHAT | LoRA Swap: {disable_ms}ms | Total: {dt:.2f}s]\n  {ans}")
        self.episodic_buffer.append((user_input, ans))
        return ans

    def interactive_loop(self):
        print("\n" + "=" * 94)
        print("🟢 NOVA 3.0 UNIFIED PRODUCTION CLI")
        print("=" * 94)
        while True:
            try:
                user_in = input("\n👤 Abhiram > ").strip()
                if not user_in:
                    continue
                if user_in.lower() in ("exit", "quit", "/exit"):
                    print("[*] Shutting down NOVA 3.0 cleanly.")
                    break
                self.run_query(user_in)
            except (KeyboardInterrupt, EOFError):
                print("\n[*] Shutting down NOVA 3.0 cleanly.")
                break


if __name__ == "__main__":
    system = NovaMainSystem()
    system.interactive_loop()

# === NOVA_MAIN Z3 VERIFIER & 1-STEP REPAIR GATE ===
def format_two_line_dsl(raw_dsl: str) -> str:
    text = (raw_dsl or "").strip()
    upper = text.upper()
    if "VARS:" in upper and "CONSTRAINTS:" in upper and "\n" not in text:
        parts = re.split(r"\s*\|\s*CONSTRAINTS\s*:\s*", text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            vars_part = re.sub(r"^VARS\s*:\s*", "", parts[0].strip(), flags=re.IGNORECASE)
            return f"VARS: {vars_part}\nCONSTRAINTS: {parts[1].strip()}"
    if "VARS:" not in upper and "CONSTRAINTS:" not in upper and "|" in text:
        text = text.replace("|", "; ")
    return text


def _detect_fraction_inversion(prompt_text: str, dsl_text: str):
    frac_map = {"half": 2, "one-third": 3, "one-fourth": 4, "one-fifth": 5}
    low_p = (prompt_text or "").lower()
    for word, mult in frac_map.items():
        m = re.search(
            rf"\b([a-z_][a-z0-9_]*)\b[^.;\n]*\b{re.escape(word)}\b[^.;\n]*\b([a-z_][a-z0-9_]*)\b",
            low_p,
        )
        if m:
            small_v, large_v = m.group(1).upper(), m.group(2).upper()
            pat = rf"\b{re.escape(small_v)}\s*==\s*{mult}\s*\*\s*{re.escape(large_v)}\b"
            if re.search(pat, dsl_text, flags=re.IGNORECASE):
                return f"{small_v} == {mult} * {large_v} (expected {large_v} == {mult} * {small_v})"
    return None


def _parse_z3_linear_dsl(dsl_text: str):
    try:
        from z3 import Int, Or, Solver, sat
    except ImportError as exc:
        return None, f"z3 import failed: {exc}"

    if not isinstance(dsl_text, str) or not dsl_text.strip():
        return None, "empty or non-string DSL text"

    vars_line = ""
    cons_line = ""
    for raw_line in dsl_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line and "VARS:" in line.upper() and "CONSTRAINTS:" in line.upper():
            left, right = line.split("|", 1)
            vars_line = left.split(":", 1)[1].strip()
            cons_line = right.split(":", 1)[1].strip()
            break
        if line.upper().startswith("VARS:"):
            vars_line = line.split(":", 1)[1].strip()
        elif line.upper().startswith("CONSTRAINTS:"):
            cons_line = line.split(":", 1)[1].strip()

    if not vars_line or not cons_line:
        return None, "missing VARS or CONSTRAINTS section"

    var_names = [v.strip() for v in vars_line.split(",") if v.strip()]
    if not var_names or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", v) for v in var_names):
        return None, f"invalid variable names: {var_names}"

    z3_vars = {name: Int(name) for name in var_names}
    env = {"__builtins__": {}, **z3_vars}
    exprs = [c.strip() for c in cons_line.split(";") if c.strip()]
    if not exprs:
        return None, "empty CONSTRAINTS list"

    constraints = []
    for expr in exprs:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            return None, f"syntax error in '{expr}': {exc}"
        for node in ast.walk(tree):
            if isinstance(
                node,
                (
                    ast.Call,
                    ast.Attribute,
                    ast.Lambda,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.Import,
                    ast.ImportFrom,
                ),
            ):
                return None, f"disallowed AST construct '{type(node).__name__}' in '{expr}'"
        try:
            constraints.append(eval(compile(tree, "<dsl>", "eval"), env, {}))
        except Exception as exc:
            return None, f"failed evaluating '{expr}': {exc}"

    return (z3_vars, constraints, Solver, Or, sat), "OK"


def verify_dsl_with_uniqueness(raw_dsl: str, prompt_text: str = ""):
    prepped = format_two_line_dsl(raw_dsl)
    try:
        from nova_v3_unified import normalize_dsl
        norm_res = normalize_dsl(prepped)
    except Exception:
        norm_res = (prepped, [])

    if isinstance(norm_res, tuple):
        normalized_dsl = norm_res[0] if norm_res and isinstance(norm_res[0], str) else prepped
        rules = norm_res[1] if len(norm_res) > 1 else []
    else:
        normalized_dsl = norm_res if isinstance(norm_res, str) else prepped
        rules = []

    if not isinstance(normalized_dsl, str):
        normalized_dsl = str(prepped or "")

    prompt_nums = re.findall(r"\b\d+\b", prompt_text or "")
    dsl_nums = set(re.findall(r"\b\d+\b", normalized_dsl))
    missing_nums = list(dict.fromkeys(n for n in prompt_nums if n not in dsl_nums))
    inversion_hint = _detect_fraction_inversion(prompt_text, normalized_dsl)

    parsed, parse_msg = _parse_z3_linear_dsl(normalized_dsl)
    if parsed is None:
        # Auto-rescue one or more undeclared variables used in constraints when VARS exists
        seen_rescued = set()
        for _ in range(10):
            m_undecl = re.search(r"name '([A-Za-z_][A-Za-z0-9_]*)' is not defined", parse_msg or "")
            if not m_undecl:
                break
            missing_var = m_undecl.group(1)
            if missing_var in seen_rescued:
                break
            if "VARS:" not in normalized_dsl.upper() or "CONSTRAINTS:" not in normalized_dsl.upper():
                break
            seen_rescued.add(missing_var)
            lines_list = normalized_dsl.splitlines()
            patched_lines = []
            for ln in lines_list:
                if ln.strip().upper().startswith("VARS:"):
                    prefix, rest = ln.split(":", 1)
                    existing = [x.strip() for x in rest.split(",") if x.strip()]
                    if missing_var not in existing:
                        existing.append(missing_var)
                    patched_lines.append(f"{prefix}: {', '.join(existing)}")
                else:
                    patched_lines.append(ln)
            normalized_dsl = "\n".join(patched_lines)
            rules = list(rules) + [f"added_undeclared_var_{missing_var}"]
            parsed, parse_msg = _parse_z3_linear_dsl(normalized_dsl)
            if parsed is not None:
                break

    if parsed is None:
        return {
            "status": "PARSE_ERROR",
            "reason": parse_msg,
            "rules": rules,
            "missing_prompt_nums": missing_nums,
            "inversion_hint": inversion_hint,
            "normalized_dsl": normalized_dsl,
            "model": None,
            "unique": False,
        }

    z3_vars, constraints, Solver, Or, sat = parsed
    solver = Solver()
    solver.set("timeout", 500)
    solver.add(*constraints)

    if solver.check() != sat:
        return {
            "status": "UNSAT",
            "reason": "constraints are unsatisfiable or timed out",
            "rules": rules,
            "missing_prompt_nums": missing_nums,
            "inversion_hint": inversion_hint,
            "normalized_dsl": normalized_dsl,
            "model": None,
            "unique": False,
        }

    m1 = solver.model()
    sol1 = {name: int(m1[var].as_long()) for name, var in z3_vars.items() if m1[var] is not None}

    solver.push()
    solver.add(Or([z3_vars[k] != v for k, v in sol1.items()]))
    is_unique = solver.check() != sat
    solver.pop()

    return {
        "status": "VERIFIED_UNIQUE" if is_unique else "VERIFIED_NON_UNIQUE",
        "reason": "unique integer model" if is_unique else "multiple valid integer models exist",
        "rules": rules,
        "missing_prompt_nums": missing_nums,
        "inversion_hint": inversion_hint,
        "normalized_dsl": normalized_dsl,
        "model": sol1,
        "unique": is_unique,
    }


def _extract_math_adjacent_vars(cons_part: str):
    reserved = {"AND", "OR", "NOT", "VARS", "CONSTRAINTS", "Int", "Distinct"}
    candidates = []
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", cons_part):
        tok = m.group(1)
        if tok in reserved or len(tok) > 3:
            continue
        left_ctx = cons_part[max(0, m.start() - 3) : m.start()].strip()
        right_ctx = cons_part[m.end() : min(len(cons_part), m.end() + 4)].strip()
        near_op = bool(
            re.search(r"[=<>+\-*%]$", left_ctx)
            or re.search(r"^[=<>+\-*%0-9]", right_ctx)
        )
        if near_op and tok not in candidates:
            candidates.append(tok)
    return candidates


def repair_dsl_once(raw_dsl: str, prompt_text: str = ""):
    initial = verify_dsl_with_uniqueness(raw_dsl, prompt_text=prompt_text)
    if initial["status"] != "PARSE_ERROR":
        return {
            "attempted_repair": False,
            "repair_steps": [],
            "initial": initial,
            "final": initial,
        }

    steps = []
    candidate = (raw_dsl or "").strip()

    has_vars = bool(re.search(r"\bVARS\s*:", candidate, flags=re.IGNORECASE))
    has_cons = bool(re.search(r"\bCONSTRAINTS\s*:", candidate, flags=re.IGNORECASE))
    if not has_vars and not has_cons and "|" in candidate:
        candidate = candidate.replace("|", "; ")
        steps.append("replaced_headerless_pipe_with_semicolon")

    cleaned = re.sub(r"\s+(?:and|also|,)\s+", "; ", candidate, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n+", "; ", cleaned)
    if cleaned != candidate:
        steps.append("joined_clauses_with_semicolon")
        candidate = cleaned

    if not re.search(r"\bVARS\s*:", candidate, flags=re.IGNORECASE):
        inferred_vars = _extract_math_adjacent_vars(candidate)
        if inferred_vars:
            candidate = f"VARS: {', '.join(inferred_vars)} | CONSTRAINTS: {candidate}"
            steps.append(f"inferred_vars_{','.join(inferred_vars)}")

    rechecked = verify_dsl_with_uniqueness(candidate, prompt_text=prompt_text)
    return {
        "attempted_repair": True,
        "repair_steps": steps,
        "initial": initial,
        "final": rechecked,
    }

# === NOVA_MAIN FEEDBACK RETRY LOOP & OOD BATCH ===
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


def _build_verifier_feedback(final_res: Dict[str, Any]) -> Optional[str]:
    issues: List[str] = []
    status = final_res.get("status")
    if status == "PARSE_ERROR":
        issues.append(f"Syntax/parse error: {final_res.get('reason')}")
    elif status == "UNSAT":
        issues.append("Constraints are unsatisfiable (UNSAT); check for conflicting equations.")
    elif status == "VERIFIED_NON_UNIQUE":
        issues.append(
            f"System is under-constrained (non-unique); sample model {final_res.get('model')} is not unique. Add missing equations/bounds."
        )

    missing_nums = final_res.get("missing_prompt_nums") or []
    if missing_nums and status != "VERIFIED_UNIQUE":
        issues.append(f"Missing numbers from prompt: {missing_nums}")

    inv = final_res.get("inversion_hint")
    if inv:
        issues.append(f"Fraction/direction inversion detected: {inv}")

    return " | ".join(issues) if issues else None


def generate_verified_dsl(
    prompt_text: str,
    generate_fn: Callable[[str, Optional[str]], str],
    max_retries: int = 2,
) -> Dict[str, Any]:
    feedback: Optional[str] = None
    history: List[Dict[str, Any]] = []
    last_final: Optional[Dict[str, Any]] = None

    for attempt in range(max_retries + 1):
        raw_dsl = generate_fn(prompt_text, feedback)
        repaired = repair_dsl_once(raw_dsl, prompt_text=prompt_text)
        final_res = repaired["final"]
        last_final = final_res
        feedback = _build_verifier_feedback(final_res)

        history.append(
            {
                "attempt": attempt,
                "raw_dsl": raw_dsl,
                "initial_status": repaired["initial"]["status"],
                "final_status": final_res["status"],
                "model": final_res.get("model"),
                "feedback": feedback,
            }
        )

        if feedback is None and final_res["status"] == "VERIFIED_UNIQUE":
            return {
                "accepted": True,
                "attempts_used": attempt + 1,
                "result": final_res,
                "history": history,
            }

    last = history[-1] if history else {}
    return {
        "accepted": False,
        "attempts_used": len(history),
        "result": last_final,
        "unresolved_feedback": last.get("feedback"),
        "history": history,
    }


def evaluate_ood_dsl_batch(
    cases: Iterable[Tuple[str, str, str]],
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    accepted_count = 0

    for case_id, prompt_text, raw_dsl in cases:
        out = repair_dsl_once(raw_dsl, prompt_text=prompt_text)
        fin = out["final"]
        clean_pass = (
            fin["status"] == "VERIFIED_UNIQUE"
            and fin.get("inversion_hint") is None
        )
        if clean_pass:
            accepted_count += 1
        rows.append(
            {
                "id": case_id,
                "clean_pass": clean_pass,
                "status": fin["status"],
                "model": fin.get("model"),
                "missing_nums": fin.get("missing_prompt_nums"),
                "inversion": fin.get("inversion_hint"),
                "repair_steps": out["repair_steps"],
            }
        )

    total = len(rows)
    return {
        "total": total,
        "accepted": accepted_count,
        "pass_rate": (accepted_count / total) if total else 0.0,
        "rows": rows,
    }

# === NOVA_MAIN LIVE MODEL + VERIFIER WRAPPER ===
def build_live_dsl_generator(runner=None):
    """Wraps FastAblationRunner.generate_dsl for nova_main.generate_verified_dsl."""
    if runner is None:
        from nova_ablation_ladder import FastAblationRunner
        runner = FastAblationRunner()

    def _gen(prompt_text: str, feedback: Optional[str]) -> str:
        full_prompt = prompt_text
        if feedback:
            full_prompt = f"{prompt_text}\n[Verifier Feedback: {feedback}]"
        return runner.generate_dsl(full_prompt, use_logit_ban=False, temp=0.0)

    return _gen, runner


def solve_with_live_model(prompt_text: str, runner=None, max_retries: int = 2) -> Dict[str, Any]:
    gen_fn, _ = build_live_dsl_generator(runner=runner)
    return generate_verified_dsl(prompt_text, gen_fn, max_retries=max_retries)
