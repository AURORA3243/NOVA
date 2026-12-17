import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import ast
import contextlib
import gc
import json
import operator
import re
import sqlite3
import time
from collections import deque
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from z3 import Int, Solver, sat

from nova_personal_agent import SandboxedSensorium, DB_PATH, SOURCE_DIR
from nova_web_memory import WebKnowledgeVault

WEIGHTS_DIR = Path("/home/abhiram/NOVA-3/weights")
SMART_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


class SymbolicTools:
    OPS = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
    }

    @classmethod
    def try_arithmetic(cls, query: str) -> Optional[float]:
        clean = re.sub(r"^(what is|calculate|compute|solve|eval)\s+", "", query.lower().strip().rstrip("?.!"))
        clean = clean.replace("x", "*").replace("times", "*").replace("^", "**")
        if not re.fullmatch(r"[\d\s\+\-\*\/\%\(\)\.]+", clean) or not any(op in clean for op in "+-*/%"):
            return None
        try:
            return cls._eval(ast.parse(clean, mode="eval").body)
        except Exception:
            return None

    @classmethod
    def _eval(cls, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in cls.OPS:
            return cls.OPS[type(node.op)](cls._eval(node.left), cls._eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in cls.OPS:
            return cls.OPS[type(node.op)](cls._eval(node.operand))
        raise ValueError("Unsupported AST node")

    @staticmethod
    def solve_z3_equations(dsl_text: str) -> Optional[Dict[str, int]]:
        lines = [line.strip() for line in dsl_text.splitlines() if line.strip()]
        v_line = next((l for l in lines if l.startswith("VARS:")), None)
        c_line = next((l for l in lines if l.startswith("CONSTRAINTS:")), None)
        if not v_line or not c_line:
            return None
        var_names = [v.strip() for v in v_line.split("VARS:", 1)[1].split(",") if v.strip()]
        z3_vars = {v: Int(v) for v in var_names}
        solver = Solver()
        raw_constraints = [c.strip() for c in c_line.split("CONSTRAINTS:", 1)[1].split(";") if c.strip()]
        try:
            for c in raw_constraints:
                if any(bad in c for bad in ("import", "__", "eval", "exec", ">>", "<<")):
                    return None
                solver.add(eval(c, {"__builtins__": {}}, z3_vars))
            if solver.check() == sat:
                m = solver.model()
                return {v: m[z3_vars[v]].as_long() for v in var_names if m[z3_vars[v]] is not None}
        except Exception:
            return None
        return None


class NovaSmartEngine:
    """
    VRAM-Engineered Qwen2.5-1.5B-Instruct for 4GB RTX 3050 Laptop GPU:
    Keeps embed_tokens (466MB) and lm_head in system DDR5 RAM with forward hooks while running
    all 28 Transformer compute layers in float16 on the RTX 3050 (~2.35 GB VRAM).
    """

    def __init__(self, model_id: str = SMART_MODEL_ID):
        t0 = time.perf_counter()
        self.model_id = model_id
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dev_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
        print(f"[*] Hardware Accelerator: {self.device.upper()} ({dev_name})")
        print(f"[*] Loading {model_id} with Split-VRAM Architecture for 4GB RTX 3050...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=WEIGHTS_DIR)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, cache_dir=WEIGHTS_DIR, dtype=torch.float16, low_cpu_mem_usage=True
        ).eval()

        if self.device == "cuda":
            # Keep token embedding lookup table in fast DDR5 RAM and stream embeddings to CUDA
            self.model.model.embed_tokens.to("cpu")
            self.model.model.embed_tokens.register_forward_pre_hook(
                lambda mod, args: (args[0].to("cpu"),) + args[1:]
            )
            self.model.model.embed_tokens.register_forward_hook(
                lambda mod, args, out: out.to("cuda", non_blocking=True)
            )

            # Move all 28 Transformer blocks, RMSNorm, and RoPE onto RTX 3050 GPU
            self.model.model.layers.to("cuda")
            self.model.model.norm.to("cuda")
            self.model.model.rotary_emb.to("cuda")
            self.model.model.rotary_emb.register_forward_pre_hook(
                lambda mod, args: (args[0].to("cuda"), args[1].to("cuda")) + args[2:]
            )

            # Keep tied lm_head on CPU to save 466MB VRAM and prevent OOM on 3.72 GiB GPUs
            self.model.lm_head.to("cpu")
            self.model.lm_head.register_forward_pre_hook(
                lambda mod, args: (args[0].to("cpu"),) + args[1:]
            )
            self.model.lm_head.register_forward_hook(
                lambda mod, args, out: out.to("cuda", non_blocking=True)
            )

        self.web_vault = WebKnowledgeVault()
        self.episodic_memory = deque(maxlen=6)
        vram_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1) if self.device == "cuda" else 0
        print(f"[+] {model_id} Ready on RTX 3050 in {time.perf_counter() - t0:.2f}s! (Active VRAM: {vram_mb} MB / 3720 MB)")

    def get_sqlite_facts(self) -> Dict[str, str]:
        with contextlib.closing(sqlite3.connect(DB_PATH)) as conn:
            return dict(conn.execute("SELECT fact_key, fact_value FROM personal_facts").fetchall())

    def save_sqlite_fact(self, key: str, val: str):
        with contextlib.closing(sqlite3.connect(DB_PATH)) as conn:
            conn.execute(
                "INSERT INTO personal_facts (fact_key, fact_value, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT(fact_key) DO UPDATE SET fact_value=excluded.fact_value, updated_at=CURRENT_TIMESTAMP",
                (key.strip().lower(), val.strip()),
            )
            conn.commit()

    def generate_fast(self, messages: List[Dict[str, str]], max_tokens: int = 256) -> Tuple[str, float]:
        t0 = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cpu")
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                repetition_penalty=1.1,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = out[0, inputs.input_ids.shape[1]:]
        reply = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return reply, time.perf_counter() - t0

    def ask(self, user_query: str) -> str:
        t_start = time.perf_counter()
        q_strip = user_query.strip()
        low = q_strip.lower()

        if low.startswith(("remember that ", "remember ", "save fact ")):
            cleaned = re.sub(r"^(remember that|remember|save fact)\s+", "", q_strip, flags=re.I)
            sep = "=" if "=" in cleaned else (" is " if " is " in cleaned else None)
            if sep:
                k, v = cleaned.split(sep, 1)
                self.save_sqlite_fact(k, v)
                msg = f"Saved to SQLite: {k.strip().lower()} = {v.strip()}"
                print(f"  💾 [SQLITE MEMORY] {msg}")
                return msg

        calc_val = SymbolicTools.try_arithmetic(q_strip)
        if calc_val is not None:
            print(f"  🧮 [AST CALCULATOR | {(time.perf_counter()-t_start)*1000:.2f}ms] {calc_val}")
            self.episodic_memory.append((q_strip, str(calc_val)))
            return str(calc_val)

        num_count = len(re.findall(r"\b\d+\b", q_strip))
        if num_count >= 2 and any(w in low for w in ("find ", "determine ", "solve", "altogether", "combined", "twice", "three times", "more than", "fewer", "less than")):
            z3_sys = " ".join([
                "You are a formal SMT compiler.",
                "Convert word problems into ONLY two lines starting with VARS: and CONSTRAINTS:.",
                "Do not write prose or LaTeX.",
                "Example: VARS: A, B, C and CONSTRAINTS: A > 0; B > 0; C > 0; A + B + C == 180; B == 2 * A; C == B + 20"
            ])
            z3_msgs = [
                {"role": "system", "content": z3_sys},
                {
                    "role": "user",
                    "content": "Three positive nodes A, B, and C (A > 0, B > 0, C > 0) process 180 jobs altogether. B processes twice as many as A, and C processes 20 more than B. Find A, B, and C.",
                },
                {
                    "role": "assistant",
                    "content": "VARS: A, B, C\nCONSTRAINTS: A > 0; B > 0; C > 0; A + B + C == 180; B == 2 * A; C == B + 20",
                },
                {"role": "user", "content": q_strip},
            ]
            dsl_reply, dt_dsl = self.generate_fast(z3_msgs, max_tokens=64)
            sol = SymbolicTools.solve_z3_equations(dsl_reply)
            if sol:
                flat_dsl = " | ".join(line.strip() for line in dsl_reply.splitlines() if line.strip())
                print(f"  🧮 [1.5B -> Z3 SMT VERIFIED on RTX 3050 | {dt_dsl:.2f}s]")
                print(f"     • Compiled DSL  : {flat_dsl}")
                print(f"     • Z3 Solution   : {sol}")
                self.episodic_memory.append((q_strip, f"Z3 verified solution: {sol}"))
                return json.dumps(sol)

        facts = self.get_sqlite_facts()
        tel = SandboxedSensorium.read_telemetry()

        is_self_or_local = any(w in low for w in ("you", "your", "abhiram", "my laptop", "this laptop", "my machine", "memory", "claude"))
        is_coding = any(w in low for w in ("write ", "implement ", "code", "fastapi", "flask", "node.js", "python", "function", "mutex", "semaphore", "c++"))

        web_context = ""
        if not is_self_or_local and not is_coding:
            search_q = q_strip
            if self.episodic_memory and (len(q_strip.split()) <= 7 or any(p in low for p in ("which one", "what about", "in arrays", "in trees", "between them"))):
                last_q = self.episodic_memory[-1][0]
                kws = [w for w in re.findall(r"\b[a-zA-Z0-9_+#.]+\b", last_q.lower()) if len(w) > 3 and w not in {"what", "difference", "between", "want", "prepare", "tell", "about"}][:4]
                clean_curr = re.sub(r"\b(which one|what about|between them)\b", "", q_strip, flags=re.I).strip(" ?.")
                search_q = f"{' '.join(kws)} {clean_curr}".strip()

            cached = self.web_vault.lookup_cached_knowledge(search_q)
            if cached:
                web_context = f"[CACHED WEB EVIDENCE]: {cached['answer']}"
            else:
                snippets, _ = self.web_vault.fetch_ddg_snippets(search_q, max_results=3)
                if snippets:
                    web_context = "[LIVE WEB EVIDENCE]: " + " | ".join(snippets)

        sys_lines = [
            "You are NOVA 3.0, a fast, intelligent local Neuro-Symbolic AI assistant built by Abhiram on Arch Linux.",
            f"- Owner Profile (from SQLite): {json.dumps(facts)}",
            f"- Live Workstation Telemetry: {tel['ram_avail_mb']}MB free / {tel['ram_total_mb']}MB DDR5 RAM, CPU Load {tel['cpu_load_1m']}, {tel['disk_free_gb']}GB free disk.",
            f"- Active Memory State: Storing {len(self.episodic_memory)} recent conversation turns in RAM + persistent SQLite database.",
            "Rules: Answer directly, accurately, and concisely. Only mention hardware telemetry if asked about the laptop/system.",
        ]
        if web_context:
            sys_lines.append(web_context)

        messages = [{"role": "system", "content": "\n".join(sys_lines)}]
        for u_prev, a_prev in list(self.episodic_memory)[-3:]:
            messages.append({"role": "user", "content": u_prev})
            messages.append({"role": "assistant", "content": a_prev[:400]})
        messages.append({"role": "user", "content": q_strip})

        reply, dt = self.generate_fast(messages, max_tokens=260)
        print(f"  ⚡ [Qwen2.5-1.5B-Instruct on RTX 3050 | {dt:.2f}s]\n  {reply}")
        self.episodic_memory.append((q_strip, reply))
        return reply


if __name__ == "__main__":
    engine = NovaSmartEngine()
    print("\n" + "=" * 92)
    print("🚀 BENCHMARKING SPLIT-VRAM 1.5B GPU BRAIN ON RTX 3050 (ZERO OOM, FAST CUDA)")
    print("=" * 92)

    test_suite = [
        "who created you, and what are Abhiram's favorite game and dream company?",
        "Three positive accounts X, Y, and Z (X > 0, Y > 0, Z > 0) hold 240 dollars altogether. Y holds twice as much as X, and Z holds 40 more dollars than Y. Find X, Y, and Z.",
        "A server cluster has two positive nodes M and N (M > 0, N > 0). M processes 3 times as many jobs as N, and together they process 120 jobs. Find M and N.",
        "Explain the difference between a mutex and a semaphore in operating systems in 3 bullet points.",
        "When should I use the first one instead of the second one in C++?",
        "is my laptop running low on RAM or disk space right now?",
    ]

    for i, q in enumerate(test_suite, 1):
        print(f"\n[{i}/{len(test_suite)}] 👤 User > {q}")
        engine.ask(q)
