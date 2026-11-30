import ast
import json
import math
import sqlite3
import time
import urllib.request
import uuid
from pathlib import Path

# Directory Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "NOVA-datacodes"
DB_PATH = DATA_DIR / "nova_memory.db"
TRACE_PATH = DATA_DIR / "crew_trace.jsonl"

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"


# =====================================================================
# 1. TRACEABILITY EVENT BUS (crew_trace.jsonl)
# =====================================================================
class TraceBus:
    """Logs every LLM call, task completion, Z3 proof, and crash using UUID run IDs."""

    def __init__(self, trace_file: Path = TRACE_PATH):
        self.trace_file = trace_file
        self.trace_file.parent.mkdir(parents=True, exist_ok=True)

    def new_run_id(self) -> str:
        return str(uuid.uuid4())

    def log_event(
        self,
        run_id: str,
        stage: str,
        model: str,
        payload: dict,
        status: str = "OK",
        latency_ms: float = 0.0,
    ):
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "run_id": run_id,
            "stage": stage,          # e.g., ROUTER, COMPILER, Z3_SOLVER, CRITIC, INTERCEPTOR
            "model": model,          # e.g., nova-pulse:v3, nova-core:v3, z3-solver
            "status": status,        # OK, UNSAT, CRITIC_REJECT, AST_BLOCKED, CRASH
            "latency_ms": round(latency_ms, 2),
            "payload": payload,
        }
        with open(self.trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


# =====================================================================
# 2. BI-LEVEL SQLITE MEMORY ENGINE (nova_memory.db)
# =====================================================================
class BiLevelMemory:
    """
    Implements:
    - Tier 0: Semantic Cache (0ms exact/vector hits via nomic-embed-text)
    - Tier 1: Episodic Working Buffer (chat_history - fixes OVERSEER Short-Term Memory Loss)
    - Tier 2: Deterministic Versioned Semantic Ledger (anti-poisoned triplets)
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            # Tier 1: Episodic Working Buffer (chat_history)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    role TEXT,
                    content TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Tier 0: Semantic Cache
            cur.execute("""
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT UNIQUE,
                    embedding TEXT,
                    response TEXT,
                    route TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Tier 2: Deterministic Versioned Semantic Ledger
            cur.execute("""
                CREATE TABLE IF NOT EXISTS semantic_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject TEXT,
                    predicate TEXT,
                    object TEXT,
                    version INTEGER DEFAULT 1,
                    source_run_id TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(subject, predicate, object)
                )
            """)
            conn.commit()

    def get_embedding(self, text: str) -> list[float]:
        req = urllib.request.Request(
            OLLAMA_EMBED_URL,
            data=json.dumps({"model": "nomic-embed-text", "prompt": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8")).get("embedding", [])
        except Exception:
            return []

    @staticmethod
    def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
        if not v1 or not v2 or len(v1) != len(v2):
            return 0.0
        dot = sum(a * b for a, b in zip(v1, v2))
        norm1 = math.sqrt(sum(a * a for a in v1))
        norm2 = math.sqrt(sum(b * b for b in v2))
        return dot / (norm1 * norm2) if (norm1 and norm2) else 0.0

    def check_semantic_cache(self, prompt: str, threshold: float = 0.94) -> str | None:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            # 0ms Exact Match Check
            cur.execute("SELECT response FROM semantic_cache WHERE prompt = ?", (prompt,))
            row = cur.fetchone()
            if row:
                return row[0]

            # Vector Similarity Check
            query_vec = self.get_embedding(prompt)
            if not query_vec:
                return None
            cur.execute("SELECT embedding, response FROM semantic_cache")
            for emb_json, cached_resp in cur.fetchall():
                cached_vec = json.loads(emb_json)
                if self._cosine_similarity(query_vec, cached_vec) >= threshold:
                    return cached_resp
        return None

    def save_to_cache(self, prompt: str, response: str, route: str):
        emb = self.get_embedding(prompt)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO semantic_cache (prompt, embedding, response, route) VALUES (?, ?, ?, ?)",
                (prompt, json.dumps(emb), response, route),
            )
            conn.commit()

    def add_episodic_turn(self, run_id: str, role: str, content: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO chat_history (run_id, role, content) VALUES (?, ?, ?)",
                (run_id, role, content),
            )
            conn.commit()

    def get_episodic_buffer(self, limit: int = 6) -> str:
        """Deterministically injects Tier 1 working memory into the active prompt window."""
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT role, content FROM chat_history ORDER BY id DESC LIMIT ?",
                (limit,),
            )
            rows = list(reversed(cur.fetchall()))
        if not rows:
            return "No prior episodic turns."
        return "\n".join(f"{r.upper()}: {c}" for r, c in rows)

    def commit_ledger_triplets(self, run_id: str, triplets: list[dict]):
        """Writes verified anti-poisoned triplets into the Tier 2 Semantic Ledger."""
        with sqlite3.connect(self.db_path) as conn:
            for t in triplets:
                subj = t.get("subject", "").strip()
                pred = t.get("predicate", "").strip()
                obj = t.get("object", "").strip()
                if subj and pred and obj:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO semantic_ledger (subject, predicate, object, source_run_id)
                        VALUES (?, ?, ?, ?)
                        """,
                        (subj, pred, obj, run_id),
                    )
            conn.commit()

    def get_semantic_ledger_context(self, limit: int = 15) -> str:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT subject, predicate, object FROM semantic_ledger ORDER BY id DESC LIMIT ?",
                (limit,),
            )
            rows = cur.fetchall()
        if not rows:
            return "No permanent semantic facts stored yet."
        return "\n".join(f"- ({s}) --[{p}]--> ({o})" for s, p, o in rows)


# =====================================================================
# 3. AST SECURITY INTERCEPTOR
# =====================================================================
class ASTSecurityInterceptor:
    """Statically parses Python/Z3 code to block destructive calls before execution."""

    FORBIDDEN_MODULES = {"subprocess", "shutil", "pty", "socket", "ctypes"}
    FORBIDDEN_CALLS = {"eval", "exec", "compile", "system", "popen", "remove", "rmdir", "unlink"}

    PATCH_FILE = DATA_DIR / "warden_patches.json"

    @classmethod
    def load_dynamic_patches(cls):
        if cls.PATCH_FILE.exists():
            try:
                data = json.loads(cls.PATCH_FILE.read_text(encoding="utf-8"))
                cls.FORBIDDEN_MODULES.update(data.get("modules", []))
                cls.FORBIDDEN_CALLS.update(data.get("calls", []))
            except Exception:
                pass

    @classmethod
    def register_new_patch(cls, item_type: str, name: str):
        cls.load_dynamic_patches()
        if item_type == "module":
            cls.FORBIDDEN_MODULES.add(name)
        else:
            cls.FORBIDDEN_CALLS.add(name)
        data = {
            "modules": sorted(cls.FORBIDDEN_MODULES),
            "calls": sorted(cls.FORBIDDEN_CALLS),
        }
        cls.PATCH_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def verify_code(cls, code_str: str) -> tuple[bool, str]:
        cls.load_dynamic_patches()
        try:
            tree = ast.parse(code_str)
        except SyntaxError as e:
            return False, f"AST SyntaxError: {e}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in cls.FORBIDDEN_MODULES:
                        return False, f"Blocked forbidden import: {root_mod}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in cls.FORBIDDEN_MODULES:
                    return False, f"Blocked forbidden import from: {root_mod}"
            elif isinstance(node, ast.Call):
                # Check direct calls like eval() or exec()
                if isinstance(node.func, ast.Name) and node.func.id in cls.FORBIDDEN_CALLS:
                    return False, f"Blocked forbidden function call: {node.func.id}()"
                # Check attribute calls like os.system() or subprocess.run(shell=True)
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr in cls.FORBIDDEN_CALLS:
                        return False, f"Blocked forbidden method call: .{node.func.attr}()"
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            return False, "Blocked catastrophic security flaw: shell=True"

        return True, "AST_VERIFIED_SAFE"


if __name__ == "__main__":
    print("[*] Initializing Nova 3.0 Foundation...")
    bus = TraceBus()
    mem = BiLevelMemory()
    run_id = bus.new_run_id()
    bus.log_event(run_id, "BOOT_TEST", "system", {"msg": "Foundation initialized cleanly."})
    safe, msg = ASTSecurityInterceptor.verify_code("from z3 import *\nx = Int('x')\ns = Solver()")
    print(f"[+] Traceability Bus active at: {TRACE_PATH}")
    print(f"[+] Bi-Level SQLite Memory active at: {DB_PATH}")
    print(f"[+] AST Security Check Test: {safe} ({msg})")
