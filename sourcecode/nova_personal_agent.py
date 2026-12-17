import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from nova_dsl_pipeline import get_shared_runner, run_nova_dsl_pipeline

BASE_DIR = Path("/home/abhiram/NOVA-3/sourcecode")
SOURCE_DIR = BASE_DIR.resolve()
DB_PATH = SOURCE_DIR / "nova_knowledge.db"
MEMORY_PATH = BASE_DIR / "nova_agent_memory.json"
WORKSPACE_DIR = BASE_DIR / "agent_workspace"
MAX_FILE_BYTES = 262_144  # 256 KB
MAX_OUTPUT_CHARS = 16_000
MAX_TIMEOUT_SEC = 15
MAX_MEM_BYTES = 256 * 1024 * 1024  # 256 MB
MAX_CPU_SEC = 5


class SandboxedSensorium:
    """Read-only Linux /proc hardware telemetry reader."""

    @staticmethod
    def read_telemetry() -> Dict[str, Any]:
        mem_total_mb = 0
        mem_avail_mb = 0
        load_1m = "0.0"
        disk_free_gb = 0.0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        mem_total_mb = int(line.split()[1]) // 1024
                    elif line.startswith("MemAvailable:"):
                        mem_avail_mb = int(line.split()[1]) // 1024
            with open("/proc/loadavg", "r", encoding="utf-8") as f:
                load_1m = f.read().split()[0]
            disk_free_gb = round(shutil.disk_usage("/").free / (1024 ** 3), 2)
        except Exception:
            pass
        return {
            "ram_avail_mb": mem_avail_mb,
            "ram_total_mb": mem_total_mb,
            "cpu_load_1m": load_1m,
            "disk_free_gb": disk_free_gb,
        }


def is_explicit_user_confirmation(raw_user_input: Optional[str]) -> bool:
    """True only when raw user input explicitly confirms (never model output)."""
    if not isinstance(raw_user_input, str):
        return False
    cleaned = raw_user_input.strip().lower()
    return cleaned in {"y", "yes", "confirm", "confirmed", "approve", "approved", "run", "ok"}


class PersistentMemory:
    def __init__(self, path: Path = MEMORY_PATH) -> None:
        self.path = Path(os.path.realpath(path))
        self.data = self._load()

    def _default(self) -> Dict[str, Any]:
        return {
            "preferences": {"units": "metric", "require_verified_math": True},
            "reminders": [],
            "episodes": [],
        }

    def _load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return self._default()
        try:
            parsed = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                return self._default()
            default = self._default()
            for k, v in default.items():
                parsed.setdefault(k, v)
            return parsed
        except Exception:
            return self._default()

    def save(self) -> None:
        parent = self.path.parent
        parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.data, indent=2).encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(prefix=".nova_mem_", suffix=".tmp", dir=str(parent))
        try:
            with os.fdopen(fd, "wb") as tmp_file:
                tmp_file.write(payload)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_name, str(self.path))
        except Exception:
            try:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def search_episodes(
        self,
        query: str = "",
        status: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        q = query.strip().lower()
        st = status.strip().upper() if status else None
        matches: List[Dict[str, Any]] = []
        for ep in reversed(self.data.get("episodes", [])):
            if st and ep.get("status", "").upper() != st:
                continue
            haystack = f"{ep.get('goal', '')} {ep.get('summary', '')} {ep.get('status', '')}".lower()
            if q and q not in haystack:
                continue
            matches.append(ep)
            if len(matches) >= max(1, limit):
                break
        return matches

    def list_reminders(self, include_done: bool = True) -> List[Dict[str, Any]]:
        items = self.data.get("reminders", [])
        if include_done:
            return list(items)
        return [r for r in items if not r.get("done")]

    def complete_reminder(self, reminder_id: int) -> Optional[Dict[str, Any]]:
        for r in self.data.get("reminders", []):
            if r.get("id") == reminder_id:
                r["done"] = True
                r["completed_at"] = datetime.now(timezone.utc).isoformat()
                self.save()
                return r
        return None

    def add_reminder(self, title: str, due_hint: str) -> Dict[str, Any]:
        clean_title = " ".join(str(title).strip().split())[:240]
        clean_due = " ".join(str(due_hint).strip().split())[:120]
        if not clean_title:
            raise ValueError("Reminder title cannot be empty")
        item = {
            "id": len(self.data["reminders"]) + 1,
            "title": clean_title,
            "due_hint": clean_due or "later",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "done": False,
        }
        self.data["reminders"].append(item)
        self.save()
        return item

    def record_episode(self, goal: str, status: str, summary: str) -> None:
        self.data["episodes"].append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "goal": str(goal)[:300],
                "status": str(status)[:64],
                "summary": str(summary)[:500],
            }
        )
        self.save()


def _safe_workspace_path(rel_or_name: str, must_exist: bool = False) -> Path:
    if not isinstance(rel_or_name, str) or not rel_or_name.strip():
        raise ValueError("Filename must be a non-empty string")
    normalized = unicodedata.normalize("NFC", rel_or_name.strip())
    if "\x00" in normalized:
        raise ValueError("Null byte not allowed in path")

    candidate = Path(normalized)
    if candidate.is_absolute():
        raise ValueError(f"Absolute paths are not allowed: {rel_or_name}")

    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    root_real = os.path.realpath(str(WORKSPACE_DIR))
    target_real = os.path.realpath(str(WORKSPACE_DIR / candidate))

    try:
        common = os.path.commonpath([root_real, target_real])
    except ValueError as exc:
        raise ValueError(f"Invalid path relative to workspace: {rel_or_name}") from exc

    if common != root_real or target_real == root_real:
        raise ValueError(f"Path escapes agent_workspace: {rel_or_name}")

    cur = Path(root_real)
    for part in candidate.parts:
        if part in ("", "."):
            continue
        cur = cur / part
        if cur.is_symlink():
            sym_real = os.path.realpath(str(cur))
            if os.path.commonpath([root_real, sym_real]) != root_real:
                raise ValueError(f"Symlink escapes agent_workspace: {rel_or_name}")

    target = Path(target_real)
    if must_exist and not target.exists():
        raise FileNotFoundError(f"File not found in workspace: {rel_or_name}")

    return target


def _safe_script_env() -> Dict[str, str]:
    env: Dict[str, str] = {}
    for key in ("PATH", "LANG", "LC_ALL", "PYTHONIOENCODING"):
        if key in os.environ:
            env[key] = os.environ[key]
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _set_resource_limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (MAX_CPU_SEC, MAX_CPU_SEC))
    resource.setrlimit(resource.RLIMIT_AS, (MAX_MEM_BYTES, MAX_MEM_BYTES))


class NovaPersonalAgent:
    def __init__(
        self,
        memory: Optional[PersistentMemory] = None,
        runner: Any = None,
        confirm_overwrite: Optional[Callable[[Path], bool]] = None,
        allow_script_execution: bool = False,
    ) -> None:
        self.memory = memory or PersistentMemory()
        self.runner = runner if runner is not None else get_shared_runner()
        self.confirm_overwrite = confirm_overwrite
        self.allow_script_execution = allow_script_execution
        self.tools: Dict[str, Callable[..., Dict[str, Any]]] = {
            "solve_math": self._tool_solve_math,
            "write_file": self._tool_write_file,
            "read_file": self._tool_read_file,
            "add_reminder": self._tool_add_reminder,
            "run_script": self._tool_run_script,
        }

    @staticmethod
    def format_solved_result(math_res: Dict[str, Any]) -> str:
        repaired = bool(math_res.get("repaired")) or int(math_res.get("attempts", 1)) > 1
        tag = " [repaired]" if repaired else ""
        model_str = json.dumps(math_res.get("model", {}))
        dsl_str = math_res.get("dsl", "")
        return f"Answer: {model_str}{tag} | Parsed equations/DSL: {dsl_str}"

    def _tool_solve_math(self, prompt_text: str, max_retries: int = 2) -> Dict[str, Any]:
        res = run_nova_dsl_pipeline(prompt_text, runner=self.runner, max_retries=max_retries)
        if isinstance(res, dict):
            repaired = bool(res.get("repaired")) or int(res.get("attempts", 1)) > 1
            res.setdefault("repaired", repaired)
            res["formatted"] = self.format_solved_result(res)
        return res

    def _tool_write_file(
        self,
        filename: str,
        content: str,
        overwrite: bool = False,
        raw_user_input: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            path = _safe_workspace_path(filename, must_exist=False)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        if path.exists():
            if path.is_dir():
                return {"ok": False, "error": f"Target is a directory: {filename}"}
            user_ok = is_explicit_user_confirmation(raw_user_input)
            allowed = bool(overwrite or user_ok) or (
                self.confirm_overwrite(path) if callable(self.confirm_overwrite) else False
            )
            if not allowed:
                return {
                    "ok": False,
                    "needs_confirmation": True,
                    "path": str(path),
                    "error": f"Refusing to overwrite existing file without confirmation: {filename}",
                }

        encoded = content.encode("utf-8")
        if len(encoded) > MAX_FILE_BYTES:
            return {
                "ok": False,
                "error": f"Content exceeds max allowed size ({len(encoded)} > {MAX_FILE_BYTES} bytes)",
            }

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded)
        return {"ok": True, "path": str(path), "bytes": len(encoded)}

    def _tool_read_file(self, filename: str) -> Dict[str, Any]:
        try:
            path = _safe_workspace_path(filename, must_exist=True)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        if path.is_dir():
            return {"ok": False, "error": f"Target is a directory: {filename}"}

        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            return {
                "ok": False,
                "error": f"File exceeds max read size ({size} > {MAX_FILE_BYTES} bytes)",
            }

        return {"ok": True, "path": str(path), "content": path.read_text(encoding="utf-8")}

    def _tool_add_reminder(self, title: str, due_hint: str = "today") -> Dict[str, Any]:
        try:
            item = self.memory.add_reminder(title=title, due_hint=due_hint)
            return {"ok": True, "reminder": item}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _tool_run_script(
        self,
        code: str,
        timeout_sec: int = 5,
        raw_user_input: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Host execution is disabled by default; requires explicit raw-user confirmation and bwrap."""
        if not isinstance(code, str) or not code.strip():
            return {"ok": False, "error": "Script code must be a non-empty string"}

        if not self.allow_script_execution or not is_explicit_user_confirmation(raw_user_input):
            return {
                "ok": False,
                "executed": False,
                "blocked_by_policy": True,
                "needs_user_confirmation": True,
                "code": code,
                "error": "Script execution disabled by default; returning code without executing.",
            }

        bwrap = shutil.which("bwrap")
        if not bwrap:
            return {
                "ok": False,
                "executed": False,
                "blocked_by_policy": True,
                "code": code,
                "error": "bwrap not available; refusing unsandboxed host execution.",
            }

        WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        ws_real = os.path.realpath(str(WORKSPACE_DIR))
        bounded_timeout = max(1, min(int(timeout_sec), MAX_TIMEOUT_SEC))

        cmd = [
            bwrap,
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--tmpfs", "/home",
        ]
        # If the Python interpreter/venv lives under /home, expose only that venv read-only.
        exe_abs = os.path.abspath(sys.executable)
        prefix_abs = os.path.abspath(sys.prefix)
        if (exe_abs.startswith("/home/") or prefix_abs.startswith("/home/")) and os.path.isdir(prefix_abs):
            cmd.extend(["--ro-bind", prefix_abs, prefix_abs])

        cmd.extend([
            "--bind", ws_real, ws_real,
            "--chdir", ws_real,
            "--unshare-net",
            "--unshare-pid",
            "--new-session",
            "--die-with-parent",
            sys.executable, "-I", "-c", code,
        ])

        try:
            proc = subprocess.run(
                cmd,
                env=_safe_script_env(),
                capture_output=True,
                text=True,
                timeout=bounded_timeout,
                preexec_fn=_set_resource_limits,
            )
            return {
                "ok": proc.returncode == 0,
                "executed": True,
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip()[:MAX_OUTPUT_CHARS],
                "stderr": proc.stderr.strip()[:MAX_OUTPUT_CHARS],
            }
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            return {
                "ok": False,
                "executed": True,
                "error": f"Script timed out after {bounded_timeout}s",
                "returncode": -1,
                "stdout": out.strip()[:MAX_OUTPUT_CHARS],
                "stderr": err.strip()[:MAX_OUTPUT_CHARS],
            }
        except Exception as exc:
            return {"ok": False, "executed": False, "error": str(exc), "returncode": -1}

    def recall_episodes(
        self,
        query: str = "",
        status: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        return self.memory.search_episodes(query=query, status=status, limit=limit)

    def list_reminders(self, include_done: bool = True) -> List[Dict[str, Any]]:
        return self.memory.list_reminders(include_done=include_done)

    def complete_reminder(self, reminder_id: int) -> Dict[str, Any]:
        updated = self.memory.complete_reminder(reminder_id)
        if updated is None:
            return {"ok": False, "error": f"Reminder not found: {reminder_id}"}
        return {"ok": True, "reminder": updated}

    def run_allocation_workflow(
        self,
        goal: str,
        math_prompt: str,
        report_filename: str,
        reminder_title: Optional[str] = None,
        due_hint: str = "next check-in",
        overwrite: bool = False,
        raw_user_input: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Verify constraints, display parsed equations, and require raw user confirmation before side-effects."""
        trace: List[Dict[str, Any]] = []

        math_res = self.tools["solve_math"](prompt_text=math_prompt)
        repaired = bool(math_res.get("repaired")) or int(math_res.get("attempts", 1)) > 1
        formatted = self.format_solved_result(math_res)
        trace.append({
            "step": "solve_math",
            "ok": math_res.get("ok", False),
            "status": math_res.get("status"),
            "repaired": repaired,
            "dsl": math_res.get("dsl", ""),
        })

        if not math_res.get("ok"):
            msg = f"Aborted side-effects: solver status={math_res.get('status')} ({math_res.get('unresolved_feedback')})"
            self.memory.record_episode(goal=goal, status="BLOCKED_BY_VERIFIER", summary=msg)
            return {
                "ok": False,
                "status": "BLOCKED_BY_VERIFIER",
                "repaired": repaired,
                "dsl": math_res.get("dsl", ""),
                "formatted": formatted,
                "message": msg,
                "trace": trace,
            }

        user_ok = is_explicit_user_confirmation(raw_user_input)
        if not user_ok:
            msg = f"Pending user confirmation after reviewing parsed equations: {formatted}"
            return {
                "ok": False,
                "status": "AWAITING_USER_CONFIRMATION",
                "model": math_res.get("model"),
                "dsl": math_res.get("dsl", ""),
                "repaired": repaired,
                "formatted": formatted,
                "message": msg,
                "trace": trace,
            }

        model_str = json.dumps(math_res.get("model", {}), indent=2)
        repaired_label = "yes (repaired)" if repaired else "no"
        report_body = (
            f"# Verified Allocation Plan\n\n"
            f"- Goal: {goal}\n"
            f"- Verifier Status: {math_res.get('status')} (attempts={math_res.get('attempts')}, repaired={repaired_label})\n"
            f"- Verified Assignment:\n```json\n{model_str}\n```\n"
            f"- Parsed Equations / DSL:\n```\n{math_res.get('dsl', '')}\n```\n"
        )
        file_res = self.tools["write_file"](
            filename=report_filename,
            content=report_body,
            overwrite=overwrite,
            raw_user_input=raw_user_input,
        )
        trace.append({
            "step": "write_file",
            "ok": file_res["ok"],
            "path": file_res.get("path"),
            "needs_confirmation": file_res.get("needs_confirmation", False),
            "error": file_res.get("error"),
        })
        if not file_res["ok"]:
            msg = f"Aborted after math solve: file write failed ({file_res.get('error')})"
            self.memory.record_episode(goal=goal, status="FILE_BLOCKED", summary=msg)
            return {
                "ok": False,
                "status": "FILE_BLOCKED",
                "model": math_res.get("model"),
                "dsl": math_res.get("dsl", ""),
                "repaired": repaired,
                "formatted": formatted,
                "needs_confirmation": file_res.get("needs_confirmation", False),
                "message": msg,
                "trace": trace,
            }

        reminder_out = None
        if reminder_title:
            reminder_out = self.tools["add_reminder"](title=reminder_title, due_hint=due_hint)
            trace.append({
                "step": "add_reminder",
                "ok": reminder_out["ok"],
                "id": reminder_out.get("reminder", {}).get("id"),
            })

        summary = f"{formatted} -> wrote {report_filename}"
        self.memory.record_episode(goal=goal, status="COMPLETED", summary=summary)
        return {
            "ok": True,
            "status": "COMPLETED",
            "model": math_res.get("model"),
            "dsl": math_res.get("dsl", ""),
            "repaired": repaired,
            "formatted": formatted,
            "report_path": file_res["path"],
            "reminder": reminder_out["reminder"] if reminder_out and reminder_out.get("ok") else None,
            "trace": trace,
        }
