import argparse
import json
import re
import sqlite3
import sys
from typing import Any, Dict, Optional

from nova_autonomous_evolution import (
    Z3GraphOfThoughtsEngine,
    log_verified_breakthrough_to_sqlite,
    run_sleep_phase_consolidation,
)
from nova_gatekeeper import ConstitutionalZ3Gatekeeper
from nova_main import NovaMainSystem, SafeCalculator
from nova_personal_agent import DB_PATH, NovaPersonalAgent, SandboxedSensorium


class UnifiedNovaCLI:
    """
    Single production entrypoint unifying:
      - NovaPersonalAgent (workspace containment, confirmation gates, bwrap sandbox)
      - SafeCalculator (0.01ms AST arithmetic) & SandboxedSensorium (/proc telemetry)
      - Resident 0.5B Dual-LoRA + Layer-20 vector router (NovaMainSystem)
      - Method A + Method C (Z3GraphOfThoughtsEngine + ConstitutionalZ3Gatekeeper, Int & Real)
      - Method D (optional 1.5B Split-VRAM Teacher escalation + SQLite experience replay)
    """

    def __init__(
        self,
        enable_teacher: bool = False,
        allow_script_execution: bool = False,
        load_llm: bool = True,
    ) -> None:
        self.enable_teacher = enable_teacher
        self.teacher_engine: Any = None
        self.main_system: Optional[NovaMainSystem] = NovaMainSystem() if load_llm else None
        self.agent = NovaPersonalAgent(
            runner=self.main_system if self.main_system is not None else object(),
            allow_script_execution=allow_script_execution,
        )
        self.int_gate = ConstitutionalZ3Gatekeeper(max_resource_cap=1_000_000, min_var_bound=1, domain="int")
        self.real_gate = ConstitutionalZ3Gatekeeper(max_resource_cap=100_000_000, min_var_bound=0, domain="real")

    def _get_teacher(self):
        if self.teacher_engine is None:
            from nova_gpu_brain import NovaSmartEngine
            self.teacher_engine = NovaSmartEngine()
        return self.teacher_engine

    def solve_dsl_problem(
        self,
        problem: str,
        use_real: bool = False,
        raw_user_input: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compiles and verifies a word problem using 0.5B -> GoT DAG -> optional 1.5B Teacher."""
        domain = "non_negative_real" if use_real else "positive_int"
        gate = self.real_gate if use_real else self.int_gate
        got = Z3GraphOfThoughtsEngine(gatekeeper=gate, check_missing_nums=not use_real, domain=domain)

        student_dsl = ""
        if self.main_system is not None:
            if hasattr(self.main_system.model, "set_adapter") and "dsl_compiler" in self.main_system.model.peft_config:
                self.main_system.model.set_adapter("dsl_compiler")
            msgs = [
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
                {"role": "user", "content": problem},
            ]
            prompt_str = self.main_system.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            inp = self.main_system.tokenizer(prompt_str, return_tensors="pt").to(self.main_system.device)
            import torch

            with torch.no_grad():
                out_ids = self.main_system.model.generate(
                    **inp,
                    max_new_tokens=110,
                    do_sample=False,
                    eos_token_id=self.main_system.tokenizer.eos_token_id,
                    pad_token_id=self.main_system.tokenizer.eos_token_id,
                )
            student_dsl = self.main_system.tokenizer.decode(
                out_ids[0, inp.input_ids.shape[1] :], skip_special_tokens=True
            ).strip()

        def _teacher_fb(p: str, _err: str) -> str:
            if not self.enable_teacher:
                return ""
            teacher = self._get_teacher()
            t_msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are a formal SMT compiler. Output ONLY two lines:\n"
                        "VARS: <comma-separated variables>\n"
                        "CONSTRAINTS: <semicolon-separated equations>"
                    ),
                },
                {"role": "user", "content": p},
            ]
            t_dsl, _ = teacher.generate_fast(t_msgs, max_tokens=110)
            return t_dsl

        res = got.solve_with_dag_backtracking(
            problem,
            student_dsl,
            feedback_fn=_teacher_fb if self.enable_teacher else None,
        )
        if res.get("status") == "VERIFIED" and res.get("solution") is not None:
            log_verified_breakthrough_to_sqlite(problem, res["dsl"], res["solution"])
        return res

    def handle_input(self, user_input: str) -> Dict[str, Any]:
        stripped = user_input.strip()
        low = stripped.lower()

        if low in ("/status", "status", "specs"):
            tel = SandboxedSensorium.read_telemetry()
            return {"route": "SENSORIUM", "ok": True, "telemetry": tel, "output": json.dumps(tel)}

        if low in ("/facts", "facts"):
            facts = self.main_system.ledger.get_all_facts() if self.main_system else {}
            return {"route": "FACTS", "ok": True, "facts": facts, "output": json.dumps(facts)}

        if low in ("/reminders", "reminders"):
            rems = self.agent.list_reminders(include_done=False)
            return {"route": "REMINDERS", "ok": True, "reminders": rems, "output": json.dumps(rems)}

        if low == "/replay":
            count = 0
            if DB_PATH.exists():
                with sqlite3.connect(DB_PATH) as conn:
                    count = conn.execute("SELECT COUNT(*) FROM verified_dsl_replay").fetchone()[0]
            return {"route": "REPLAY", "ok": True, "count": count, "output": f"verified_dsl_replay rows: {count}"}

        if low == "/sleep":
            res = run_sleep_phase_consolidation(dry_run=(self.main_system is None))
            return {"route": "SLEEP_CONSOLIDATION", "ok": bool(res.get("ok")), "output": json.dumps(res)}

        if low.startswith(("/solve ", "/real ")):
            use_real = low.startswith("/real ")
            prob = stripped.split(" ", 1)[1].strip()
            res = self.solve_dsl_problem(prob, use_real=use_real)
            ok = res.get("status") == "VERIFIED"
            tag = " [repaired]" if res.get("depth", 0) > 0 else ""
            out = (
                f"[CHECKED: consistent and unique]{tag} {res.get('solution')}\nDSL: {res.get('dsl')}"
                if ok
                else f"[UNVERIFIED — {res.get('status')}] {res.get('reason', 'could not verify')}"
            )
            return {"route": "Z3_REAL" if use_real else "Z3_INT", "ok": ok, "result": res, "output": out}

        calc_val = SafeCalculator.try_eval_arithmetic(stripped)
        if calc_val is not None:
            return {"route": "AST_CALC", "ok": True, "value": calc_val, "output": str(calc_val)}

        if self.main_system is None:
            return {"route": "OFFLINE_NO_LLM", "ok": False, "output": "LLM disabled; use /status, /reminders, /replay, or arithmetic."}

        out = self.main_system.run_query(stripped)
        return {"route": "MAIN_SYSTEM", "ok": True, "output": str(out)}

    def repl(self) -> None:
        print("=" * 88)
        print("NOVA 3.0 UNIFIED CLI (/status, /facts, /reminders, /replay, /solve, /real, /sleep, exit)")
        print("=" * 88)
        while True:
            try:
                user_in = input("\nAbhiram > ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nShutting down NOVA 3.0.")
                break
            if not user_in:
                continue
            if user_in.lower() in ("exit", "quit", "/exit"):
                print("Shutting down NOVA 3.0.")
                break
            res = self.handle_input(user_in)
            print(f"[{res['route']}]\n{res['output']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="NOVA-3 Unified Neuro-Symbolic CLI")
    parser.add_argument("--query", "-q", type=str, help="Run a single query and exit")
    parser.add_argument("--teacher", action="store_true", help="Enable 1.5B Split-VRAM teacher fallback")
    parser.add_argument("--allow-scripts", action="store_true", help="Opt-in to bwrap-sandboxed script execution")
    parser.add_argument("--no-llm", action="store_true", help="Run fast deterministic tools without loading weights")
    args = parser.parse_args(argv)

    cli = UnifiedNovaCLI(
        enable_teacher=args.teacher,
        allow_script_execution=args.allow_scripts,
        load_llm=not args.no_llm,
    )
    if args.query:
        res = cli.handle_input(args.query)
        print(res["output"])
        return 0 if res.get("ok") else 1
    cli.repl()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
