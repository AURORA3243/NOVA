import argparse
import contextlib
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
from nova_backends import ExternalModelBackend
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
        provider_spec: Optional[str] = None,
    ) -> None:
        self.enable_teacher = enable_teacher
        self.teacher_engine: Any = None
        self.provider_spec = provider_spec
        self.external_backend: Optional[ExternalModelBackend] = (
            ExternalModelBackend(provider_spec) if provider_spec else None
        )
        self.main_system: Optional[NovaMainSystem] = (
            NovaMainSystem() if (load_llm and not provider_spec) else None
        )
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
        if "VARS:" in problem.upper() and ("|" in problem or "CONSTRAINTS" in problem.upper()):
            student_dsl = Z3GraphOfThoughtsEngine._normalize_syntax(problem)
        elif self.external_backend is not None:
            sys_prompt = (
                "You translate math word problems into formal plain-ASCII Z3 equations.\n"
                "End strictly with VARS: <comma-separated uppercase variables ending with ANS>\n"
                "and CONSTRAINTS: <semicolon-separated equations using +, -, *, /, == defining every variable>."
                if use_real
                else (
                    "You are a mathematical constraint translator. Do NOT write Python code or explanations.\n"
                    "Translate the English word problem into two lines:\n"
                    "VARS: <comma-separated variable names>\n"
                    "CONSTRAINTS: <semicolon-separated equations/inequalities>"
                )
            )
            raw_ext = self.external_backend.generate_messages(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": problem}],
                max_tokens=220 if use_real else 140,
                temperature=0.0,
            )
            if use_real:
                from nova_gsm8k_eval import _repair_gsm8k_dsl

                student_dsl = _repair_gsm8k_dsl(raw_ext)[0]
            else:
                student_dsl = Z3GraphOfThoughtsEngine._normalize_syntax(raw_ext)
        elif self.main_system is not None:
            from pathlib import Path
            import torch

            gsm8k_lora_dir = Path(__file__).resolve().parent / "nova_gsm8k_cot_lora"
            use_gsm8k_adapter = False
            if use_real and gsm8k_lora_dir.exists() and hasattr(self.main_system.model, "load_adapter"):
                if "gsm8k_cot" not in getattr(self.main_system.model, "peft_config", {}):
                    self.main_system.model.load_adapter(str(gsm8k_lora_dir), adapter_name="gsm8k_cot")
                self.main_system.model.set_adapter("gsm8k_cot")
                use_gsm8k_adapter = True
            elif hasattr(self.main_system.model, "set_adapter") and "dsl_compiler" in self.main_system.model.peft_config:
                self.main_system.model.set_adapter("dsl_compiler")

            if use_gsm8k_adapter:
                from nova_gsm8k_eval import COT_DSL_SYS, _repair_gsm8k_dsl

                sys_prompt = COT_DSL_SYS
                max_toks = 220
            else:
                sys_prompt = (
                    "You are a mathematical constraint translator. Do NOT write Python code or explanations.\n"
                    "Translate the English word problem into exactly two lines (stop immediately after the second line):\n"
                    "VARS: <comma-separated variable names>\n"
                    "CONSTRAINTS: <semicolon-separated equations/inequalities>\n\n"
                    "Example:\n"
                    "VARS: M, K\n"
                    "CONSTRAINTS: M > 0; K > 0; M + K == 50; M == 4 * K"
                )
                max_toks = 110

            msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": problem}]
            prompt_str = self.main_system.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            inp = self.main_system.tokenizer(prompt_str, return_tensors="pt").to(self.main_system.device)

            with torch.no_grad():
                out_ids = self.main_system.model.generate(
                    **inp,
                    max_new_tokens=max_toks,
                    do_sample=False,
                    eos_token_id=self.main_system.tokenizer.eos_token_id,
                    pad_token_id=self.main_system.tokenizer.eos_token_id,
                )
            raw_student = self.main_system.tokenizer.decode(
                out_ids[0, inp.input_ids.shape[1] :], skip_special_tokens=True
            ).strip()
            student_dsl = _repair_gsm8k_dsl(raw_student)[0] if use_gsm8k_adapter else raw_student

        def _teacher_fb(p: str, err: str) -> str:
            if self.external_backend is not None:
                return self.external_backend.generate_messages(
                    [
                        {
                            "role": "system",
                            "content": "You are a formal SMT compiler. Output ONLY VARS: and CONSTRAINTS: lines.",
                        },
                        {"role": "user", "content": f"{p}\n\n[Previous Z3 error: {err}]\nFix VARS and CONSTRAINTS."},
                    ],
                    max_tokens=180,
                    temperature=0.0,
                )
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
            feedback_fn=_teacher_fb if (self.enable_teacher or self.external_backend is not None) else None,
        )
        if res.get("status") == "VERIFIED" and res.get("solution") is not None:
            log_verified_breakthrough_to_sqlite(problem, res["dsl"], res["solution"])
        return res

    def compile_optimize_dsl(self, problem: str) -> str:
        """Compiles a natural-language optimization problem into VARS / CONSTRAINTS / MINIMIZE|MAXIMIZE."""
        opt_sys = (
            "Translate the optimization word problem into strictly three lines:\n"
            "VARS: <comma-separated variable names>\n"
            "CONSTRAINTS: <semicolon-separated linear inequalities/equations>\n"
            "MAXIMIZE: <linear objective expression> (or MINIMIZE: <expression>)\n\n"
            "Example:\n"
            "User: Allocate CPU X and GPU Y up to 100 units total with X >= 10, Y >= 20, maximizing 3*X + 5*Y.\n"
            "Assistant:\nVARS: X, Y\nCONSTRAINTS: X + Y <= 100; X >= 10; Y >= 20\nMAXIMIZE: 3 * X + 5 * Y"
        )
        if self.external_backend is not None:
            raw = self.external_backend.generate_messages(
                [{"role": "system", "content": opt_sys}, {"role": "user", "content": problem}],
                max_tokens=160,
                temperature=0.0,
            )
            return Z3GraphOfThoughtsEngine._normalize_syntax(raw)
        if self.enable_teacher:
            teacher = self._get_teacher()
            raw, _ = teacher.generate_fast(
                [{"role": "system", "content": opt_sys}, {"role": "user", "content": problem}],
                max_tokens=140,
            )
            return Z3GraphOfThoughtsEngine._normalize_syntax(raw)
        if self.main_system is None:
            return problem
        import torch

        msgs = [{"role": "system", "content": opt_sys}, {"role": "user", "content": problem}]
        p_str = self.main_system.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.main_system.tokenizer(p_str, return_tensors="pt").to(self.main_system.device)
        if hasattr(self.main_system.model, "disable_adapter"):
            with self.main_system.model.disable_adapter():
                with torch.no_grad():
                    out = self.main_system.model.generate(
                        **inp,
                        max_new_tokens=140,
                        do_sample=False,
                        eos_token_id=self.main_system.tokenizer.eos_token_id,
                        pad_token_id=self.main_system.tokenizer.eos_token_id,
                    )
        else:
            with torch.no_grad():
                out = self.main_system.model.generate(
                    **inp,
                    max_new_tokens=140,
                    do_sample=False,
                    eos_token_id=self.main_system.tokenizer.eos_token_id,
                    pad_token_id=self.main_system.tokenizer.eos_token_id,
                )
        raw = self.main_system.tokenizer.decode(out[0, inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
        return Z3GraphOfThoughtsEngine._normalize_syntax(raw)

    def _solve_prose_number(self, problem: str) -> Optional[float]:
        """Runs step-by-step prose solving on Teacher 1.5B (if enabled), external backend, or resident base 0.5B."""
        if self.external_backend is not None:
            txt = self.external_backend.generate_messages(
                [
                    {"role": "system", "content": "Solve step by step concisely. End your answer with #### <number>."},
                    {"role": "user", "content": problem},
                ],
                max_tokens=220,
                temperature=0.0,
            )
        elif self.enable_teacher:
            teacher = self._get_teacher()
            txt, _ = teacher.generate_fast(
                [
                    {"role": "system", "content": "Solve step by step concisely. End your answer with #### <number>."},
                    {"role": "user", "content": problem},
                ],
                max_tokens=220,
            )
        elif self.main_system is not None:
            import torch

            msgs = [
                {"role": "system", "content": "Solve step by step concisely. End your answer with #### <number>."},
                {"role": "user", "content": problem},
            ]
            p_str = self.main_system.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = self.main_system.tokenizer(p_str, return_tensors="pt").to(self.main_system.device)
            ctx = (
                self.main_system.model.disable_adapter()
                if hasattr(self.main_system.model, "disable_adapter")
                else contextlib.nullcontext()
            )
            with ctx, torch.no_grad():
                out = self.main_system.model.generate(
                    **inp,
                    max_new_tokens=220,
                    do_sample=False,
                    eos_token_id=self.main_system.tokenizer.eos_token_id,
                    pad_token_id=self.main_system.tokenizer.eos_token_id,
                )
            txt = self.main_system.tokenizer.decode(out[0, inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
        else:
            return None

        m = re.search(r"####\s*\$?([-+]?[\d,]+(?:\.\d+)?)", txt)
        if m:
            return float(m.group(1).replace(",", ""))
        clean = re.sub(r"[\*\_\\\(\)\[\]\$]", " ", txt)
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", clean)
        if not nums:
            return None
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            return None

    def solve_strict_consensus(self, problem: str) -> Dict[str, Any]:
        """Requires both Z3-verified DSL and step-by-step prose solving to agree within 1e-2."""
        needs_real = bool(
            re.search(r"(?:\d+\.\d+|%|half|third|fourth|quarter|ratio|fraction|average|discount|/)", problem, re.I)
        )
        z3_res = self.solve_dsl_problem(problem, use_real=needs_real)
        if z3_res.get("status") != "VERIFIED" or not z3_res.get("solution"):
            return {
                "route": "STRICT_CONSENSUS",
                "ok": False,
                "result": z3_res,
                "output": f"[UNVERIFIED — {z3_res.get('status')}] {z3_res.get('reason', 'could not verify DSL')}",
            }

        sol = z3_res["solution"]
        z3_val = float(sol["ANS"]) if "ANS" in sol else float(list(sol.values())[-1])
        prose_val = self._solve_prose_number(problem)
        if prose_val is None:
            return {
                "route": "STRICT_CONSENSUS",
                "ok": False,
                "z3_value": z3_val,
                "prose_value": None,
                "result": z3_res,
                "output": f"[ABSTAINED — NO PROSE NUMBER] Z3={z3_val:g} {sol}\nDSL: {z3_res.get('dsl')}",
            }
        if abs(z3_val - prose_val) <= 1e-2:
            return {
                "route": "STRICT_CONSENSUS",
                "ok": True,
                "z3_value": z3_val,
                "prose_value": prose_val,
                "result": z3_res,
                "output": f"[CONSENSUS VERIFIED (Z3 == Prose == {z3_val:g})] {sol}\nDSL: {z3_res.get('dsl')}",
            }
        return {
            "route": "STRICT_CONSENSUS",
            "ok": False,
            "z3_value": z3_val,
            "prose_value": prose_val,
            "result": z3_res,
            "output": f"[CONFLICT — Z3={z3_val:g} vs Prose={prose_val:g}] Refusing unagreed answer.\nDSL: {z3_res.get('dsl')}",
        }

    def solve_passk_majority(self, problem: str, k: int = 5) -> Dict[str, Any]:
        """Samples K DSL candidates (1 greedy + K-1 stochastic) and selects the top Z3-verified majority cluster."""
        from nova_passk_eval import select_z3_majority_answer

        needs_real = bool(
            re.search(r"(?:\d+\.\d+|%|half|third|fourth|quarter|ratio|fraction|average|discount|/)", problem, re.I)
        )
        gate = self.real_gate if needs_real else self.int_gate

        candidates: list[str] = []
        if "VARS:" in problem.upper() and ("|" in problem or "CONSTRAINTS" in problem.upper()):
            candidates = [Z3GraphOfThoughtsEngine._normalize_syntax(problem)]
        elif self.external_backend is not None:
            from nova_gsm8k_eval import COT_DSL_SYS

            for idx in range(k):
                temp = 0.0 if idx == 0 else 0.7
                candidates.append(
                    self.external_backend.generate_messages(
                        [{"role": "system", "content": COT_DSL_SYS}, {"role": "user", "content": problem}],
                        max_tokens=220,
                        temperature=temp,
                    )
                )
        elif self.main_system is not None:
            from pathlib import Path
            import torch
            from nova_gsm8k_eval import COT_DSL_SYS

            gsm8k_lora_dir = Path(__file__).resolve().parent / "nova_gsm8k_cot_lora"
            if needs_real and gsm8k_lora_dir.exists() and hasattr(self.main_system.model, "load_adapter"):
                if "gsm8k_cot" not in getattr(self.main_system.model, "peft_config", {}):
                    self.main_system.model.load_adapter(str(gsm8k_lora_dir), adapter_name="gsm8k_cot")
                self.main_system.model.set_adapter("gsm8k_cot")
            elif hasattr(self.main_system.model, "set_adapter") and "dsl_compiler" in self.main_system.model.peft_config:
                self.main_system.model.set_adapter("dsl_compiler")

            msgs = [{"role": "system", "content": COT_DSL_SYS}, {"role": "user", "content": problem}]
            p_str = self.main_system.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = self.main_system.tokenizer(p_str, return_tensors="pt").to(self.main_system.device)
            with torch.no_grad():
                g_out = self.main_system.model.generate(
                    **inp,
                    max_new_tokens=220,
                    do_sample=False,
                    eos_token_id=self.main_system.tokenizer.eos_token_id,
                    pad_token_id=self.main_system.tokenizer.eos_token_id,
                )
                candidates.append(
                    self.main_system.tokenizer.decode(g_out[0, inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
                )
                if k > 1:
                    s_out = self.main_system.model.generate(
                        **inp,
                        max_new_tokens=220,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                        num_return_sequences=k - 1,
                        eos_token_id=self.main_system.tokenizer.eos_token_id,
                        pad_token_id=self.main_system.tokenizer.eos_token_id,
                    )
                    for row in s_out:
                        candidates.append(
                            self.main_system.tokenizer.decode(row[inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
                        )
        else:
            return {
                "route": "PASSK_MAJORITY",
                "ok": False,
                "output": "Pass@K majority voting requires loaded LLM weights, --provider, or explicit VARS: DSL.",
            }

        maj = select_z3_majority_answer(candidates, gate)
        if not maj["ok"]:
            return {
                "route": "PASSK_MAJORITY",
                "ok": False,
                "result": maj,
                "output": f"[UNVERIFIED — PASS@{k}] 0/{len(candidates)} candidates passed Z3 gate.",
            }
        return {
            "route": "PASSK_MAJORITY",
            "ok": True,
            "result": maj,
            "output": (
                f"[PASS@{k} Z3 MAJORITY ({maj['votes']}/{maj['valid_count']} valid votes, "
                f"{maj['total_candidates']} samples)] ANS={maj['answer']:g} {maj['solution']}\nDSL: {maj['dsl']}"
            ),
        }

    def solve_pal_program(self, problem_or_code: str) -> Dict[str, Any]:
        """Compiles sequential Python-subset SSA assignments + min/max/abs through ConstitutionalZ3Gatekeeper."""
        text = problem_or_code.strip()
        if "STEPS:" in text.upper() or "```" in text or re.search(r"^\s*[A-Za-z_]\w*\s*=", text, flags=re.M):
            res = self.real_gate.verify_and_solve_program(text, domain="real")
            ok = res.get("status") == "VERIFIED_UNIQUE_SAFE"
            out = (
                f"[PAL-TO-Z3 VERIFIED] ANS={res['answer']:g} {res['solution']}\nSTEPS:\n{res['code']}"
                if ok
                else f"[UNVERIFIED — {res.get('status')}] {res.get('reason', 'could not verify')}"
            )
            return {"route": "PAL_Z3", "ok": ok, "result": res, "output": out}

        pal_sys = (
            "Solve math word problems by writing short sequential Python arithmetic assignments inside a ```python block.\n"
            "Use simple variable assignments (=, +, -, *, /, +=, -=, *=, /=) and min(), max(), abs() only. No loops or imports.\n"
            "End with ANS = <final value>."
        )
        raw_code = ""
        if self.external_backend is not None:
            raw_code = self.external_backend.generate_messages(
                [{"role": "system", "content": pal_sys}, {"role": "user", "content": text}], max_tokens=180, temperature=0.0
            )
        elif self.enable_teacher:
            raw_code, _ = self._get_teacher().generate_fast(
                [{"role": "system", "content": pal_sys}, {"role": "user", "content": text}], max_tokens=180
            )
        elif self.main_system is not None:
            import torch

            msgs = [{"role": "system", "content": pal_sys}, {"role": "user", "content": text}]
            p_str = self.main_system.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = self.main_system.tokenizer(p_str, return_tensors="pt").to(self.main_system.device)
            ctx = (
                self.main_system.model.disable_adapter()
                if hasattr(self.main_system.model, "disable_adapter")
                else contextlib.nullcontext()
            )
            with ctx, torch.no_grad():
                out = self.main_system.model.generate(
                    **inp,
                    max_new_tokens=180,
                    do_sample=False,
                    eos_token_id=self.main_system.tokenizer.eos_token_id,
                    pad_token_id=self.main_system.tokenizer.eos_token_id,
                )
            raw_code = self.main_system.tokenizer.decode(out[0, inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
        else:
            return {"route": "PAL_Z3", "ok": False, "output": "PAL-to-Z3 requires loaded LLM, --provider, or explicit STEPS: code."}

        res = self.real_gate.verify_and_solve_program(raw_code, domain="real")
        ok = res.get("status") == "VERIFIED_UNIQUE_SAFE"
        out = (
            f"[PAL-TO-Z3 VERIFIED] ANS={res['answer']:g} {res['solution']}\nSTEPS:\n{res['code']}"
            if ok
            else f"[UNVERIFIED — {res.get('status')}] {res.get('reason', 'could not verify')}"
        )
        return {"route": "PAL_Z3", "ok": ok, "result": res, "output": out}

    def handle_input(self, user_input: str, raw_confirmation: Optional[str] = None) -> Dict[str, Any]:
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

        if low.startswith("/remind "):
            title = stripped[len("/remind ") :].strip()
            res = self.agent.tools["add_reminder"](title=title)
            return {"route": "ADD_REMINDER", "ok": bool(res.get("ok")), "result": res, "output": json.dumps(res)}

        if low.startswith("/write "):
            payload = stripped[len("/write ") :].strip()
            if "|" not in payload:
                return {"route": "WRITE_FILE", "ok": False, "output": "Usage: /write <filename> | <content>"}
            fname, content = [x.strip() for x in payload.split("|", 1)]
            res = self.agent.tools["write_file"](filename=fname, content=content, raw_user_input=raw_confirmation)
            return {"route": "WRITE_FILE", "ok": bool(res.get("ok")), "result": res, "output": json.dumps(res)}

        if low.startswith("/read "):
            fname = stripped[len("/read ") :].strip()
            res = self.agent.tools["read_file"](filename=fname)
            return {"route": "READ_FILE", "ok": bool(res.get("ok")), "result": res, "output": res.get("content", json.dumps(res))}

        if low.startswith("/run "):
            code = stripped[len("/run ") :].strip()
            res = self.agent.tools["run_script"](code=code, raw_user_input=raw_confirmation)
            return {"route": "RUN_SCRIPT", "ok": bool(res.get("ok")), "result": res, "output": json.dumps(res)}

        if low.startswith("/opt "):
            payload = stripped[len("/opt ") :].strip()
            if "VARS:" in payload.upper() and ("CONSTRAINTS" in payload.upper() or "|" in payload):
                dsl_text = Z3GraphOfThoughtsEngine._normalize_syntax(payload)
            else:
                dsl_text = self.compile_optimize_dsl(payload)
            use_real = "." in dsl_text or "/" in dsl_text
            gate = self.real_gate if use_real else self.int_gate
            res = gate.verify_and_solve(dsl_text, require_unique=False)
            ok = res.get("status") in ("VERIFIED_OPTIMAL_SAFE", "VERIFIED_UNIQUE_SAFE")
            return {"route": "Z3_OPTIMIZE", "ok": ok, "dsl": dsl_text, "result": res, "output": json.dumps(res)}

        if low.startswith("/allocate "):
            payload = stripped[len("/allocate ") :].strip()
            if "|" not in payload:
                return {"route": "ALLOCATE", "ok": False, "output": "Usage: /allocate <report.md> | <math problem>"}
            report_file, math_prompt = [x.strip() for x in payload.split("|", 1)]
            res = self.agent.run_allocation_workflow(
                goal=math_prompt,
                math_prompt=math_prompt,
                report_filename=report_file,
                raw_user_input=raw_confirmation,
            )
            return {"route": "ALLOCATE", "ok": bool(res.get("ok")), "result": res, "output": res.get("formatted", json.dumps(res))}

        if low == "/replay":
            count = 0
            if DB_PATH.exists():
                with contextlib.closing(sqlite3.connect(DB_PATH)) as conn:
                    count = conn.execute("SELECT COUNT(*) FROM verified_dsl_replay").fetchone()[0]
            return {"route": "REPLAY", "ok": True, "count": count, "output": f"verified_dsl_replay rows: {count}"}

        if low == "/sleep":
            res = run_sleep_phase_consolidation(dry_run=(self.main_system is None))
            return {"route": "SLEEP_CONSOLIDATION", "ok": bool(res.get("ok")), "output": json.dumps(res)}

        if low.startswith("/consensus "):
            prob = stripped.split(" ", 1)[1].strip()
            if self.main_system is None and not self.enable_teacher and self.external_backend is None:
                return {
                    "route": "STRICT_CONSENSUS",
                    "ok": False,
                    "output": "Strict Z3==Prose consensus requires loaded LLM weights or --provider (omit --no-llm).",
                }
            return self.solve_strict_consensus(prob)

        if low.startswith("/passk "):
            parts = stripped[len("/passk ") :].strip().split(" ", 1)
            if len(parts) == 2 and parts[0].isdigit():
                k_val, prob = max(1, int(parts[0])), parts[1].strip()
            else:
                k_val, prob = 5, stripped[len("/passk ") :].strip()
            return self.solve_passk_majority(prob, k=k_val)

        if low.startswith("/pal "):
            return self.solve_pal_program(stripped[len("/pal ") :].strip())

        if low.startswith(("/solve ", "/real ")):
            prob = stripped.split(" ", 1)[1].strip()
            needs_real = low.startswith("/real ") or bool(
                re.search(r"(?:\d+\.\d+|%|half|third|fourth|quarter|ratio|fraction|average|discount|/)", prob, re.I)
            )
            res = self.solve_dsl_problem(prob, use_real=needs_real)
            ok = res.get("status") == "VERIFIED"
            tag = " [repaired]" if res.get("depth", 0) > 0 else ""
            out = (
                f"[CHECKED: consistent and unique]{tag} {res.get('solution')}\nDSL: {res.get('dsl')}"
                if ok
                else f"[UNVERIFIED — {res.get('status')}] {res.get('reason', 'could not verify')}"
            )
            return {"route": "Z3_REAL" if needs_real else "Z3_INT", "ok": ok, "result": res, "output": out}

        calc_val = SafeCalculator.try_eval_arithmetic(stripped)
        if calc_val is not None:
            return {"route": "AST_CALC", "ok": True, "value": calc_val, "output": str(calc_val)}

        if self.external_backend is not None:
            ext_out = self.external_backend.generate_messages(
                [{"role": "user", "content": stripped}], max_tokens=220, temperature=0.0
            )
            return {"route": f"BACKEND:{self.external_backend.provider.upper()}", "ok": True, "output": ext_out}

        if self.main_system is None:
            return {"route": "OFFLINE_NO_LLM", "ok": False, "output": "LLM disabled; use /status, /reminders, /replay, or arithmetic."}

        out = self.main_system.run_query(stripped)
        return {"route": "MAIN_SYSTEM", "ok": True, "output": str(out)}

    def repl(self) -> None:
        print("=" * 88)
        print("NOVA 3.0 UNIFIED CLI (/status, /facts, /reminders, /remind, /write, /read, /run, /solve, /real, /opt, /sleep, exit)")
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
            inner = res.get("result") or {}
            if isinstance(inner, dict) and (
                inner.get("needs_confirmation")
                or inner.get("needs_user_confirmation")
                or inner.get("status") == "AWAITING_USER_CONFIRMATION"
            ):
                print(f"[{res['route']}]\n{res['output']}")
                raw_confirm = input("Explicit confirmation required [yes/no]: ").strip()
                res = self.handle_input(user_in, raw_confirmation=raw_confirm)
            print(f"[{res['route']}]\n{res['output']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="NOVA-3 Unified Neuro-Symbolic CLI")
    parser.add_argument("--query", "-q", type=str, help="Run a single query and exit")
    parser.add_argument("--teacher", action="store_true", help="Enable 1.5B Split-VRAM teacher fallback")
    parser.add_argument("--allow-scripts", action="store_true", help="Opt-in to bwrap-sandboxed script execution")
    parser.add_argument("--confirm", action="store_true", help="Explicit user confirmation for --query side-effects")
    parser.add_argument("--no-llm", action="store_true", help="Run fast deterministic tools without loading weights")
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="External/legacy backend spec (openai:gpt-3.5-turbo, anthropic:claude-3-haiku-20240307, ollama:..., hf:...)",
    )
    parser.add_argument("--consensus", action="store_true", help="Require Strict Z3 == Prose consensus on natural-language queries")
    parser.add_argument("--pass-k", type=int, default=0, help="Run K-sample Z3-filtered majority voting (e.g. --pass-k 5)")
    args = parser.parse_args(argv)

    cli = UnifiedNovaCLI(
        enable_teacher=args.teacher,
        allow_script_execution=args.allow_scripts,
        load_llm=not args.no_llm,
        provider_spec=args.provider,
    )
    if args.query:
        q_raw = args.query
        if args.pass_k > 1 and not q_raw.strip().startswith("/"):
            q_in = f"/passk {args.pass_k} {q_raw}"
        elif args.consensus and not q_raw.strip().startswith("/"):
            q_in = f"/consensus {q_raw}"
        else:
            q_in = q_raw
        res = cli.handle_input(q_in, raw_confirmation=("yes" if args.confirm else None))
        print(res["output"])
        return 0 if res.get("ok") else 1
    cli.repl()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
