from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import nova_main

_SHARED_RUNNER: Any = None


def get_shared_runner() -> Any:
    """Loads FastAblationRunner once per process and reuses it across calls."""
    global _SHARED_RUNNER
    if _SHARED_RUNNER is None:
        _, _SHARED_RUNNER = nova_main.build_live_dsl_generator(runner=None)
    return _SHARED_RUNNER


def _run_constitutional_audit(
    dsl_text: Optional[str],
    gatekeeper: Any,
) -> Optional[Dict[str, Any]]:
    if not dsl_text or gatekeeper is None:
        return None
    return gatekeeper.verify_and_solve(dsl_text, require_unique=True)


def run_nova_dsl_pipeline(
    prompt_text: str,
    runner: Any = None,
    max_retries: int = 2,
    use_got_backtrack: bool = True,
    dola_generate_fn: Optional[Callable[[str], str]] = None,
    teacher_generate_fn: Optional[Callable[[str], str]] = None,
    gatekeeper: Any = None,
    log_replay: bool = False,
) -> Dict[str, Any]:
    """
    Unified NOVA-3 DSL entry point combining all blueprint methods:
      - Method A: generate -> format-normalize -> Z3 uniqueness + feedback retry
      - ConstitutionalZ3Gatekeeper: AST-whitelisted safety bounds audit (optional/default)
      - Method C: Graph-of-Thoughts Z3-guided DAG backtracking on failure
      - Method B: Optional Contrastive Layer Decoding (DoLa) fallback
      - Method D: Optional 1.5B Teacher escalation & SQLite verified_dsl_replay logging
    """
    active_runner = runner if runner is not None else get_shared_runner()
    raw = nova_main.solve_with_live_model(
        prompt_text,
        runner=active_runner,
        max_retries=max_retries,
    )
    fin = raw.get("result") or {}
    warnings: List[str] = []
    if fin.get("missing_prompt_nums"):
        warnings.append(f"unused_prompt_nums={fin['missing_prompt_nums']}")
    if fin.get("inversion_hint"):
        warnings.append(f"inversion_hint={fin['inversion_hint']}")

    accepted = bool(raw.get("accepted"))
    status = fin.get("status", "UNKNOWN")
    model_sol = fin.get("model")
    dsl_out = fin.get("normalized_dsl")
    attempts_used = raw.get("attempts_used", 0)
    unresolved = raw.get("unresolved_feedback")
    method_used = "Method_A_Z3_Gate"

    # Constitutional AST + safety bounds audit on Method A output if gatekeeper supplied
    if accepted and gatekeeper is not None:
        gk = _run_constitutional_audit(dsl_out, gatekeeper)
        if gk and gk.get("status") != "VERIFIED_UNIQUE_SAFE":
            accepted = False
            status = gk.get("status", "REJECTED_GATEKEEPER")
            unresolved = gk.get("reason")
            warnings.append(f"constitutional_gate={status}")

    # Escalation to Method C (GoT Z3 DAG Backtracking), Method B (DoLa), and Method D (Teacher)
    if not accepted and use_got_backtrack:
        from nova_autonomous_evolution import (
            Z3GraphOfThoughtsEngine,
            log_verified_breakthrough_to_sqlite,
        )

        got_engine = Z3GraphOfThoughtsEngine(gatekeeper=gatekeeper)
        history = raw.get("history") or []
        seed_dsl = (
            fin.get("normalized_dsl")
            or (history[-1].get("raw_dsl") if history else "")
            or ""
        )

        candidate_sources: List[Tuple[str, str]] = [("Method_C_GoT_DAG", seed_dsl)]
        if dola_generate_fn is not None:
            try:
                candidate_sources.append(("Method_B_DoLa+GoT", dola_generate_fn(prompt_text)))
            except Exception as exc:
                warnings.append(f"dola_error={exc}")
        if teacher_generate_fn is not None:
            try:
                candidate_sources.append(("Method_D_Teacher+GoT", teacher_generate_fn(prompt_text)))
            except Exception as exc:
                warnings.append(f"teacher_error={exc}")

        for src_label, cand_dsl in candidate_sources:
            if not cand_dsl.strip():
                continue
            got_res = got_engine.solve_with_dag_backtracking(prompt_text, cand_dsl)
            if got_res.get("status") == "VERIFIED" and got_res.get("solution") is not None:
                accepted = True
                status = "VERIFIED_UNIQUE"
                model_sol = got_res["solution"]
                dsl_out = got_res["dsl"]
                attempts_used = max(attempts_used + 1, 2)
                unresolved = None
                method_used = f"{src_label}:{got_res.get('node')}"
                if log_replay:
                    log_verified_breakthrough_to_sqlite(prompt_text, dsl_out, model_sol)
                break

    if accepted and log_replay and method_used == "Method_A_Z3_Gate" and model_sol and dsl_out:
        from nova_autonomous_evolution import log_verified_breakthrough_to_sqlite
        log_verified_breakthrough_to_sqlite(prompt_text, dsl_out, model_sol)

    return {
        "ok": accepted,
        "status": status,
        "model": model_sol,
        "dsl": dsl_out,
        "attempts": attempts_used,
        "repaired": bool(attempts_used > 1),
        "method_used": method_used,
        "warnings": warnings,
        "unresolved_feedback": unresolved,
        "raw": raw,
    }


def run_live_pipeline_batch(
    prompts: Iterable[Tuple[str, str]],
    runner: Any = None,
    max_retries: int = 2,
    use_got_backtrack: bool = True,
) -> List[Dict[str, Any]]:
    """Runs (case_id, prompt_text) pairs using a single shared runner instance."""
    active_runner = runner if runner is not None else get_shared_runner()
    outputs: List[Dict[str, Any]] = []
    for case_id, prompt_text in prompts:
        res = run_nova_dsl_pipeline(
            prompt_text,
            runner=active_runner,
            max_retries=max_retries,
            use_got_backtrack=use_got_backtrack,
        )
        outputs.append({"id": case_id, **res})
    return outputs
