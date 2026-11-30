from typing import Any, Dict, Iterable, List, Optional, Tuple
import nova_main

_SHARED_RUNNER: Any = None


def get_shared_runner() -> Any:
    """Loads FastAblationRunner once per process and reuses it across calls."""
    global _SHARED_RUNNER
    if _SHARED_RUNNER is None:
        _, _SHARED_RUNNER = nova_main.build_live_dsl_generator(runner=None)
    return _SHARED_RUNNER


def run_nova_dsl_pipeline(
    prompt_text: str,
    runner: Any = None,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """Unified NOVA-3 DSL entry point: generate -> repair -> Z3 verify -> feedback retry."""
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

    return {
        "ok": bool(raw.get("accepted")),
        "status": fin.get("status", "UNKNOWN"),
        "model": fin.get("model"),
        "dsl": fin.get("normalized_dsl"),
        "attempts": raw.get("attempts_used", 0),
        "warnings": warnings,
        "unresolved_feedback": raw.get("unresolved_feedback"),
        "raw": raw,
    }


def run_live_pipeline_batch(
    prompts: Iterable[Tuple[str, str]],
    runner: Any = None,
    max_retries: int = 2,
) -> List[Dict[str, Any]]:
    """Runs (case_id, prompt_text) pairs using a single shared runner instance."""
    active_runner = runner if runner is not None else get_shared_runner()
    outputs: List[Dict[str, Any]] = []
    for case_id, prompt_text in prompts:
        res = run_nova_dsl_pipeline(
            prompt_text,
            runner=active_runner,
            max_retries=max_retries,
        )
        outputs.append({"id": case_id, **res})
    return outputs
