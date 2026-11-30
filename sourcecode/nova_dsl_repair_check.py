import ast
import re
from typing import Any, Dict, List
from nova_v3_unified import normalize_dsl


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


def _parse_z3_linear_dsl(dsl_text: str):
    """Parses `VARS: a, b | CONSTRAINTS: ...` (or newline-separated) into Z3 Ints + constraints."""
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
            compiled = eval(compile(tree, "<dsl>", "eval"), env, {})
        except Exception as exc:
            return None, f"failed evaluating '{expr}': {exc}"
        constraints.append(compiled)

    return (z3_vars, constraints, Solver, Or, sat), "OK"


def _detect_fraction_inversion(prompt_text: str, dsl_text: str) -> str | None:
    """Flags obvious fraction/multiplier inversions like `Q == 3 * P` when `Q` is a fraction of `P`."""
    frac_map = {
        "half": 2,
        "one-third": 3,
        "one-fourth": 4,
        "one-fifth": 5,
    }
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


def verify_dsl_with_uniqueness(raw_dsl: str, prompt_text: str = "") -> Dict[str, Any]:
    """Normalizes DSL safely, checks prompt number grounding, solves via Z3, and checks uniqueness."""
    prepped = format_two_line_dsl(raw_dsl)
    norm_res = normalize_dsl(prepped)
    if isinstance(norm_res, tuple):
        normalized_dsl = norm_res[0] if norm_res and isinstance(norm_res[0], str) else raw_dsl
        rules = norm_res[1] if len(norm_res) > 1 else []
    else:
        normalized_dsl = norm_res if isinstance(norm_res, str) else raw_dsl
        rules = []

    if not isinstance(normalized_dsl, str):
        normalized_dsl = str(raw_dsl or "")

    prompt_nums = re.findall(r"\b\d+\b", prompt_text or "")
    dsl_nums = set(re.findall(r"\b\d+\b", normalized_dsl))
    missing_nums = list(dict.fromkeys(n for n in prompt_nums if n not in dsl_nums))
    inversion_hint = _detect_fraction_inversion(prompt_text, normalized_dsl)

    parsed, parse_msg = _parse_z3_linear_dsl(normalized_dsl)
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


def _extract_math_adjacent_vars(cons_part: str) -> List[str]:
    """Only infers variables that appear right next to `=`, `<`, `>`, `+`, `-`, `*`, `%`, or digits."""
    reserved = {"AND", "OR", "NOT", "VARS", "CONSTRAINTS", "Int", "Distinct"}
    candidates: List[str] = []
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", cons_part):
        tok = m.group(1)
        if tok in reserved or len(tok) > 3:
            continue
        left_ctx = cons_part[max(0, m.start() - 3) : m.start()]
        right_ctx = cons_part[m.end() : min(len(cons_part), m.end() + 4)]
        near_op = bool(
            re.search(r"[=<>+\-*%]\s*$", left_ctx)
            or re.search(r"^\s*[=<>+\-*%0-9]", right_ctx)
        )
        if near_op and tok not in candidates:
            candidates.append(tok)
    return candidates


def repair_dsl_once(raw_dsl: str, prompt_text: str = "") -> Dict[str, Any]:
    """Runs one bounded deterministic cleanup pass on a failed/unparsed DSL string and re-verifies."""
    initial = verify_dsl_with_uniqueness(raw_dsl, prompt_text=prompt_text)
    if initial["status"] != "PARSE_ERROR":
        return {
            "attempted_repair": False,
            "repair_steps": [],
            "initial": initial,
            "final": initial,
        }

    steps: List[str] = []
    candidate = (raw_dsl or "").strip()

    cleaned = re.sub(r"\s+(?:and|also|,)\s+", "; ", candidate, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n+", "; ", cleaned)
    if cleaned != candidate:
        steps.append("joined_clauses_with_semicolon")
        candidate = cleaned

    has_vars = bool(re.search(r"\bVARS\s*:", candidate, flags=re.IGNORECASE))
    has_cons = bool(re.search(r"\bCONSTRAINTS\s*:", candidate, flags=re.IGNORECASE))
    if not has_vars:
        cons_part = candidate.split(":", 1)[1] if has_cons else candidate
        inferred_vars = _extract_math_adjacent_vars(cons_part)
        if inferred_vars:
            body = cons_part.strip()
            candidate = f"VARS: {', '.join(inferred_vars)} | CONSTRAINTS: {body}"
            steps.append(f"inferred_vars_{','.join(inferred_vars)}")
    elif not has_cons and "|" in candidate:
        left, right = candidate.split("|", 1)
        candidate = f"{left.strip()} | CONSTRAINTS: {right.strip()}"
        steps.append("added_CONSTRAINTS_prefix")

    rechecked = verify_dsl_with_uniqueness(candidate, prompt_text=prompt_text)
    return {
        "attempted_repair": True,
        "repair_steps": steps,
        "initial": initial,
        "final": rechecked,
    }


def main() -> None:
    cases = [
        (
            "Missing prompt number (90 dropped)",
            "Total is 90 and x + y = 90 with x = 2*y",
            "VARS: x, y | CONSTRAINTS: x == 2 * y",
        ),
        (
            "Inverted fraction relation",
            "Q handles one-third as many requests as P; P + Q == 40",
            "VARS: P, Q | CONSTRAINTS: P + Q == 40; Q == 3 * P",
        ),
        (
            "Plain prose (no math operators)",
            "Find x and y",
            "not valid math constraints at all ???",
        ),
    ]
    print("=== NOVA-3 VERIFICATION & BOUNDED REPAIR CHECK ===")
    for label, prompt, dsl in cases:
        out = repair_dsl_once(dsl, prompt_text=prompt)
        fin = out["final"]
        print(
            f"- {label}: {out['initial']['status']} -> {fin['status']} | "
            f"steps={out['repair_steps']} | model={fin['model']} | "
            f"missing_nums={fin['missing_prompt_nums']} | inversion={fin['inversion_hint']}"
        )


if __name__ == "__main__":
    main()
