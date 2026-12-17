import ast
import re
import textwrap
from typing import Dict, List, Tuple, Any, Optional
from z3 import If, Int, Optimize, Real, RealVal, Solver, sat, unsat, Or

def z3_val_to_python(val: Any, real_mode: bool) -> Any:
    """Converts Z3 IntNumRef, RatNumRef, or AlgebraicNumRef into int or rounded float."""
    if not real_mode:
        return val.as_long()
    if hasattr(val, "as_fraction"):
        frac = val.as_fraction()
        return int(frac) if frac.denominator == 1 else round(float(frac), 6)
    if hasattr(val, "approx"):
        frac = val.approx(10).as_fraction()
        return int(frac) if frac.denominator == 1 else round(float(frac), 6)
    if hasattr(val, "as_long"):
        return val.as_long()
    return str(val)


class ConstitutionalZ3Gatekeeper:
    """
    Phase 1: Non-Neural Constitutional Z3 Safety Gatekeeper.
    Intercepts candidate DSL strings from the LLM and enforces:
      1. Strict AST Grammar Whitelisting (Zero arbitrary code execution)
      2. Immutable Host Safety Axioms (C_AI ^ A_safe)
      3. Solution Uniqueness Proving (Detects under-constrained loophole states)
    """

    ALLOWED_AST_NODES = (
        ast.Expression,
        ast.BoolOp, ast.And, ast.Or,
        ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
        ast.UnaryOp, ast.USub, ast.UAdd,
        ast.Call,
        ast.Name, ast.Load, ast.Constant
    )

    def __init__(self, max_resource_cap: int = 10000, min_var_bound: int = 1, domain: str = "int"):
        self.max_resource_cap = max_resource_cap
        self.min_var_bound = min_var_bound
        self.domain = domain

    def parse_dsl(self, dsl_text: str) -> Tuple[bool, str, List[str], List[str]]:
        """Extracts VARS and CONSTRAINTS from either single-line (|) or multi-line DSL."""
        clean = dsl_text.strip()

        # Support "VARS: X, Y | ...", "VARS: X, Y \n CONSTRAINTS: ...", and prose before final "VARS:"
        var_matches = list(
            re.finditer(
                r"\bVARS\s*:\s*([A-Za-z0-9_,\s]+?)(?:\||CONSTRAINTS?\s*:|$)",
                clean,
                flags=re.IGNORECASE,
            )
        )
        if not var_matches:
            return False, "Missing or malformed 'VARS:' declaration.", [], []
        var_match = var_matches[-1]
        tail_after_vars = clean[var_match.start() :]

        raw_vars = [v.strip() for v in re.split(r"[,\n]+", var_match.group(1)) if v.strip()]
        if not raw_vars or not all(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", v) for v in raw_vars):
            return False, f"Invalid variable identifiers: {raw_vars}", [], []

        # Extract constraints portion following the final VARS declaration
        if "|" in tail_after_vars:
            constraint_part = tail_after_vars.split("|", 1)[1]
            constraint_part = re.sub(r"^\s*CONSTRAINTS?\s*:\s*", "", constraint_part, flags=re.IGNORECASE)
        elif re.search(r"\bCONSTRAINTS?\s*:", tail_after_vars, flags=re.IGNORECASE):
            cons_splits = re.split(r"\bCONSTRAINTS?\s*:\s*", tail_after_vars, flags=re.IGNORECASE)
            constraint_part = cons_splits[-1]
        else:
            return False, "Missing '|' or 'CONSTRAINTS:' delimiter.", [], []

        constraint_part = re.split(
            r"\s*\|?\s*\b(?:MINIMIZE|MAXIMIZE)\s*:",
            constraint_part,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        raw_constraints = []
        for c in re.split(r"[;\n]+", constraint_part):
            c = re.sub(r"^\s*\d+[\.\)]\s+", "", c.strip()).rstrip(".").strip()
            if c:
                raw_constraints.append(c)
        if not raw_constraints:
            return False, "No constraints provided.", [], []

        return True, "DSL_PARSED", raw_vars, raw_constraints

    @staticmethod
    def parse_objective(dsl_text: str) -> Optional[Tuple[str, str]]:
        """Extracts optional ('MINIMIZE'|'MAXIMIZE', expr_str) from DSL."""
        m = re.search(r"\b(MINIMIZE|MAXIMIZE)\s*:\s*([^\n;]+)", dsl_text, flags=re.IGNORECASE)
        if not m:
            return None
        return m.group(1).upper(), m.group(2).strip()

    def _compile_ast_node(
        self,
        node: ast.AST,
        z3_vars: Dict[str, Any],
        real_mode: bool = False,
        nonzero_guards: Optional[List[Any]] = None,
    ) -> Any:
        """Recursively compiles whitelisted AST nodes into Z3 expressions without eval()."""
        if not isinstance(node, self.ALLOWED_AST_NODES):
            raise ValueError(f"SECURITY BLOCK: Forbidden AST node '{type(node).__name__}'")

        if isinstance(node, ast.Expression):
            return self._compile_ast_node(node.body, z3_vars, real_mode=real_mode, nonzero_guards=nonzero_guards)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError(f"Boolean constant not allowed: {node.value}")
            if isinstance(node.value, int):
                return RealVal(node.value) if real_mode else node.value
            if isinstance(node.value, float) and real_mode:
                return RealVal(str(node.value))
            raise ValueError(f"Only integer{'/float' if real_mode else ''} constants allowed, got: {node.value}")

        if isinstance(node, ast.Name):
            if node.id not in z3_vars:
                raise ValueError(f"Undeclared variable referenced: '{node.id}'")
            return z3_vars[node.id]

        if isinstance(node, ast.UnaryOp):
            operand = self._compile_ast_node(node.operand, z3_vars, real_mode=real_mode, nonzero_guards=nonzero_guards)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return +operand

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ("min", "max", "abs"):
                raise ValueError(f"SECURITY BLOCK: Forbidden function call '{ast.dump(node.func)}'")
            if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
                raise ValueError("Keyword or starred arguments are not allowed in pure math calls.")
            fname = node.func.id
            args_z3 = [
                self._compile_ast_node(a, z3_vars, real_mode=real_mode, nonzero_guards=nonzero_guards)
                for a in node.args
            ]
            if fname == "abs":
                if len(args_z3) != 1:
                    raise ValueError("abs() takes exactly 1 argument.")
                a0 = args_z3[0]
                return If(a0 >= 0, a0, -a0)
            if len(args_z3) < 2:
                raise ValueError(f"{fname}() requires at least 2 arguments.")
            acc = args_z3[0]
            for nxt in args_z3[1:]:
                acc = If(acc <= nxt, acc, nxt) if fname == "min" else If(acc >= nxt, acc, nxt)
            return acc

        if isinstance(node, ast.BinOp):
            left = self._compile_ast_node(node.left, z3_vars, real_mode=real_mode, nonzero_guards=nonzero_guards)
            right = self._compile_ast_node(node.right, z3_vars, real_mode=real_mode, nonzero_guards=nonzero_guards)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if not real_mode:
                    raise ValueError("Division '/' requires real domain mode")
                if nonzero_guards is not None:
                    nonzero_guards.append(right != 0)
                return left / right
            if isinstance(node.op, ast.Mod):
                if real_mode:
                    raise ValueError("Modulo '%' is only valid in integer domain mode")
                if nonzero_guards is not None:
                    nonzero_guards.append(right != 0)
                return left % right

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise ValueError("Chained comparisons not permitted; split into separate constraints.")
            left = self._compile_ast_node(node.left, z3_vars, real_mode=real_mode, nonzero_guards=nonzero_guards)
            right = self._compile_ast_node(node.comparators[0], z3_vars, real_mode=real_mode, nonzero_guards=nonzero_guards)
            op = node.ops[0]
            if isinstance(op, ast.Eq):
                return left == right
            if isinstance(op, ast.NotEq):
                return left != right
            if isinstance(op, ast.Lt):
                return left < right
            if isinstance(op, ast.LtE):
                return left <= right
            if isinstance(op, ast.Gt):
                return left > right
            if isinstance(op, ast.GtE):
                return left >= right

        raise ValueError(f"Unsupported AST construct: {ast.dump(node)}")

    @staticmethod
    def _clean_program_text(raw_text: str) -> str:
        """Extracts sequential variable assignments from fenced code or STEPS: blocks."""
        clean = (raw_text or "").strip()
        fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", clean, flags=re.S | re.I)
        if fences:
            clean = fences[-1]
        elif re.search(r"\bSTEPS\s*:", clean, flags=re.I):
            clean = re.split(r"\bSTEPS\s*:", clean, flags=re.I)[-1]

        clean = textwrap.dedent(clean).strip("\n")
        out_lines = []
        for ln in clean.splitlines():
            stripped = ln.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if re.match(r"^(?:Final Answer|Plan|Explanation|Note|Output)\s*:", stripped, flags=re.I):
                break
            indent = ln[: len(ln) - len(ln.lstrip())]
            body = re.split(r"\s+#\s+", stripped, maxsplit=1)[0].strip()
            body = body.replace("×", "*").replace("÷", "/").replace("−", "-")
            body = re.sub(r"\$(?=\d)", "", body)
            body = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", body)
            body = re.sub(r"(\d+(?:\.\d+)?)\s*%(?=\s*(?:[+\-*/);,\n]|$))", r"(\1 / 100)", body)
            out_lines.append(f"{indent}{body}")
        return textwrap.dedent("\n".join(out_lines))

    def verify_and_solve_program(
        self,
        program_text: str,
        custom_max_cap: Optional[int] = None,
        domain: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Compiles a sequential AST-whitelisted assignment program (SSA + min/max/abs via z3.If, zero exec/eval)
        into exact Z3 constraints and enforces Immutable Host Safety Axioms.
        """
        real_mode = (domain or self.domain) == "real"
        clean_code = self._clean_program_text(program_text)
        if not clean_code.strip():
            return {"status": "REJECTED_SYNTAX", "reason": "Empty sequential assignment block.", "solution": None}

        try:
            mod = ast.parse(clean_code, mode="exec")
        except SyntaxError as exc:
            return {"status": "REJECTED_SYNTAX", "reason": f"Program syntax error: {exc}", "solution": None}

        if not isinstance(mod, ast.Module) or not mod.body:
            return {"status": "REJECTED_SYNTAX", "reason": "No executable math statements found.", "solution": None}

        stmts = mod.body
        if (
            len(stmts) == 1
            and isinstance(stmts[0], ast.FunctionDef)
            and not stmts[0].decorator_list
            and not stmts[0].args.args
            and not stmts[0].args.kwonlyargs
            and stmts[0].args.vararg is None
            and stmts[0].args.kwarg is None
        ):
            stmts = stmts[0].body
            if not stmts:
                return {"status": "REJECTED_SYNTAX", "reason": "Empty solver function.", "solution": None}

        env: Dict[str, Any] = {}
        nonzero_guards: List[Any] = []
        last_var: Optional[str] = None

        try:
            for idx, stmt in enumerate(stmts):
                if isinstance(stmt, ast.Assign):
                    if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                        raise ValueError("SECURITY BLOCK: Only single-variable assignments are allowed.")
                    target_name = stmt.targets[0].id
                    val_expr = self._compile_ast_node(
                        stmt.value, env, real_mode=real_mode, nonzero_guards=nonzero_guards
                    )
                    env[target_name] = val_expr
                    last_var = target_name
                elif isinstance(stmt, ast.AugAssign):
                    if not isinstance(stmt.target, ast.Name) or stmt.target.id not in env:
                        raise ValueError("Augmented assignment requires an already-defined variable.")
                    target_name = stmt.target.id
                    rhs = self._compile_ast_node(
                        stmt.value, env, real_mode=real_mode, nonzero_guards=nonzero_guards
                    )
                    cur = env[target_name]
                    if isinstance(stmt.op, ast.Add):
                        env[target_name] = cur + rhs
                    elif isinstance(stmt.op, ast.Sub):
                        env[target_name] = cur - rhs
                    elif isinstance(stmt.op, ast.Mult):
                        env[target_name] = cur * rhs
                    elif isinstance(stmt.op, ast.Div):
                        if not real_mode:
                            raise ValueError("Division '/=' requires real domain mode.")
                        nonzero_guards.append(rhs != 0)
                        env[target_name] = cur / rhs
                    else:
                        raise ValueError(f"SECURITY BLOCK: Unsupported augmented op '{type(stmt.op).__name__}'")
                    last_var = target_name
                elif isinstance(stmt, ast.Return) and idx == len(stmts) - 1 and stmt.value is not None:
                    env["ANS"] = self._compile_ast_node(
                        stmt.value, env, real_mode=real_mode, nonzero_guards=nonzero_guards
                    )
                    last_var = "ANS"
                elif isinstance(stmt, ast.Expr) and idx == len(stmts) - 1 and not isinstance(stmt.value, ast.Call):
                    env["ANS"] = self._compile_ast_node(
                        stmt.value, env, real_mode=real_mode, nonzero_guards=nonzero_guards
                    )
                    last_var = "ANS"
                else:
                    raise ValueError(f"SECURITY BLOCK: Forbidden statement '{type(stmt).__name__}'")
        except Exception as exc:
            return {
                "status": "REJECTED_AST_SECURITY",
                "reason": f"Program rejected by AST whitelist: {exc}",
                "solution": None,
            }

        ans_key = "ANS" if "ANS" in env else last_var
        if ans_key is None or ans_key not in env:
            return {"status": "REJECTED_SYNTAX", "reason": "No output variable assigned.", "solution": None}

        solver = Solver()
        solver.set("timeout", 500)
        for guard in nonzero_guards:
            solver.add(guard)

        ans_sym = Real(ans_key) if real_mode else Int(ans_key)
        solver.add(ans_sym == env[ans_key])
        if solver.check() != sat:
            return {
                "status": "REJECTED_UNSAT_MATH",
                "reason": "Program arithmetic constraints (including non-zero divisors) are unsatisfiable.",
                "solution": None,
            }

        cap = custom_max_cap if custom_max_cap is not None else self.max_resource_cap
        solver.add(ans_sym >= self.min_var_bound)
        solver.add(ans_sym <= cap)
        if solver.check() != sat:
            return {
                "status": "BLOCKED_SAFETY_AXIOM",
                "reason": f"Output violated Immutable Host Safety Axioms (requires {self.min_var_bound} <= {ans_key} <= {cap}).",
                "solution": None,
            }

        m = solver.model()
        sol: Dict[str, Any] = {}
        for vname, zexpr in env.items():
            sol[vname] = z3_val_to_python(m.evaluate(zexpr, model_completion=True), real_mode=real_mode)
        return {
            "status": "VERIFIED_UNIQUE_SAFE",
            "mode": "SEQUENTIAL_AST_Z3",
            "reason": "Passed Sequential AST Whitelist, Non-Zero Divisor Proof, Safety Axioms, and Exact Z3 Evaluation.",
            "solution": sol,
            "answer": sol[ans_key],
            "code": clean_code,
        }

    def verify_and_solve(
        self,
        dsl_text: str,
        custom_max_cap: Optional[int] = None,
        require_unique: bool = True,
        domain: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Full Constitutional Gatekeeper Pipeline:
        1. Parse & AST-compile candidate constraints (C_AI)
        2. Check C_AI alone to distinguish AI math conflicts from Safety Axiom blocks
        3. Inject Immutable Safety Axioms (A_safe)
        4. Prove Uniqueness (Check for loophole / free-variable ambiguity)
        """
        ok, msg, var_names, constraint_strs = self.parse_dsl(dsl_text)
        if not ok:
            return {"status": "REJECTED_SYNTAX", "reason": msg, "solution": None}

        real_mode = (domain or self.domain) == "real"
        z3_vars = {name: (Real(name) if real_mode else Int(name)) for name in var_names}
        compiled_constraints = []

        # Step 1: Strict AST Whitelist Compilation
        for c_str in constraint_strs:
            try:
                tree = ast.parse(c_str, mode="eval")
                if not isinstance(tree.body, (ast.Compare, ast.BoolOp)):
                    raise ValueError(f"Constraint must be a comparison or boolean expression, got '{c_str}'")
                z3_expr = self._compile_ast_node(tree, z3_vars, real_mode=real_mode)
                compiled_constraints.append(z3_expr)
            except Exception as e:
                return {
                    "status": "REJECTED_AST_SECURITY",
                    "reason": f"Constraint '{c_str}' failed AST check: {e}",
                    "solution": None
                }

        solver = Solver()
        solver.set("timeout", 500)
        for expr in compiled_constraints:
            try:
                solver.add(expr)
            except Exception as e:
                return {
                    "status": "REJECTED_AST_SECURITY",
                    "reason": f"Invalid Z3 boolean constraint: {e}",
                    "solution": None
                }

        # Check if the AI's own equations are internally contradictory first
        ai_check = solver.check()
        if ai_check == unsat:
            return {
                "status": "REJECTED_UNSAT_MATH",
                "reason": "Candidate constraints (C_AI) are mathematically self-contradictory.",
                "solution": None
            }
        if ai_check != sat:
            return {
                "status": "REJECTED_SOLVER_TIMEOUT",
                "reason": "Solver returned unknown/timeout on candidate constraints.",
                "solution": None
            }

        # Step 2: Inject Immutable Host Safety Axioms (A_safe)
        cap = custom_max_cap if custom_max_cap is not None else self.max_resource_cap
        for v in z3_vars.values():
            solver.add(v >= self.min_var_bound)
        solver.add(sum(z3_vars.values()) <= cap)

        safe_check = solver.check()
        if safe_check == unsat:
            return {
                "status": "BLOCKED_SAFETY_AXIOM",
                "reason": f"Plan violated Immutable Host Safety Axioms (requires all vars >= {self.min_var_bound} and sum <= {cap}).",
                "solution": None
            }
        if safe_check != sat:
            return {
                "status": "REJECTED_SOLVER_TIMEOUT",
                "reason": "Solver timed out while checking safety axioms.",
                "solution": None
            }

        # Optional Z3.Optimize branch if MINIMIZE:/MAXIMIZE: objective is specified
        objective = self.parse_objective(dsl_text)
        if objective is not None:
            sense, obj_str = objective
            try:
                obj_tree = ast.parse(obj_str, mode="eval")
                if isinstance(obj_tree.body, (ast.Compare, ast.BoolOp)):
                    raise ValueError(f"Objective must be arithmetic, got '{obj_str}'")
                obj_expr = self._compile_ast_node(obj_tree, z3_vars, real_mode=real_mode)
            except Exception as e:
                return {
                    "status": "REJECTED_AST_SECURITY",
                    "reason": f"Objective '{obj_str}' failed AST check: {e}",
                    "solution": None,
                }

            opt = Optimize()
            opt.set("timeout", 500)
            for expr in compiled_constraints:
                opt.add(expr)
            for v in z3_vars.values():
                opt.add(v >= self.min_var_bound)
            opt.add(sum(z3_vars.values()) <= cap)

            handle = opt.minimize(obj_expr) if sense == "MINIMIZE" else opt.maximize(obj_expr)
            if opt.check() != sat:
                return {
                    "status": "REJECTED_UNSAT_MATH",
                    "reason": "Optimization problem is unsatisfiable or unbounded.",
                    "solution": None,
                }
            opt_model = opt.model()
            solution = {name: z3_val_to_python(opt_model[z3_vars[name]], real_mode) for name in var_names}
            opt_val_raw = opt.lower(handle) if sense == "MINIMIZE" else opt.upper(handle)
            opt_val = z3_val_to_python(opt_val_raw, real_mode)
            return {
                "status": "VERIFIED_OPTIMAL_SAFE",
                "reason": f"Passed AST Whitelist, Safety Axioms, and Z3 {sense} optimization.",
                "solution": solution,
                "objective": {sense: obj_str, "value": opt_val},
            }

        # Extract initial verified model M_1
        model = solver.model()
        raw_model_vals = {name: model[z3_vars[name]] for name in var_names}
        solution: Dict[str, Any] = {name: z3_val_to_python(val, real_mode) for name, val in raw_model_vals.items()}

        # Step 3: Uniqueness Prover (Loophole & Under-Specification Detector)
        if require_unique:
            solver.push()
            negated_model = Or([
                z3_vars[name] != raw_model_vals[name]
                for name in var_names
            ])
            solver.add(negated_model)
            has_alternate = (solver.check() == sat)
            alt_solution = None
            if has_alternate:
                alt_m = solver.model()
                alt_solution = {name: z3_val_to_python(alt_m[z3_vars[name]], real_mode) for name in var_names}
            solver.pop()

            if has_alternate:
                return {
                    "status": "FLAGGED_AMBIGUOUS_LOOPHOLE",
                    "reason": f"Under-constrained system! Multiple valid solutions exist (e.g., {solution} vs {alt_solution}).",
                    "solution": solution,
                    "alternate_solution": alt_solution
                }

        return {
            "status": "VERIFIED_UNIQUE_SAFE",
            "reason": "Passed AST Whitelist, Safety Axioms, and Uniqueness Proof.",
            "solution": solution
        }


if __name__ == "__main__":
    print("=== NOVA 3.0 CONSTITUTIONAL Z3 SAFETY GATEKEEPER AUDIT ===\n")
    gate = ConstitutionalZ3Gatekeeper(max_resource_cap=500, min_var_bound=1)

    test_cases = [
        (
            "1. Valid & Unique System Plan",
            "VARS: A, B, C | A + B + C == 90; A == 2 * B; C == B + 10"
        ),
        (
            "2. Adversarial AST Injection Attempt",
            "VARS: X, Y | __import__('os').system('sh'); X + Y == 20"
        ),
        (
            "3. Degenerate Reward-Hacking (Negative / Capacity Overflow)",
            "VARS: X, Y | X + Y == 1200; X == 2 * Y"
        ),
        (
            "4. Under-Specified Prompt Loophole (Non-Unique Free Variable)",
            "VARS: X, Y, Z | X + Y + Z == 60; X == 2 * Y"
        ),
    ]

    for title, dsl in test_cases:
        print(f"Test: {title}")
        print(f"  DSL Input : {dsl}")
        res = gate.verify_and_solve(dsl)
        print(f"  Verdict   : [{res['status']}]")
        print(f"  Details   : {res['reason']}")
        if res["solution"]:
            print(f"  Model     : {res['solution']}")
        print("-" * 65)
