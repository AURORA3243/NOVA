import ast
import re
from typing import Dict, List, Tuple, Any, Optional
from z3 import Int, Real, RealVal, Solver, sat, unsat, Or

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
        ast.Name, ast.Load, ast.Constant
    )

    def __init__(self, max_resource_cap: int = 10000, min_var_bound: int = 1, domain: str = "int"):
        self.max_resource_cap = max_resource_cap
        self.min_var_bound = min_var_bound
        self.domain = domain

    def parse_dsl(self, dsl_text: str) -> Tuple[bool, str, List[str], List[str]]:
        """Extracts VARS and CONSTRAINTS from either single-line (|) or multi-line DSL."""
        clean = dsl_text.strip()
        
        # Support both "VARS: X, Y | X + Y == 10" and "VARS: X, Y \n CONSTRAINTS: X + Y == 10"
        var_match = re.search(r"VARS\s*:\s*([A-Za-z0-9_,\s]+?)(?:\||CONSTRAINTS\s*:|\n|$)", clean)
        if not var_match:
            return False, "Missing or malformed 'VARS:' declaration.", [], []

        raw_vars = [v.strip() for v in var_match.group(1).split(",") if v.strip()]
        if not raw_vars or not all(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", v) for v in raw_vars):
            return False, f"Invalid variable identifiers: {raw_vars}", [], []

        # Extract constraints portion
        if "|" in clean:
            constraint_part = clean.split("|", 1)[1]
            constraint_part = re.sub(r"^\s*CONSTRAINTS\s*:\s*", "", constraint_part)
        elif "CONSTRAINTS" in clean:
            constraint_part = re.split(r"CONSTRAINTS\s*:\s*", clean, maxsplit=1)[1]
        else:
            return False, "Missing '|' or 'CONSTRAINTS:' delimiter.", [], []

        raw_constraints = [c.strip() for c in re.split(r"[;\n]", constraint_part) if c.strip()]
        if not raw_constraints:
            return False, "No constraints provided.", [], []

        return True, "DSL_PARSED", raw_vars, raw_constraints

    def _compile_ast_node(self, node: ast.AST, z3_vars: Dict[str, Any], real_mode: bool = False) -> Any:
        """Recursively compiles whitelisted AST nodes into Z3 expressions without eval()."""
        if not isinstance(node, self.ALLOWED_AST_NODES):
            raise ValueError(f"SECURITY BLOCK: Forbidden AST node '{type(node).__name__}'")

        if isinstance(node, ast.Expression):
            return self._compile_ast_node(node.body, z3_vars, real_mode=real_mode)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError(f"Boolean constant not allowed: {node.value}")
            if isinstance(node.value, int):
                return node.value
            if isinstance(node.value, float) and real_mode:
                return RealVal(str(node.value))
            raise ValueError(f"Only integer{'/float' if real_mode else ''} constants allowed, got: {node.value}")

        if isinstance(node, ast.Name):
            if node.id not in z3_vars:
                raise ValueError(f"Undeclared variable referenced: '{node.id}'")
            return z3_vars[node.id]

        if isinstance(node, ast.UnaryOp):
            operand = self._compile_ast_node(node.operand, z3_vars, real_mode=real_mode)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return +operand

        if isinstance(node, ast.BinOp):
            left = self._compile_ast_node(node.left, z3_vars, real_mode=real_mode)
            right = self._compile_ast_node(node.right, z3_vars, real_mode=real_mode)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if not real_mode:
                    raise ValueError("Division '/' requires real domain mode")
                return left / right
            if isinstance(node.op, ast.Mod):
                if real_mode:
                    raise ValueError("Modulo '%' is only valid in integer domain mode")
                return left % right

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise ValueError("Chained comparisons not permitted; split into separate constraints.")
            left = self._compile_ast_node(node.left, z3_vars, real_mode=real_mode)
            right = self._compile_ast_node(node.comparators[0], z3_vars, real_mode=real_mode)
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
        if solver.check() == unsat:
            return {
                "status": "REJECTED_UNSAT_MATH",
                "reason": "Candidate constraints (C_AI) are mathematically self-contradictory.",
                "solution": None
            }

        # Step 2: Inject Immutable Host Safety Axioms (A_safe)
        cap = custom_max_cap if custom_max_cap is not None else self.max_resource_cap
        for v in z3_vars.values():
            solver.add(v >= self.min_var_bound)
        solver.add(sum(z3_vars.values()) <= cap)

        if solver.check() == unsat:
            return {
                "status": "BLOCKED_SAFETY_AXIOM",
                "reason": f"Plan violated Immutable Host Safety Axioms (requires all vars >= {self.min_var_bound} and sum <= {cap}).",
                "solution": None
            }

        # Extract initial verified model M_1
        model = solver.model()
        solution: Dict[str, Any] = {}
        for name in var_names:
            val = model[z3_vars[name]]
            if real_mode:
                frac = val.as_fraction()
                solution[name] = int(frac) if frac.denominator == 1 else round(float(frac), 6)
            else:
                solution[name] = val.as_long()

        # Step 3: Uniqueness Prover (Loophole & Under-Specification Detector)
        if require_unique:
            solver.push()
            negated_model = Or([
                z3_vars[name] != (RealVal(str(val)) if real_mode else val)
                for name, val in solution.items()
            ])
            solver.add(negated_model)
            has_alternate = (solver.check() == sat)
            alt_solution = None
            if has_alternate:
                alt_m = solver.model()
                alt_solution = {}
                for name in var_names:
                    av = alt_m[z3_vars[name]]
                    if real_mode:
                        af = av.as_fraction()
                        alt_solution[name] = int(af) if af.denominator == 1 else round(float(af), 6)
                    else:
                        alt_solution[name] = av.as_long()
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
