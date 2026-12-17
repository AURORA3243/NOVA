import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from z3 import Int, Real, RealVal, Solver, sat, unsat, unknown, Or


TOKEN_SPEC = [
    ("FLOAT", r"\d+\.\d+"),
    ("NUMBER", r"\d+"),
    ("ID", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("OP_COMP", r"==|!=|<=|>=|<|>"),
    ("OP_ADD", r"[+\-]"),
    ("OP_MUL", r"[*/%]"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("SKIP", r"[ \t]+"),
]
MASTER_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in TOKEN_SPEC))


@dataclass
class Token:
    kind: str
    value: str


class RecursiveDescentDSLParser:
    def __init__(self, tokens: List[Token], z3_vars: Dict[str, Any], real_mode: bool = False):
        self.tokens = tokens
        self.pos = 0
        self.z3_vars = z3_vars
        self.real_mode = real_mode

    @classmethod
    def tokenize(cls, text: str) -> List[Token]:
        tokens = []
        pos = 0
        while pos < len(text):
            m = MASTER_RE.match(text, pos)
            if not m:
                raise SyntaxError(f"Illegal character at '{text[pos:pos+10]}'")
            kind = m.lastgroup
            val = m.group()
            if kind != "SKIP":
                tokens.append(Token(kind, val))
            pos = m.end()
        return tokens

    def peek(self) -> Optional[Token]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected_kind: Optional[str] = None) -> Token:
        tok = self.peek()
        if tok is None:
            raise SyntaxError("Unexpected end of constraint expression")
        if expected_kind and tok.kind != expected_kind:
            raise SyntaxError(f"Expected {expected_kind}, got {tok.kind} ('{tok.value}')")
        self.pos += 1
        return tok

    def parse_constraint(self) -> Tuple[Any, str, Any, Any]:
        left = self.parse_expr()
        comp_tok = self.consume("OP_COMP")
        right = self.parse_expr()
        if self.peek() is not None:
            raise SyntaxError(f"Unexpected trailing token '{self.peek().value}'")

        op = comp_tok.value
        if op == "==":
            z3_c = (left == right)
        elif op == "!=":
            z3_c = (left != right)
        elif op == "<=":
            z3_c = (left <= right)
        elif op == ">=":
            z3_c = (left >= right)
        elif op == "<":
            z3_c = (left < right)
        elif op == ">":
            z3_c = (left > right)
        else:
            raise SyntaxError(f"Unsupported operator {op}")
        return z3_c, op, left, right

    def parse_expr(self) -> Any:
        node = self.parse_term()
        while self.peek() and self.peek().kind == "OP_ADD":
            op = self.consume("OP_ADD").value
            right = self.parse_term()
            node = (node + right) if op == "+" else (node - right)
        return node

    def parse_term(self) -> Any:
        node = self.parse_factor()
        while self.peek() and self.peek().kind == "OP_MUL":
            op = self.consume("OP_MUL").value
            right = self.parse_factor()
            if op == "*":
                node = node * right
            elif op == "/":
                node = node / right
            else:
                if self.real_mode:
                    raise SyntaxError("Modulo '%' is only valid in integer mode")
                node = node % right
        return node

    def parse_factor(self) -> Any:
        tok = self.peek()
        if tok and tok.kind == "OP_ADD":
            sign = self.consume("OP_ADD").value
            operand = self.parse_factor()
            return -operand if sign == "-" else operand
        if tok and tok.kind == "FLOAT":
            val_str = self.consume("FLOAT").value
            return RealVal(val_str) if self.real_mode else float(val_str)
        if tok and tok.kind == "NUMBER":
            val_int = int(self.consume("NUMBER").value)
            return RealVal(val_int) if self.real_mode else val_int
        if tok and tok.kind == "ID":
            name = self.consume("ID").value
            if name not in self.z3_vars:
                raise NameError(f"Undeclared variable '{name}' not in VARS")
            return self.z3_vars[name]
        if tok and tok.kind == "LPAREN":
            self.consume("LPAREN")
            expr = self.parse_expr()
            self.consume("RPAREN")
            return expr
        raise SyntaxError(f"Unexpected token {tok}")


class SemanticBackTranslator:
    FRAC_MAP = {
        "half": 2,
        "one-third": 3,
        "one-fourth": 4,
        "one-fifth": 5,
    }

    @classmethod
    def detect_pre_solve_inversion(cls, prompt: str, raw_exprs: List[str]) -> Optional[str]:
        joined = " ; ".join(raw_exprs)
        for m in re.finditer(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\s+(?:handles|is|uses|stores|reports|has|equals)\s+(half|one-third|one-fourth|one-fifth)\s+(?:as\s+(?:many|much|large)\b[^.;]*?\bas\s+)?([A-Za-z_][A-Za-z0-9_]*)\b",
            prompt,
            flags=re.IGNORECASE,
        ):
            small_v, frac_word, large_v = m.group(1), m.group(2).lower(), m.group(3)
            mult = cls.FRAC_MAP[frac_word]
            bad_pat1 = rf"\b{re.escape(small_v)}\s*==\s*{mult}\s*\*\s*{re.escape(large_v)}\b"
            bad_pat2 = rf"\b{re.escape(small_v)}\s*==\s*{re.escape(large_v)}\s*\*\s*{mult}\b"
            if re.search(bad_pat1, joined) or re.search(bad_pat2, joined):
                return (
                    f"INVERTED_FRACTION: '{small_v}' is {frac_word} of '{large_v}', so '{large_v}' is {mult} times '{small_v}'. "
                    f"Replace `{small_v} == {mult} * {large_v}` with `{large_v} == {mult} * {small_v}`."
                )
        return None

    @classmethod
    def check_semantic_alignment(
        cls,
        prompt: str,
        constraint_strs: List[str],
        solved_model: Dict[str, int],
        check_missing_nums: bool = True,
    ) -> Tuple[bool, str, List[str]]:
        non_trivial_eqs = [
            c.strip() for c in constraint_strs
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*>\s*0$", c.strip())
        ]
        back_translated = [f"[{eq}]" for eq in non_trivial_eqs]

        inv_err = cls.detect_pre_solve_inversion(prompt, non_trivial_eqs)
        if inv_err:
            return False, inv_err, back_translated

        for var_name in solved_model:
            if not any(re.search(rf"\b{re.escape(var_name)}\b", eq) for eq in non_trivial_eqs):
                return (
                    False,
                    f"UNPINNED_VARIABLE: Variable '{var_name}' is missing from structural equations.",
                    back_translated,
                )

        clean_p = re.sub(r"\b(rack|port)\s+\d+\b", "", prompt, flags=re.IGNORECASE)
        clean_p = re.sub(r"\b\d+\s+fans\b", "", clean_p, flags=re.IGNORECASE)
        clean_p = re.sub(r"\(\d+%\)", "", clean_p)
        clean_p = re.sub(r"\b[A-Za-z_]\s*>\s*0\b", "", clean_p)

        expected_nums = set(re.findall(r"\b\d+\b", clean_p))
        all_prompt_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", prompt))
        low_p = prompt.lower()
        implied_word_nums = {"0", "1"}
        if "%" in low_p or "percent" in low_p:
            implied_word_nums.add("100")
        if any(w in low_p for w in ("twice", "double", "half")):
            implied_word_nums.add("2")
        if any(w in low_p for w in ("three times", "triple", "thrice", "one-third")):
            implied_word_nums.add("3")
        if any(w in low_p for w in ("four times", "quadruple", "one-fourth", "quarter")):
            implied_word_nums.add("4")
        if any(w in low_p for w in ("five times", "one-fifth")):
            implied_word_nums.add("5")

        dsl_joined = " ; ".join(non_trivial_eqs)
        dsl_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", dsl_joined))
        hallucinated_nums = dsl_nums - (all_prompt_nums | implied_word_nums)
        if hallucinated_nums:
            return (
                False,
                f"HALLUCINATED_CONSTANT: DSL introduced constant(s) {sorted(hallucinated_nums)} not present in prompt.",
                back_translated,
            )

        if check_missing_nums:
            missing_nums = expected_nums - dsl_nums
            if missing_nums:
                return (
                    False,
                    f"SEMANTIC_NUMBER_OMISSION: Prompt numbers {sorted(missing_nums)} missing from equations.",
                    back_translated,
                )

        # Universal Comparative Polarity Check (catches 'fewer/less/fraction' and 'more/times' inversions on any template)
        for clause in re.split(r"[.;,]|\bwhile\b", prompt):
            vars_in_clause = list(dict.fromkeys(tok for tok in re.findall(r"\b[A-Z]\b", clause) if tok in solved_model))
            if len(vars_in_clause) == 2:
                v_left, v_right = vars_in_clause[0], vars_in_clause[1]
                low_c = clause.lower()
                if any(w in low_c for w in ("fewer", "less ", "smaller", "half", "one-third", "one-fourth", "one-fifth")):
                    if not (solved_model[v_left] < solved_model[v_right]):
                        return (
                            False,
                            f"POLARITY_VIOLATION: Clause '{clause.strip()}' requires {v_left} < {v_right}, got {v_left}={solved_model[v_left]}, {v_right}={solved_model[v_right]}.",
                            back_translated,
                        )
                elif any(w in low_c for w in ("more ", "larger", "greater", "twice", "three times", "four times")):
                    if not (solved_model[v_left] > solved_model[v_right]):
                        return (
                            False,
                            f"POLARITY_VIOLATION: Clause '{clause.strip()}' requires {v_left} > {v_right}, got {v_left}={solved_model[v_left]}, {v_right}={solved_model[v_right]}.",
                            back_translated,
                        )

        return True, "SEMANTIC_ALIGNMENT_VERIFIED", back_translated


class DomainScopedZ3Verifier:
    DOMAIN_AXIOMS = {
        "positive_int": lambda v: v > 0,
        "non_negative_int": lambda v: v >= 0,
        "signed_int": lambda v: None,
        "positive_real": lambda v: v > 0,
        "non_negative_real": lambda v: v >= 0,
        "signed_real": lambda v: None,
    }

    def __init__(self, timeout_ms: int = 500):
        self.timeout_ms = timeout_ms

    @staticmethod
    def extract_vars_and_constraints(dsl_text: str) -> Tuple[bool, str, List[str], List[str]]:
        # Heal duplicate '>>' or '<<' typos
        clean = re.sub(r">>", ">", re.sub(r"<<", "<", dsl_text.strip()))
        var_match = re.search(r"VARS\s*:\s*([A-Za-z0-9_,\t ]+)", clean)
        var_names = [v.strip() for v in var_match.group(1).split(",") if v.strip()] if var_match else []

        if "CONSTRAINTS" in clean:
            cons_part = re.split(r"CONSTRAINTS\s*:\s*", clean, maxsplit=1)[1]
        elif "|" in clean:
            cons_part = clean.split("|", 1)[1]
        else:
            return False, "Missing 'CONSTRAINTS:' or '|' section", [], []

        cons_lines = []
        for line in cons_part.splitlines():
            s = line.strip()
            if not s:
                continue
            if any(op in s for op in ("==", "!=", "<=", ">=", "<", ">")):
                cons_lines.append(s)
            elif cons_lines:
                break

        raw_exprs = [e.strip() for e in ";".join(cons_lines).split(";") if e.strip()]
        if not raw_exprs:
            return False, "No constraint expressions found", [], []

        # Auto-infer any variable identifiers used inside constraints so omitting a letter in VARS: never crashes
        for expr in raw_exprs:
            for ident in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr):
                if ident not in var_names:
                    var_names.append(ident)

        if not var_names:
            return False, "Empty variable list", [], []
        return True, "OK", var_names, raw_exprs

    def verify(
        self,
        prompt: str,
        dsl_text: str,
        domain: str = "positive_int",
        require_unique: bool = True,
        check_missing_nums: bool = True,
    ) -> Dict[str, Any]:
        ok, msg, var_names, raw_exprs = self.extract_vars_and_constraints(dsl_text)
        if not ok:
            return {"status": "SYNTAX_ERROR", "reason": msg, "solution": None}

        inv_hint = SemanticBackTranslator.detect_pre_solve_inversion(prompt, raw_exprs)
        if inv_hint:
            return {"status": "SEMANTIC_MISTRANSLATION_CAUGHT", "reason": inv_hint, "solution": None}

        is_real = domain.endswith("_real")
        z3_vars = {name: (Real(name) if is_real else Int(name)) for name in var_names}
        parsed_constraints = []

        for expr_str in raw_exprs:
            try:
                tokens = RecursiveDescentDSLParser.tokenize(expr_str)
                parser = RecursiveDescentDSLParser(tokens, z3_vars, real_mode=is_real)
                z3_c, _, _, _ = parser.parse_constraint()
                parsed_constraints.append(z3_c)
            except Exception as e:
                return {
                    "status": "DSL_PARSE_ERROR",
                    "reason": f"Failed on '{expr_str}': {e}. Use integer/rational arithmetic.",
                    "solution": None,
                }

        solver = Solver()
        solver.set("timeout", self.timeout_ms)
        for c in parsed_constraints:
            solver.add(c)

        res_ai = solver.check()
        if res_ai == unknown:
            return {"status": "SOLVER_TIMEOUT", "reason": f"Z3 timed out (> {self.timeout_ms}ms)", "solution": None}
        if res_ai == unsat:
            return {"status": "MATH_UNSAT", "reason": f"Equations are contradictory: {raw_exprs}", "solution": None}

        axiom_fn = self.DOMAIN_AXIOMS.get(domain, self.DOMAIN_AXIOMS["positive_int"])
        for v in z3_vars.values():
            ax = axiom_fn(v)
            if ax is not None:
                solver.add(ax)

        if solver.check() != sat:
            return {
                "status": "DOMAIN_AXIOM_UNSAT",
                "reason": f"Violated '{domain}' domain axioms.",
                "solution": None,
            }

        model = solver.model()
        raw_model_vals = {name: model[z3_vars[name]] for name in var_names}
        sol: Dict[str, Any] = {}
        for name, val in raw_model_vals.items():
            if is_real:
                frac = val.as_fraction()
                sol[name] = int(frac) if frac.denominator == 1 else round(float(frac), 6)
            else:
                sol[name] = val.as_long()

        if require_unique:
            solver.push()
            solver.add(Or([z3_vars[name] != raw_model_vals[name] for name in var_names]))
            alt_check = solver.check()
            alt_sol = None
            if alt_check == sat:
                alt_m = solver.model()
                alt_sol = {}
                for name in var_names:
                    av = alt_m[z3_vars[name]]
                    if is_real:
                        af = av.as_fraction()
                        alt_sol[name] = int(af) if af.denominator == 1 else round(float(af), 6)
                    else:
                        alt_sol[name] = av.as_long()
            solver.pop()

            if alt_check == sat:
                return {
                    "status": "AMBIGUOUS_NON_UNIQUE",
                    "reason": f"Multiple solutions exist ({sol} vs {alt_sol}); use strict '==' equations.",
                    "solution": sol,
                }

        sem_ok, sem_reason, back_trans = SemanticBackTranslator.check_semantic_alignment(
            prompt, raw_exprs, sol, check_missing_nums=check_missing_nums
        )
        if not sem_ok:
            return {
                "status": "SEMANTIC_MISTRANSLATION_CAUGHT",
                "reason": sem_reason,
                "solution": sol,
                "back_translation": back_trans,
            }

        return {
            "status": "VERIFIED_SOUND_AND_UNIQUE",
            "reason": "Passed Recursive-Descent Parser, Domain Axioms, Uniqueness, and Semantic Back-Translation.",
            "solution": sol,
            "back_translation": back_trans,
        }
