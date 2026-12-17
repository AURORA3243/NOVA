import unittest
from unittest.mock import patch

import torch

import nova_dsl_pipeline as ndp
from nova_autonomous_evolution import Z3GraphOfThoughtsEngine, run_sleep_phase_consolidation
from nova_cli import UnifiedNovaCLI
from nova_gatekeeper import ConstitutionalZ3Gatekeeper
from nova_gsm8k_eval import verify_gsm8k_dsl
from nova_semantic_verifier import DomainScopedZ3Verifier
from nova_micro_llm import (
    MicroNovaConfig,
    MicroNovaLLM,
    MicroTokenizer,
    solve_micro_dsl_with_z3,
    verify_kv_cache_parity,
)


class ConstitutionalGatekeeperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = ConstitutionalZ3Gatekeeper(max_resource_cap=500, min_var_bound=1)

    def test_valid_unique_plan_passes(self) -> None:
        res = self.gate.verify_and_solve("VARS: A, B, C | A + B + C == 90; A == 2 * B; C == B + 10")
        self.assertEqual(res["status"], "VERIFIED_UNIQUE_SAFE")
        self.assertEqual(res["solution"], {"A": 40, "B": 20, "C": 30})

    def test_ast_injection_blocked_without_eval(self) -> None:
        res = self.gate.verify_and_solve("VARS: X, Y | __import__('os').system('sh'); X + Y == 20")
        self.assertEqual(res["status"], "REJECTED_AST_SECURITY")
        self.assertIsNone(res["solution"])

        res_bare = self.gate.verify_and_solve("VARS: X | 1")
        self.assertEqual(res_bare["status"], "REJECTED_AST_SECURITY")
        self.assertIsNone(res_bare["solution"])

    def test_safety_axiom_blocks_overflow(self) -> None:
        res = self.gate.verify_and_solve("VARS: X, Y | X + Y == 1200; X == 2 * Y")
        self.assertEqual(res["status"], "BLOCKED_SAFETY_AXIOM")
        self.assertIsNone(res["solution"])

    def test_underconstrained_loophole_flagged(self) -> None:
        res = self.gate.verify_and_solve("VARS: X, Y, Z | X + Y + Z == 60; X == 2 * Y")
        self.assertEqual(res["status"], "FLAGGED_AMBIGUOUS_LOOPHOLE")
        self.assertIsNotNone(res["alternate_solution"])


class GraphOfThoughtsBacktrackingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.got = Z3GraphOfThoughtsEngine()

    def test_recovers_multiplier_inversion_without_prompt_total_heuristic(self) -> None:
        # Non-grand-total problem with distractor number 999 > any variable sum
        prompt = (
            "In rack 999, three positive nodes A, B, and C (A > 0, B > 0, C > 0): "
            "B handles one-third as many requests as A, while B handles 18 fewer requests than C. "
            "Altogether they handle 108 requests. Determine A, B, and C."
        )
        # Model inverted A and B: wrote B == 3 * A instead of A == 3 * B -> UNSAT
        bad_dsl = "VARS: A, B, C\nCONSTRAINTS: A > 0; B > 0; C > 0; A + B + C == 108; B == 3 * A; C == B + 18"
        res = self.got.solve_with_dag_backtracking(prompt, bad_dsl)
        self.assertEqual(res["status"], "VERIFIED")
        self.assertEqual(res["solution"], {"A": 54, "B": 18, "C": 36})
        self.assertGreater(res["depth"], 0)

    def test_recovers_non_grand_total_pairwise_system(self) -> None:
        prompt = (
            "Consider three positive integers X, Y, and Z (X > 0, Y > 0, Z > 0). "
            "The sum of X and Y is 30 (X + Y == 30), Y is 6 greater than X (Y - X == 6), "
            "and Z is twice X (Z == 2 * X). Find X, Y, and Z."
        )
        # Inverted multiplier Z == 2 * X written as X == 2 * Z -> UNSAT/polarity mismatch
        bad_dsl = "VARS: X, Y, Z\nCONSTRAINTS: X > 0; Y > 0; Z > 0; X + Y == 30; Y - X == 6; X == 2 * Z"
        res = self.got.solve_with_dag_backtracking(prompt, bad_dsl)
        self.assertEqual(res["status"], "VERIFIED")
        self.assertEqual(res["solution"], {"X": 12, "Y": 18, "Z": 24})

    def test_recovers_bitshift_syntax_corruption(self) -> None:
        prompt = "Two positive pools X and Y hold 60 GB combined. Pool X holds twice as much as Pool Y. Find X and Y."
        bad_dsl = "VARS: X, Y\nCONSTRAINTS: X >> 0; Y > 0; X + Y == 60; X == 2 * Y"
        res = self.got.solve_with_dag_backtracking(prompt, bad_dsl)
        self.assertEqual(res["status"], "VERIFIED")
        self.assertEqual(res["solution"], {"X": 40, "Y": 20})

    def test_hallucinated_constant_blocked_by_semantic_verifier(self) -> None:
        verifier = DomainScopedZ3Verifier()
        prompt = (
            "During a 24-hour benchmark across 3 data centers, three positive workers M, N, and K "
            "(M > 0, N > 0, K > 0) completed 197 tickets altogether. N completed three times as many "
            "tickets as M, and K completed 13 fewer tickets than N. Find M, N, and K."
        )
        leaked_dsl = "VARS: M, N, K\nCONSTRAINTS: M > 0; N > 0; K > 0; M + N + K == 50; N == 3 * M; K == N - 13"
        res = verifier.verify(prompt, leaked_dsl, check_missing_nums=False)
        self.assertEqual(res["status"], "SEMANTIC_MISTRANSLATION_CAUGHT")
        self.assertIn("HALLUCINATED_CONSTANT", res["reason"])

        good_dsl = "VARS: M, N, K\nCONSTRAINTS: M > 0; N > 0; K > 0; M + N + K == 197; N == 3 * M; K == N - 13"
        res_ok = verifier.verify(prompt, good_dsl, check_missing_nums=False)
        self.assertEqual(res_ok["status"], "VERIFIED_SOUND_AND_UNIQUE")
        self.assertEqual(res_ok["solution"], {"M": 30, "N": 90, "K": 77})

    def test_sleep_consolidation_dry_run(self) -> None:
        res = run_sleep_phase_consolidation(max_samples=5, dry_run=True)
        self.assertIn("ok", res)

    def test_real_domain_and_division_in_gatekeeper_and_verifier(self) -> None:
        gk = ConstitutionalZ3Gatekeeper(max_resource_cap=10000, min_var_bound=0, domain="real")
        res = gk.verify_and_solve("VARS: P, ANS | P == 80 * (1 - 25 / 100); ANS == P + 6.5")
        self.assertEqual(res["status"], "VERIFIED_UNIQUE_SAFE")
        self.assertEqual(res["solution"], {"P": 60, "ANS": 66.5})

        # Nonlinear irrational root (AlgebraicNumRef) handled cleanly without as_fraction AttributeError
        irr = gk.verify_and_solve("VARS: X, Y | X * X == 20; Y == X + 1")
        self.assertEqual(irr["status"], "VERIFIED_UNIQUE_SAFE")
        self.assertAlmostEqual(irr["solution"]["X"], 4.472136, places=4)

    def test_sequential_ast_z3_program_and_security_blocks(self) -> None:
        gk = ConstitutionalZ3Gatekeeper(max_resource_cap=100_000, min_var_bound=0, domain="real")

        # 1. Valid sequential SSA reassignment + min/max/abs + exact Real arithmetic
        prog_ok = (
            "STEPS:\n"
            "total = 20\n"
            "total -= 5\n"
            "total -= 3\n"
            "jewelry = 5000 * (1 + 2.5%)\n"
            "gadgets = 8000 * (1 + 1.2%)\n"
            "best = max(jewelry - 5000, gadgets - 8000)\n"
            "ANS = total * 3 + best"
        )
        res = gk.verify_and_solve_program(prog_ok)
        self.assertEqual(res["status"], "VERIFIED_UNIQUE_SAFE")
        self.assertEqual(res["answer"], 161.0)

        # 2. Simultaneous min/max inside VARS/CONSTRAINTS works via z3.If
        dsl_mm = gk.verify_and_solve("VARS: A, B, ANS | A == 5000 * 0.025; B == 8000 * 0.012; ANS == max(A, B)")
        self.assertEqual(dsl_mm["status"], "VERIFIED_UNIQUE_SAFE")
        self.assertEqual(dsl_mm["solution"]["ANS"], 125)

        # 3. Division by zero blocked as UNSAT instead of Z3 total function loophole
        div_zero = gk.verify_and_solve_program("STEPS:\nA = 10\nB = 0\nANS = A / B")
        self.assertEqual(div_zero["status"], "REJECTED_UNSAT_MATH")

        # 4. Security blocks: loops, imports, arbitrary calls, safety bounds
        for bad in (
            "for i in range(10):\n    x = i",
            "import os\nx = 1",
            "x = __import__('os').system('id')",
            "x = open('/etc/passwd')",
        ):
            r_bad = gk.verify_and_solve_program(bad)
            self.assertEqual(r_bad["status"], "REJECTED_AST_SECURITY")

        cap_blk = gk.verify_and_solve_program("STEPS:\nANS = 500000")
        self.assertEqual(cap_blk["status"], "BLOCKED_SAFETY_AXIOM")

        # 5. Zero-arg def solve(): unwrapping + hybrid dispatch works safely
        from nova_pal_z3_eval import verify_hybrid_pal_or_dsl

        fn_ok = "```python\ndef solve():\n    r = 20 - 5 - 3\n    return r * 3\n```"
        st_fn, ans_fn, _, _ = verify_hybrid_pal_or_dsl(fn_ok, gk)
        self.assertEqual(st_fn, "VERIFIED_UNIQUE_SAFE")
        self.assertEqual(ans_fn, 36.0)

        fn_bad = verify_hybrid_pal_or_dsl("def solve(x):\n    return x + 1", gk)
        self.assertEqual(fn_bad[0], "REJECTED_AST_SECURITY")

        verifier = DomainScopedZ3Verifier()
        v_res = verifier.verify(
            "A jacket costs 80, discounted by 25 percent, plus 6.5 shipping.",
            "VARS: P, ANS\nCONSTRAINTS: P == 80 * (1 - 25 / 100); ANS == P + 6.5",
            domain="non_negative_real",
            check_missing_nums=False,
        )
        self.assertEqual(v_res["status"], "VERIFIED_SOUND_AND_UNIQUE")
        self.assertEqual(v_res["solution"], {"P": 60, "ANS": 66.5})

    def test_unified_cli_deterministic_paths(self) -> None:
        cli = UnifiedNovaCLI(load_llm=False)
        r_calc = cli.handle_input("16 * 3 + 4")
        self.assertTrue(r_calc["ok"])
        self.assertEqual(r_calc["value"], 52)

        r_stat = cli.handle_input("/status")
        self.assertTrue(r_stat["ok"])
        self.assertIn("ram_total_mb", r_stat["telemetry"])

        r_rep = cli.handle_input("/replay")
        self.assertTrue(r_rep["ok"])
        self.assertIn("verified_dsl_replay", r_rep["output"])

        r_opt = cli.handle_input("/opt VARS: X, Y | CONSTRAINTS: X + Y <= 100; X >= 10; Y >= 20; MAXIMIZE: 3 * X + 5 * Y")
        self.assertTrue(r_opt["ok"])
        self.assertEqual(r_opt["result"]["status"], "VERIFIED_OPTIMAL_SAFE")
        self.assertEqual(r_opt["result"]["solution"], {"X": 10, "Y": 90})
        self.assertEqual(r_opt["result"]["objective"]["value"], 480)

        # Unconfirmed file write via CLI is blocked by NovaPersonalAgent confirmation gate
        r_run_blocked = cli.handle_input("/run print(1)")
        self.assertFalse(r_run_blocked["ok"])
        self.assertTrue(r_run_blocked["result"]["blocked_by_policy"])

        # /solve auto-promotes fractional/percentage queries to Z3_REAL domain
        with patch.object(cli, "solve_dsl_problem", return_value={"status": "VERIFIED", "solution": {"P": 60}, "dsl": "P == 60"}) as mock_solve:
            r_frac = cli.handle_input("/solve A $80 jacket is discounted by 25%. Find P.")
            self.assertEqual(r_frac["route"], "Z3_REAL")
            mock_solve.assert_called_once_with("A $80 jacket is discounted by 25%. Find P.", use_real=True)

            r_int = cli.handle_input("/solve X and Y sum to 10.")
            self.assertEqual(r_int["route"], "Z3_INT")
            self.assertEqual(mock_solve.call_args.kwargs["use_real"], False)

        # Direct DSL & sequential PAL solving in --no-llm mode
        r_direct_dsl = cli.handle_input("/solve VARS: X, Y | X + Y == 10; X == Y + 2")
        self.assertTrue(r_direct_dsl["ok"])
        self.assertEqual(r_direct_dsl["result"]["solution"], {"X": 6, "Y": 4})

        r_direct_pal = cli.handle_input("/pal STEPS:\nP = 80 * (1 - 25/100)\nANS = max(P + 6, 50)")
        self.assertTrue(r_direct_pal["ok"])
        self.assertEqual(r_direct_pal["result"]["answer"], 66.0)

        # Strict Z3 == Prose consensus & conflict detection
        with patch.object(cli, "solve_dsl_problem", return_value={"status": "VERIFIED", "solution": {"ANS": 60}, "dsl": "P == 60"}):
            with patch.object(cli, "_solve_prose_number", return_value=60.0):
                r_agree = cli.solve_strict_consensus("Discounted price")
                self.assertTrue(r_agree["ok"])
                self.assertIn("CONSENSUS VERIFIED", r_agree["output"])
            with patch.object(cli, "_solve_prose_number", return_value=75.0):
                r_conflict = cli.solve_strict_consensus("Discounted price")
                self.assertFalse(r_conflict["ok"])
                self.assertIn("CONFLICT", r_conflict["output"])

    def test_external_legacy_backend_provider_routing_and_consensus(self) -> None:
        from nova_backends import ExternalModelBackend, parse_provider_spec

        self.assertEqual(parse_provider_spec("openai:gpt-3.5-turbo"), ("openai", "gpt-3.5-turbo"))
        self.assertEqual(parse_provider_spec("anthropic:claude-3-haiku-20240307"), ("anthropic", "claude-3-haiku-20240307"))
        self.assertEqual(parse_provider_spec("ollama:qwen2.5:0.5b"), ("ollama", "qwen2.5:0.5b"))

        # Mocked HTTP responses for OpenAI & Anthropic payloads + CLI --provider wrapping
        cli = UnifiedNovaCLI(load_llm=False, provider_spec="openai:gpt-3.5-turbo")
        cli.external_backend.api_key = "test-key"
        with patch.object(
            cli.external_backend,
            "_post_json",
            return_value={"choices": [{"message": {"content": "VARS: X, Y\nCONSTRAINTS: X > 0; Y > 0; X + Y == 60; X == 2 * Y"}}]},
        ):
            r_solve = cli.handle_input("/solve Positive X and Y sum to 60 and X is twice Y.")
            self.assertTrue(r_solve["ok"])
            self.assertEqual(r_solve["result"]["solution"], {"X": 40, "Y": 20})

        ant = ExternalModelBackend("anthropic:claude-3-haiku-20240307", api_key="test-key")
        with patch.object(ant, "_post_json", return_value={"content": [{"type": "text", "text": "#### 40"}]}) as mock_ant:
            out = ant.generate_messages([{"role": "system", "content": "Solve cleanly."}, {"role": "user", "content": "test"}])
            self.assertEqual(out, "#### 40")
            self.assertIn("messages", mock_ant.call_args.args[0])

    def test_passk_z3_majority_voting_and_cli_integration(self) -> None:
        from nova_passk_eval import select_z3_majority_answer

        gk = ConstitutionalZ3Gatekeeper(max_resource_cap=100_000_000, min_var_bound=0, domain="real")
        candidates = [
            "VARS: X, Y\nCONSTRAINTS: __import__('os').system('id')",  # Blocked AST
            "VARS: P, ANS\nCONSTRAINTS: P == 80 * 0.75; ANS == P + 6",  # Valid -> 66
            "VARS: X, ANS\nCONSTRAINTS: X > 0",  # Ambiguous -> rejected
            "VARS: P, ANS\nCONSTRAINTS: P == 90; ANS == P",  # Outlier valid -> 90
            "VARS: A, ANS\nCONSTRAINTS: A == 60; ANS == A + 6",  # Valid -> 66
            "VARS: P, ANS\nCONSTRAINTS: P == 80 * (1 - 25/100); ANS == P + 6",  # Valid -> 66
        ]
        res = select_z3_majority_answer(candidates, gk)
        self.assertTrue(res["ok"])
        self.assertEqual(res["answer"], 66.0)
        self.assertEqual(res["votes"], 3)
        self.assertEqual(res["valid_count"], 4)

        res_q4 = select_z3_majority_answer(candidates, gk, min_votes=4)
        self.assertFalse(res_q4["ok"])

        cli = UnifiedNovaCLI(load_llm=False, provider_spec="openai:gpt-3.5-turbo")
        cli.external_backend.api_key = "test-key"
        side_effects = [
            "VARS: X\nCONSTRAINTS: X > 0",  # greedy ambiguous
            "VARS: D, ANS\nCONSTRAINTS: D == 60; ANS == D + 6",  # 66
            "VARS: D, ANS\nCONSTRAINTS: D == 60; ANS == D + 6",  # 66
        ]
        with patch.object(cli.external_backend, "generate_messages", side_effect=side_effects):
            r_pk = cli.handle_input("/passk 3 A $80 jacket is discounted 25% plus $6.")
            self.assertTrue(r_pk["ok"])
            self.assertEqual(r_pk["route"], "PASSK_MAJORITY")
            self.assertIn("ANS=66", r_pk["output"])

    def test_gatekeeper_optimize_and_safety_bounds(self) -> None:
        gk = ConstitutionalZ3Gatekeeper(max_resource_cap=100, min_var_bound=5, domain="int")
        res = gk.verify_and_solve("VARS: X, Y | X + Y <= 80; X >= 10 | MAXIMIZE: 2 * X + 7 * Y")
        self.assertEqual(res["status"], "VERIFIED_OPTIMAL_SAFE")
        self.assertEqual(res["solution"], {"X": 10, "Y": 70})
        self.assertEqual(res["objective"]["value"], 510)

        bad_obj = gk.verify_and_solve("VARS: X, Y | X + Y <= 80 | MAXIMIZE: __import__('os').system('id')")
        self.assertEqual(bad_obj["status"], "REJECTED_AST_SECURITY")

    def test_gsm8k_multiline_latex_and_punctuation_repairs(self) -> None:
        gk = ConstitutionalZ3Gatekeeper(max_resource_cap=100_000_000, min_var_bound=0, domain="real")

        # 1. Trailing period & multiline VARS
        raw_1 = "Plan: total.\nVARS:\nD, MC, C, ANS\n\nConstraints:\nD == 3 * $68;\nMC == 2 * $80;\nC == 6 * $55;\nANS == D + MC + C.\n\nFinal Answer: 694"
        st1, ans1, _, _ = verify_gsm8k_dsl(raw_1, gk)
        self.assertEqual(st1, "VERIFIED_UNIQUE_SAFE")
        self.assertEqual(ans1, 694.0)

        # 2. Numbered singular Constraint: without VARS header
        raw_2 = "Constraint:\n1. A == 20 * 20/100;\n2. R == 20 - A;\n3. H == R - R * 25/100;\n4. ANS == H / 20 * 100;\nANS: 60"
        st2, ans2, _, _ = verify_gsm8k_dsl(raw_2, gk)
        self.assertEqual(st2, "VERIFIED_UNIQUE_SAFE")
        self.assertEqual(ans2, 60.0)

        # 3. LaTeX fractions & multiplication (including )(, )V, and 80,000 commas)
        raw_3 = r"VARS: V, ANS" + "\n" + r"CONSTRAINTS: V == 5 + \((\frac{1}{3}V + 2) \times \frac{1}{2}\); ANS == V"
        st3, ans3, _, _ = verify_gsm8k_dsl(raw_3, gk)
        self.assertEqual(st3, "VERIFIED_UNIQUE_SAFE")
        self.assertAlmostEqual(ans3, 7.2, places=3)

        # 4. Prose 'Constraints:' + 'ANS: Let's...' before final VARS:/CONSTRAINTS: block
        raw_4 = (
            "Plan:\nConstraints:\n1. Morning feed: Total = 15 cups.\n"
            "ANS: Let's compute.\nVARS: Total_Cups, ANS\nCONSTRAINTS: Total_Cups == 15 + 25; ANS == 60 - Total_Cups\nFinal Answer: 20"
        )
        st4, ans4, _, _ = verify_gsm8k_dsl(raw_4, gk)
        self.assertEqual(st4, "VERIFIED_UNIQUE_SAFE")
        self.assertEqual(ans4, 20.0)

        # 5. Unused declared variable stays flagged as ambiguous so Z3 retry can supply missing equations
        raw_5 = "VARS: W_orange, W_pineapple, W_final\nCONSTRAINTS: W_orange == 10 * (2/3); W_pineapple == 15 * (3/5); ANS == W_orange + W_pineapple - 1"
        st5, ans5, _, _ = verify_gsm8k_dsl(raw_5, gk)
        self.assertEqual(st5, "FLAGGED_AMBIGUOUS_LOOPHOLE")
        self.assertIsNone(ans5)

        # 6. LaTeX \text{ANS}, \[...\], \geq, thousands commas, and percentage literals
        raw_6 = r"VARS: \( x, \text{ANS} \)" + "\n" + r"CONSTRAINTS:" + "\n" + r"\[ x == 80,000 * 25% \]" + "\n" + r"\[ \text{ANS} = x \]"
        st6, ans6, _, _ = verify_gsm8k_dsl(raw_6, gk)
        self.assertEqual(st6, "VERIFIED_UNIQUE_SAFE")
        self.assertEqual(ans6, 20000.0)

        # 7. Constraint: before VARS: with explicit ANS: S binding
        raw_7 = "Constraint: S == 4 * 2\nVARS: S\nANS: S"
        st7, ans7, _, _ = verify_gsm8k_dsl(raw_7, gk)
        self.assertEqual(st7, "VERIFIED_UNIQUE_SAFE")
        self.assertEqual(ans7, 8.0)


class UnifiedPipelineEscalationTests(unittest.TestCase):
    def test_method_c_and_d_escalation_in_pipeline(self) -> None:
        prompt = "Two positive pools X and Y hold 60 GB combined. Pool X holds twice as much as Pool Y. Find X and Y."
        with patch.object(
            ndp.nova_main,
            "solve_with_live_model",
            return_value={
                "accepted": False,
                "attempts_used": 1,
                "unresolved_feedback": "UNSAT",
                "history": [{"raw_dsl": "VARS: X, Y\nCONSTRAINTS: X > 0; Y > 0; X + Y == 999"}],
                "result": {"status": "UNSAT", "normalized_dsl": "VARS: X, Y\nCONSTRAINTS: X > 0; Y > 0; X + Y == 999"},
            },
        ):
            out = ndp.run_nova_dsl_pipeline(
                prompt,
                runner=object(),
                use_got_backtrack=True,
                teacher_generate_fn=lambda p: "VARS: X, Y\nCONSTRAINTS: X > 0; Y > 0; X + Y == 60; X == 2 * Y",
                gatekeeper=ConstitutionalZ3Gatekeeper(max_resource_cap=1000, min_var_bound=1),
            )
        self.assertTrue(out["ok"])
        self.assertEqual(out["model"], {"X": 40, "Y": 20})
        self.assertTrue(out["repaired"])
        self.assertIn("Method_D_Teacher+GoT", out["method_used"])


class MicroNovaLLMTests(unittest.TestCase):
    def test_tokenizer_digit_split_and_ast_z3_solver(self) -> None:
        tok = MicroTokenizer()
        tok.build_vocab(["In rack 38, Pool X is twice Pool Y, sum 72 -> VARS: X, Y | X + Y == 72; X == 2 * Y\n"])
        ids = tok.encode("In rack 38, Pool X is twice Pool Y, sum 72 -> ")
        decoded = tok.decode(ids)
        self.assertIn("72", decoded)
        self.assertNotIn("<unk>", decoded)

        sol = solve_micro_dsl_with_z3("VARS: X, Y | X + Y == 72; X == 2 * Y")
        self.assertEqual(sol, {"X": 48, "Y": 24})
        self.assertIsNone(solve_micro_dsl_with_z3("VARS: X | __import__('os').system('id') == 0"))

    def test_2hop_kv_cache_parity_is_exact(self) -> None:
        torch.manual_seed(7)
        tok = MicroTokenizer()
        sample = "In rack 38, Pool X is twice Pool Y, sum 72 -> VARS: X, Y | X + Y == 72"
        tok.build_vocab([sample])
        cfg = MicroNovaConfig(vocab_size=64, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, intermediate_size=128)
        model = MicroNovaLLM(cfg, tokenizer=tok)
        max_diff = verify_kv_cache_parity(model, tok.encode(sample))
        self.assertLess(max_diff, 1e-4)

        # Also verify multi-step cached vs uncached generate() matches token-for-token
        prompt_ids = tok.encode("In rack 38, Pool X is twice Pool Y, sum 72 -> ")
        out_cached = model.generate(prompt_ids, max_new_tokens=10, use_cache=True)
        out_uncached = model.generate(prompt_ids, max_new_tokens=10, use_cache=False)
        self.assertEqual(out_cached, out_uncached)


if __name__ == "__main__":
    unittest.main(verbosity=2)
