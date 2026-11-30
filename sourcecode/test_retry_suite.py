import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class PipelineResult:
    ok: bool
    status: str
    dsl: str
    attempts: int
    repaired: bool
    feedback_history: List[Optional[str]]


def run_with_retry(
    prompt: str,
    generate: Callable[[str, Optional[str]], str],
    verify: Callable[[str], Tuple[str, str]],
    max_attempts: int = 3,
) -> PipelineResult:
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    feedback: Optional[str] = None
    feedback_history: List[Optional[str]] = []
    dsl = ""

    for attempt in range(1, max_attempts + 1):
        feedback_history.append(feedback)
        dsl = generate(prompt, feedback)
        status, detail = verify(dsl)
        if status == "VERIFIED_UNIQUE":
            return PipelineResult(
                ok=True,
                status=status,
                dsl=dsl,
                attempts=attempt,
                repaired=(attempt > 1),
                feedback_history=feedback_history,
            )
        feedback = f"{status}: {detail}" if detail else status

    return PipelineResult(
        ok=False,
        status="BLOCKED_BY_VERIFIER",
        dsl=dsl,
        attempts=max_attempts,
        repaired=True,
        feedback_history=feedback_history,
    )


def commit_if_verified(result: PipelineResult, action: Callable[[], object]):
    return action() if result.ok else "BLOCKED"


class ScriptedGen:
    def __init__(self, drafts: List[str]) -> None:
        self.drafts = list(drafts)
        self.feedbacks: List[Optional[str]] = []

    def __call__(self, prompt: str, feedback: Optional[str]) -> str:
        if not self.drafts:
            raise AssertionError("ScriptedGen ran out of scripted drafts")
        self.feedbacks.append(feedback)
        return self.drafts.pop(0)


STATUS: Dict[str, Tuple[str, str]] = {
    "bad_syntax": ("PARSE_ERROR", "unexpected token"),
    "unsat": ("UNSAT", "x + y == 30 and x + y == 40"),
    "loose": ("VERIFIED_NON_UNIQUE", "x > 1"),
    "good": ("VERIFIED_UNIQUE", ""),
    "inverted_but_sat": ("VERIFIED_UNIQUE", ""),
}


def stub_verify(dsl: str) -> Tuple[str, str]:
    return STATUS[dsl]


class RetrySuite(unittest.TestCase):
    def test_first_draft_ok_is_not_marked_repaired(self) -> None:
        r = run_with_retry("p", ScriptedGen(["good"]), stub_verify, max_attempts=3)
        self.assertTrue(r.ok)
        self.assertFalse(r.repaired)
        self.assertEqual(r.attempts, 1)

    def test_retry_receives_z3_feedback_and_is_marked_repaired(self) -> None:
        gen = ScriptedGen(["unsat", "good"])
        r = run_with_retry("p", gen, stub_verify, max_attempts=3)
        self.assertTrue(r.ok)
        self.assertTrue(r.repaired)
        self.assertEqual(r.attempts, 2)
        self.assertIsNone(gen.feedbacks[0])
        self.assertIsNotNone(gen.feedbacks[1])
        self.assertIn("UNSAT", gen.feedbacks[1] or "")

    def test_attempt_cap_is_enforced(self) -> None:
        gen = ScriptedGen(["unsat", "bad_syntax", "loose", "good"])
        r = run_with_retry("p", gen, stub_verify, max_attempts=3)
        self.assertFalse(r.ok)
        self.assertEqual(r.attempts, 3)
        self.assertEqual(len(gen.drafts), 1)

    def test_blocked_result_never_commits_side_effects(self) -> None:
        r = run_with_retry("p", ScriptedGen(["unsat", "unsat", "unsat"]), stub_verify, max_attempts=3)
        calls: List[str] = []
        out = commit_if_verified(r, lambda: calls.append("wrote file"))
        self.assertEqual(out, "BLOCKED")
        self.assertEqual(calls, [])

    def test_known_limit_inversion_passes_the_gate(self) -> None:
        r = run_with_retry("x is twice y", ScriptedGen(["inverted_but_sat"]), stub_verify, max_attempts=3)
        self.assertTrue(r.ok)
        self.assertFalse(r.repaired)


if __name__ == "__main__":
    unittest.main()
