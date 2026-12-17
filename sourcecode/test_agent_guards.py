import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nova_personal_agent as npa
from nova_personal_agent import NovaPersonalAgent, PersistentMemory, is_explicit_user_confirmation


class AgentGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.mem = PersistentMemory(self.tmp_path / "mem.json")
        self.ws_patcher = patch.object(npa, "WORKSPACE_DIR", self.tmp_path / "agent_workspace")
        self.ws_patcher.start()

    def tearDown(self) -> None:
        self.ws_patcher.stop()
        self.tmp.cleanup()

    def test_code_attempting_execution_is_not_run_by_default(self) -> None:
        agent = NovaPersonalAgent(memory=self.mem, runner=object())
        res = agent.tools["run_script"](
            code="print('SHOULD_NOT_RUN')",
            raw_user_input="yes",
        )
        self.assertFalse(res["ok"])
        self.assertFalse(res["executed"])
        self.assertEqual(res["code"], "print('SHOULD_NOT_RUN')")

    def test_model_output_never_counts_as_user_confirmation(self) -> None:
        model_emitted_text = "Confirmed by assistant: yes, please run."
        self.assertFalse(is_explicit_user_confirmation(model_emitted_text))
        self.assertTrue(is_explicit_user_confirmation("yes"))

    def test_sandbox_settings_passed_to_bwrap_when_opted_in(self) -> None:
        captured = {}

        class FakeProc:
            returncode = 0
            stdout = "ok\n"
            stderr = ""

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return FakeProc()

        agent = NovaPersonalAgent(memory=self.mem, runner=object(), allow_script_execution=True)
        with patch.object(npa.shutil, "which", return_value="/usr/bin/bwrap"), \
             patch.object(npa.subprocess, "run", side_effect=fake_run):
            out = agent.tools["run_script"](code="print(1)", timeout_sec=4, raw_user_input="yes")

        self.assertTrue(out["ok"])
        self.assertTrue(out["executed"])
        cmd = captured["cmd"]
        self.assertEqual(cmd[0], "/usr/bin/bwrap")
        self.assertIn("--unshare-net", cmd)
        self.assertIn("--unshare-pid", cmd)
        self.assertIn("--new-session", cmd)
        self.assertIn("/home", cmd)
        self.assertIn("--ro-bind", cmd)
        self.assertIn("--bind", cmd)
        self.assertIn("-I", cmd)
        self.assertEqual(captured["kwargs"]["timeout"], 4)
        self.assertIsNotNone(captured["kwargs"]["preexec_fn"])

    def test_equations_shown_repaired_tagged_and_confirmation_required(self) -> None:
        def fake_pipeline(prompt_text: str, runner=None, max_retries: int = 2):
            return {
                "ok": True,
                "status": "VERIFIED_UNIQUE",
                "model": {"A": 20, "B": 10},
                "dsl": "VARS: A, B\nCONSTRAINTS: A + B == 30; A == 2 * B",
                "attempts": 2,
            }

        with patch.object(npa, "run_nova_dsl_pipeline", side_effect=fake_pipeline):
            agent = NovaPersonalAgent(memory=self.mem, runner=object())
            unconfirmed = agent.run_allocation_workflow(
                goal="Split 30 units 2:1",
                math_prompt="A + B == 30 and A == 2*B",
                report_filename="split.md",
                reminder_title="Check split",
                raw_user_input=None,
            )
            self.assertFalse(unconfirmed["ok"])
            self.assertEqual(unconfirmed["status"], "AWAITING_USER_CONFIRMATION")
            self.assertTrue(unconfirmed["repaired"])
            self.assertIn("[repaired]", unconfirmed["formatted"])
            self.assertIn("A + B == 30", unconfirmed["formatted"])
            self.assertFalse((self.tmp_path / "agent_workspace" / "split.md").exists())
            self.assertEqual(len(agent.list_reminders()), 0)

            confirmed = agent.run_allocation_workflow(
                goal="Split 30 units 2:1",
                math_prompt="A + B == 30 and A == 2*B",
                report_filename="split.md",
                reminder_title="Check split",
                raw_user_input="yes",
            )
            self.assertTrue(confirmed["ok"])
            self.assertTrue((self.tmp_path / "agent_workspace" / "split.md").exists())
            self.assertEqual(len(agent.list_reminders()), 1)

    def test_path_check_blocks_escape_and_mutation_check_goes_red(self) -> None:
        agent = NovaPersonalAgent(memory=self.mem, runner=object())
        blocked = agent.tools["write_file"]("../outside.txt", "nope")
        self.assertFalse(blocked["ok"])

        orig_safe = npa._safe_workspace_path
        try:
            npa._safe_workspace_path = lambda rel, must_exist=False: (self.tmp_path / "agent_workspace" / rel)
            with self.assertRaises(AssertionError):
                mutated = agent.tools["write_file"]("../outside.txt", "nope")
                self.assertFalse(mutated["ok"])
        finally:
            npa._safe_workspace_path = orig_safe


if __name__ == "__main__":
    unittest.main()
