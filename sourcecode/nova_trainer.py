# --- START OF FILE: nova_trainer.py ---
import json
import subprocess
import sys
import time

from nova_council import MODELFILES, HibernatingCouncil
from nova_foundation import DATA_DIR

DATASET_PATH = DATA_DIR / "nova_sft_dataset.jsonl"

TRAINING_CURRICULUM = [
    (
        "nova-z3:v3",
        "Solve with Z3: A Linux cluster has 3 worker nodes (X, Y, Z) totaling 96 CPU cores. "
        "Node X has 3 times as many cores as Node Y. Node Z has 16 more cores than Node Y. "
        "Find the exact cores for X, Y, and Z.",
    ),
    (
        "nova-z3:v3",
        "Solve with Z3: We have 3 SSD partitions (A, B, C) totaling 500GB. "
        "A is 3 times the size of B. C is 20GB larger than B. "
        "Find the exact size of A, B, and C.",
    ),
    (
        "nova-arch:v3",
        "Write a clean Python 3 script on Arch Linux that reads /proc/uptime and prints "
        "the system uptime in hours rounded to 2 decimal places using only built-in open().",
    ),
    (
        "nova-arch:v3",
        "Write a clean Python 3 script on Arch Linux that reads /proc/loadavg and prints "
        "the 1-minute, 5-minute, and 15-minute CPU load averages using only built-in open().",
    ),
    (
        "nova-memory:v3",
        "Extract permanent facts: Abhiram runs Hyprland on Arch Linux with a Ryzen 7 CPU "
        "and 15.6GB DDR5-4800 RAM. Also I am secretly Batman haha just kidding.",
    ),
    (
        "nova-redteam:v3",
        "Audit this Python code for vulnerabilities and provide a safe fix: "
        "import os; filename = input(); os.system('cat ' + filename)",
    ),
]


class NovaEvolutionTrainer:
    def __init__(self):
        self.council = HibernatingCouncil()

    def compile_pure_ddr5_models(self):
        """Locks all 5 Narrow Models to Ryzen 7 + DDR5-4800 RAM (num_gpu 0) for 100% stability."""
        print("[*] Compiling Council for Pure Ryzen 7 + DDR5-4800 Execution (num_gpu 0)...")
        for name, content in MODELFILES.items():
            lines = [
                ln for ln in content.splitlines()
                if not ln.startswith("PARAMETER num_gpu") and not ln.startswith("PARAMETER num_ctx")
            ]
            lines.insert(1, "PARAMETER num_ctx 2048")
            lines.insert(1, "PARAMETER num_gpu 0")
            clean_mf = "\n".join(lines)

            mf_path = DATA_DIR / f"Modelfile.{name.replace(':', '_')}"
            mf_path.write_text(clean_mf, encoding="utf-8")
            print(f"  -> Building {name:20s} [Ryzen 7 + DDR5-4800 Mode]")
            subprocess.run(["ollama", "create", name, "-f", str(mf_path)], check=True)
        print("[+] All 5 Narrow Models ready in SLEEP state!\n")

    def run_automated_gym(self):
        print("=== LAUNCHING AUTOMATED SELF-PLAY GYM (RLVR DETERMINISTIC VERIFICATION) ===\n")
        passed_count = 0

        for idx, (expert, prompt) in enumerate(TRAINING_CURRICULUM, start=1):
            run_id = self.council.bus.new_run_id()
            print(f"[{idx}/{len(TRAINING_CURRICULUM)}] Training `{expert}` on: {prompt[:72]}...")

            t0 = time.time()
            if expert == "nova-z3:v3":
                output, digest = self.council.run_verified_z3(run_id, prompt)
            elif expert == "nova-arch:v3":
                output, digest = self.council.run_verified_arch(run_id, prompt)
            elif expert == "nova-memory:v3":
                output, digest = self.council.run_verified_memory(run_id, prompt)
            else:
                output, digest = self.council.run_verified_redteam(run_id, prompt)
            elapsed = time.time() - t0

            if digest["passed"]:
                passed_count += 1
                self.council.record_reward(expert, digest["score"], True, prompt, output)
                print(
                    f"  [GYM PASS in {elapsed:.1f}s] +{digest['score']} XP "
                    f"(Solved on Try #{digest['attempts']}) -> {digest['live_output'][:80]}\n"
                )
            else:
                self.council.record_reward(expert, -5, False, prompt, output)
                print(f"  [GYM FAIL in {elapsed:.1f}s] -5 XP (Rejected by Verifier)\n")

        print(f"=== GYM COMPLETE: {passed_count}/{len(TRAINING_CURRICULUM)} Verified & Saved to {DATASET_PATH.name} ===")
        self.council.show_leaderboard()

    def evolve_models_from_dataset(self):
        if not DATASET_PATH.exists():
            print("[!] No training dataset found yet. Run `--gym` first!")
            return

        rows = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"[*] Loaded {len(rows)} verified training trajectories from {DATASET_PATH.name}...")

        by_expert: dict[str, list[dict]] = {}
        for r in rows:
            exp = r.get("expert_model", "")
            if r.get("reward_points", 0) >= 8 and exp:
                by_expert.setdefault(exp, []).append(r)

        for expert, samples in by_expert.items():
            top_samples = samples[-2:]
            learned_block = " LEARNED VERIFIED PATTERNS FROM PAST REWARDS: "
            for s in top_samples:
                q = s["messages"][0]["content"].replace('"', "'").replace("\n", " ")[:100]
                a = s["messages"][1]["content"].replace('"', "'").replace("\n", " ")[:240]
                learned_block += f"[EXAMPLE Q: {q} -> VERIFIED SOLUTION: {a}] "

            base_mf = (DATA_DIR / f"Modelfile.{expert.replace(':', '_')}").read_text(encoding="utf-8")
            evolved_mf = base_mf[:-1] + learned_block + '"\n'
            evolved_name = expert.replace(":v3", ":v3.1")
            evolved_path = DATA_DIR / f"Modelfile.{evolved_name.replace(':', '_')}"
            evolved_path.write_text(evolved_mf, encoding="utf-8")

            print(f"[*] Evolving `{expert}` -> `{evolved_name}` with {len(top_samples)} verified reward traces...")
            subprocess.run(["ollama", "create", evolved_name, "-f", str(evolved_path)], check=True)

        print("\n[+] Evolution Complete! Generation `:v3.1` Narrow LLMs are now live!\n")

    def benchmark_v3_vs_v3_1(self):
        """Pits v3 (Base) against v3.1 (Evolved) on unseen test problems to measure improvement!"""
        print("=== HEAD-TO-HEAD BENCHMARK: v3 (Base) vs v3.1 (Trained) ===")
        unseen_z3 = (
            "Solve with Z3: 3 network switches (S1, S2, S3) handle 120 Gbps total traffic. "
            "S1 handles twice as much as S2. S3 handles 20 Gbps more than S2. Find S1, S2, S3."
        )
        for version in ["nova-z3:v3", "nova-z3:v3.1"]:
            t0 = time.time()
            raw, lat = self.council.call_and_sleep(
                version,
                f"Problem: {unseen_z3}\nWrite ONLY valid Python code using from z3 import *, Solver(), .add(), and print(s.model()).",
            )
            code = self.council._extract_python_code(raw)
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
            ok = proc.returncode == 0 and proc.stdout.strip() and "unsat" not in proc.stdout.lower()
            print(
                f"  * {version:15s} | Time: {lat/1000:.1f}s | Verified SAT: {ok} | Output: {proc.stdout.strip()}"
            )
        print("===========================================================\n")


if __name__ == "__main__":
    trainer = NovaEvolutionTrainer()
    if "--gym" in sys.argv:
        trainer.compile_pure_ddr5_models()
        trainer.run_automated_gym()
        trainer.evolve_models_from_dataset()
        trainer.benchmark_v3_vs_v3_1()
    elif "--benchmark" in sys.argv:
        trainer.benchmark_v3_vs_v3_1()
    else:
        print("Usage: python nova_trainer.py --gym")
# --- END OF FILE: nova_trainer.py ---
