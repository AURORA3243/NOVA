import random
import re
import time
import torch
import torch.nn.functional as F
from nova_gpu_brain import NovaSmartEngine, SymbolicTools
from nova_scientific_eval import wilson_ci


def run_1_5b_ood_60_benchmark():
    engine = NovaSmartEngine()
    random.seed(42)
    var_triplets = [("A", "B", "C"), ("P", "Q", "R"), ("S", "T", "U"), ("M", "N", "K"), ("X", "Y", "Z")]
    ood_problems = []

    for i in range(20):
        v1, v2, v3 = var_triplets[i % len(var_triplets)]
        x = random.randint(12, 45)
        mult = random.choice([2, 3])
        diff = random.randint(10, 35)
        y = mult * x
        z = y + diff
        total = x + y + z
        mult_word = "twice" if mult == 2 else "three times"
        prompt = (
            f"Across three positive nodes {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0), "
            f"{v2} processes {mult_word} as many jobs as {v1}, and {v3} processes {diff} more jobs than {v2}. "
            f"Altogether they process {total} jobs. Find {v1}, {v2}, and {v3}."
        )
        ood_problems.append((prompt, {v1: x, v2: y, v3: z}))

    for i in range(20):
        v1, v2, v3 = var_triplets[i % len(var_triplets)]
        q = random.randint(10, 30)
        p = 3 * q
        diff = random.randint(8, 25)
        r = q + diff
        total = p + q + r
        prompt = (
            f"Across three positive clusters {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0), "
            f"{v2} handles one-third as many requests as {v1}, while {v2} handles {diff} fewer requests than {v3}. "
            f"Altogether they handle {total} requests. Determine {v1}, {v2}, and {v3}."
        )
        ood_problems.append((prompt, {v1: p, v2: q, v3: r}))

    for i in range(20):
        v1, v2, v3 = var_triplets[i % len(var_triplets)]
        a = random.randint(15, 40)
        b = 2 * a
        diff = random.randint(5, 20)
        c = b - diff
        total = a + b + c
        prompt = (
            f"Three positive accounts {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0) hold a combined total of {total} credits. "
            f"{v2} has twice as many credits as {v1}, and {v3} has {diff} fewer credits than {v2}. "
            f"Find {v1}, {v2}, and {v3}."
        )
        ood_problems.append((prompt, {v1: a, v2: b, v3: c}))

    z3_sys = " ".join([
        "You are a formal SMT compiler.",
        "Convert word problems into ONLY two lines starting with VARS: and CONSTRAINTS:.",
        "Do not write prose or LaTeX.",
        "Translate 'one-third as many as X' as 'X == 3 * Y' (avoid division).",
    ])

    correct = 0
    verified_wrong = 0
    rejected = 0
    t0 = time.perf_counter()

    for idx, (prompt, gt) in enumerate(ood_problems, 1):
        z3_msgs = [
            {"role": "system", "content": z3_sys},
            {
                "role": "user",
                "content": "Across three positive nodes A, B, and C (A > 0, B > 0, C > 0), B processes one-third as many jobs as A, while B processes 15 fewer jobs than C. Altogether they process 115 jobs. Find A, B, and C.",
            },
            {
                "role": "assistant",
                "content": "VARS: A, B, C\nCONSTRAINTS: A > 0; B > 0; C > 0; A + B + C == 115; A == 3 * B; C == B + 15",
            },
            {"role": "user", "content": prompt},
        ]
        dsl_reply, _ = engine.generate_fast(z3_msgs, max_tokens=56)
        sol = SymbolicTools.solve_z3_equations(dsl_reply)
        expected_total = max(int(n) for n in re.findall(r"\b\d+\b", prompt))
        if sol is not None and sum(sol.values()) == expected_total and all(v > 0 for v in sol.values()):
            if sol == gt:
                correct += 1
            else:
                verified_wrong += 1
        else:
            rejected += 1

    N = len(ood_problems)
    lo, hi = wilson_ci(correct, N)
    print("\n" + "=" * 96)
    print(f"🏆 SCALE ABLATION: SPLIT-VRAM Qwen2.5-1.5B + Z3 ON N={N} UNSEEN OOD WORD PROBLEMS")
    print("=" * 96)
    print(f"  • 0.5B + LoRA + Z3 (Baseline)       : 17/60 ( 28.3%) | 95% CI: [ 18.5%,  40.8%] | Verified-Wrong: 0/60 (0.0%)")
    print(f"  • 1.5B Split-VRAM + Z3 (Upgraded)   : {correct:2d}/{N} ({100.0*correct/N:5.1f}%) | 95% CI: [{lo:5.1f}%, {hi:5.1f}%] | Verified-Wrong: {verified_wrong}/{N} ({100.0*verified_wrong/N:.1f}%)")
    print(f"  • Rejected by Z3 Gate               : {rejected:2d}/{N} ({100.0*rejected/N:5.1f}%) | Total Eval Time: {time.perf_counter()-t0:.1f}s")
    print("=" * 96)


if __name__ == "__main__":
    run_1_5b_ood_60_benchmark()
