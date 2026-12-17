import ast
import gc
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from z3 import Int, Or, Solver, sat

from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR, DSL_SYSTEM_PROMPT
from nova_autonomous_evolution import Z3GraphOfThoughtsEngine
from nova_gpu_brain import NovaSmartEngine
from nova_micro_llm import _ast_to_z3_expr

V2_LORA_DIR = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_dsl_lora_v2_ood")
V3_LORA_DIR = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_dsl_lora_v3_diversified")


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + (z ** 2) / n
    center = (p + (z ** 2) / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) / n) + ((z ** 2) / (4 * (n ** 2))))) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def build_blind_n50_structural_holdout() -> List[Tuple[str, str, Dict[str, int]]]:
    rng = random.Random(2026)
    holdout = []

    # Family 1 (10): 4-Variable Systems (Unseen variable count)
    quads = [("W", "X", "Y", "Z"), ("A", "B", "C", "D"), ("P", "Q", "R", "S")]
    for i in range(10):
        v1, v2, v3, v4 = quads[i % len(quads)]
        w = rng.randint(5, 20)
        x = 2 * w
        y = x + rng.randint(4, 15)
        z = w + rng.randint(3, 12)
        tot = w + x + y + z
        p = (
            f"Four positive servers {v1}, {v2}, {v3}, and {v4} ({v1} > 0, {v2} > 0, {v3} > 0, {v4} > 0) "
            f"handle {tot} tasks in total. {v2} handles twice as many tasks as {v1}, "
            f"{v3} handles {y - x} more tasks than {v2}, and {v4} handles {z - w} more tasks than {v1}. "
            f"Find {v1}, {v2}, {v3}, and {v4}."
        )
        holdout.append(("F1_4Var_System", p, {v1: w, v2: x, v3: y, v4: z}))

    # Family 2 (10): Pure Additive Staircase
    tris = [("A", "B", "C"), ("M", "N", "K"), ("X", "Y", "Z")]
    for i in range(10):
        v1, v2, v3 = tris[i % len(tris)]
        a = rng.randint(15, 40)
        d1 = rng.randint(5, 20)
        d2 = rng.randint(5, 20)
        b = a + d1
        c = b + d2
        tot = a + b + c
        p = (
            f"Three positive batteries {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0) store {tot} watt-hours altogether. "
            f"{v2} stores {d1} more watt-hours than {v1}, and {v3} stores {d2} more watt-hours than {v2}. "
            f"Find {v1}, {v2}, and {v3}."
        )
        holdout.append(("F2_Additive_Chain", p, {v1: a, v2: b, v3: c}))

    # Family 3 (10): Relational Subsum (C equals A plus B)
    for i in range(10):
        v1, v2, v3 = tris[i % len(tris)]
        a = rng.randint(8, 25)
        b = 2 * a
        c = a + b
        tot = a + b + c
        p = (
            f"In a cluster of three positive queues {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0), "
            f"{v2} holds twice as many packets as {v1}, and {v3} holds as many packets as {v1} and {v2} combined ({v3} == {v1} + {v2}). "
            f"Together all three queues hold {tot} packets. Find {v1}, {v2}, and {v3}."
        )
        holdout.append(("F3_Combined_Subsum", p, {v1: a, v2: b, v3: c}))

    # Family 4 (10): GSM8K-Style Distractor Context Numbers
    for i in range(10):
        v1, v2, v3 = tris[i % len(tris)]
        a = rng.randint(10, 30)
        b = 3 * a
        d = rng.randint(5, 18)
        c = b - d
        tot = a + b + c
        p = (
            f"During a 24-hour benchmark across 3 data centers, three positive workers {v1}, {v2}, and {v3} "
            f"({v1} > 0, {v2} > 0, {v3} > 0) completed {tot} tickets altogether. "
            f"{v2} completed three times as many tickets as {v1}, and {v3} completed {d} fewer tickets than {v2}. "
            f"Find {v1}, {v2}, and {v3}."
        )
        holdout.append(("F4_GSM8K_Distractor", p, {v1: a, v2: b, v3: c}))

    # Family 5 (10): Pairwise System WITHOUT a Grand-Total Sum
    for i in range(10):
        v1, v2, v3 = tris[i % len(tris)]
        a = rng.randint(10, 35)
        d = rng.randint(6, 20)
        b = a + d
        pair_sum = a + b
        c = 2 * a
        p = (
            f"Consider three positive integers {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0). "
            f"The sum of {v1} and {v2} is {pair_sum} ({v1} + {v2} == {pair_sum}), "
            f"{v2} is {d} greater than {v1} ({v2} - {v1} == {d}), and {v3} is twice {v1} ({v3} == 2 * {v1}). "
            f"Find {v1}, {v2}, and {v3}."
        )
        holdout.append(("F5_No_Grand_Total", p, {v1: a, v2: b, v3: c}))

    return holdout


def verify_pure_z3_no_prompt_heuristics(dsl_text: str) -> Tuple[str, Optional[Dict[str, int]]]:
    v_match = re.search(r"VARS:\s*([A-Za-z0-9_,\s]+)", dsl_text)
    c_match = re.search(r"CONSTRAINTS:\s*(.+)", dsl_text, flags=re.DOTALL)
    if not v_match or not c_match:
        return "REJECTED_SYNTAX", None

    var_names = [v.strip() for v in v_match.group(1).splitlines()[0].split(",") if v.strip()]
    if not var_names:
        return "REJECTED_SYNTAX", None

    z3_vars = {v: Int(v) for v in var_names}
    solver = Solver()
    solver.set("timeout", 500)  # 500ms hard cap so malformed equations never hang!
    for v in var_names:
        solver.add(z3_vars[v] > 0)

    raw_constraints = [c.strip() for c in re.split(r"[;\n]+", c_match.group(1).splitlines()[0]) if c.strip()]
    for c in raw_constraints:
        if any(bad in c for bad in ("import", "__", "eval", "exec", ">>", "<<")):
            return "REJECTED_SYNTAX", None
        try:
            tree = ast.parse(c, mode="eval")
            solver.add(_ast_to_z3_expr(tree, z3_vars))
        except Exception:
            return "REJECTED_SYNTAX", None

    if solver.check() != sat:
        return "REJECTED_UNSAT", None

    m = solver.model()
    sol = {}
    for v in var_names:
        if m[z3_vars[v]] is None:
            return "REJECTED_NON_UNIQUE", None
        sol[v] = m[z3_vars[v]].as_long()

    solver.add(Or([z3_vars[v] != sol[v] for v in var_names]))
    if solver.check() == sat:
        return "REJECTED_NON_UNIQUE", None

    return "VERIFIED_UNIQUE", sol


def parse_prose_numbers_flexible(text: str, expected_vars: List[str]) -> Tuple[str, Optional[Dict[str, int]]]:
    clean = re.sub(r"[\*\_\\\(\)\[\]]", "", text)
    extracted = {}
    for v in expected_vars:
        matches = re.findall(
            rf"\b{re.escape(v)}\b\s*(?:is|equals|=|:|->|holds|stores|handles|completed)?\s*\$?(-?\d+)\b",
            clean,
            flags=re.I,
        )
        if matches:
            extracted[v] = int(matches[-1])
    if len(extracted) < len(expected_vars):
        return "UNPARSEABLE_OR_TRUNCATED", None
    return "PARSED", extracted


@torch.no_grad()
def batch_generate(model, tokenizer, prompts: List[str], max_new_tokens: int, device: str, batch_size: int = 10) -> List[str]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    outputs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        inp = tokenizer(batch, return_tensors="pt", padding=True).to(device)
        out_ids = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        in_len = inp.input_ids.shape[1]
        for row in out_ids:
            outputs.append(tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())
        del inp, out_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return outputs


def run_blind_evaluation():
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    holdout = build_blind_n50_structural_holdout()
    N = len(holdout)

    print("=" * 102)
    print(f"🧪 BLIND ZERO-LEAKAGE STRUCTURAL HOLDOUT BENCHMARK (N={N} UNSEEN PROBLEM STRUCTURES)")
    print("   • Batched GPU Execution (Batch Size = 10) + 500ms Z3 Timeout")
    print("=" * 102)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    model = PeftModel.from_pretrained(base_model, str(V2_LORA_DIR), adapter_name="lora_v2")
    model.load_adapter(str(V3_LORA_DIR), adapter_name="lora_v3")
    model.eval()

    one_shot_sys = (
        DSL_SYSTEM_PROMPT + "\nExample:\n"
        "User: Across three positive nodes A, B, and C (A > 0, B > 0, C > 0), B processes twice as many jobs as A, and C processes 20 more jobs than B. Altogether they process 120 jobs. Find A, B, and C.\n"
        "Assistant:\nVARS: A, B, C\nCONSTRAINTS: A > 0; B > 0; C > 0; A + B + C == 120; B == 2 * A; C == B + 20"
    )

    stats = {
        "1. Raw 0.5B Prose (Unverified)": {"correct": 0, "wrong_math": 0, "abstain": 0},
        "2. 0.5B Base 1-Shot + Pure Z3": {"correct": 0, "wrong_math": 0, "abstain": 0},
        "3. 0.5B Narrow LoRA v2 + Pure Z3": {"correct": 0, "wrong_math": 0, "abstain": 0},
        "4. 0.5B Diverse LoRA v3 + Pure Z3": {"correct": 0, "wrong_math": 0, "abstain": 0},
        "5. 1.5B Split-VRAM 1-Shot + Pure Z3": {"correct": 0, "wrong_math": 0, "abstain": 0},
        "6. Full Stack (LoRA v3+GoT+1.5B)": {"correct": 0, "wrong_math": 0, "abstain": 0},
    }

    # Build formatted prompt lists
    prose_prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "Solve concisely. End with exact integer assignments (e.g. A = 10, B = 20, C = 30)."},
                {"role": "user", "content": p},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for _, p, _ in holdout
    ]
    oneshot_prompts = [
        tokenizer.apply_chat_template([{"role": "system", "content": one_shot_sys}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for _, p, _ in holdout
    ]
    lora_prompts = [
        tokenizer.apply_chat_template([{"role": "system", "content": DSL_SYSTEM_PROMPT}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for _, p, _ in holdout
    ]

    with model.disable_adapter():
        print("[1/5] Running Batched Raw 0.5B Prose (N=50)...", flush=True)
        t_step = time.perf_counter()
        prose_outs = batch_generate(model, tokenizer, prose_prompts, max_new_tokens=160, device=device)
        for (_, _, gt), txt in zip(holdout, prose_outs):
            st, ans = parse_prose_numbers_flexible(txt, list(gt.keys()))
            if st == "PARSED":
                stats["1. Raw 0.5B Prose (Unverified)"]["correct" if ans == gt else "wrong_math"] += 1
            else:
                stats["1. Raw 0.5B Prose (Unverified)"]["abstain"] += 1
        print(f"      -> Done in {time.perf_counter() - t_step:.1f}s!")

        print("[2/5] Running Batched 0.5B Base 1-Shot + Pure Z3 (N=50)...", flush=True)
        t_step = time.perf_counter()
        os_outs = batch_generate(model, tokenizer, oneshot_prompts, max_new_tokens=110, device=device)
        for (_, _, gt), dsl in zip(holdout, os_outs):
            st, sol = verify_pure_z3_no_prompt_heuristics(dsl)
            if st == "VERIFIED_UNIQUE":
                stats["2. 0.5B Base 1-Shot + Pure Z3"]["correct" if sol == gt else "wrong_math"] += 1
            else:
                stats["2. 0.5B Base 1-Shot + Pure Z3"]["abstain"] += 1
        print(f"      -> Done in {time.perf_counter() - t_step:.1f}s!")

    v3_outs: List[str] = []
    for idx, (adapter_name, key) in enumerate([("lora_v2", "3. 0.5B Narrow LoRA v2 + Pure Z3"), ("lora_v3", "4. 0.5B Diverse LoRA v3 + Pure Z3")], 3):
        print(f"[{idx}/5] Running Batched {key} (N=50)...", flush=True)
        t_step = time.perf_counter()
        model.set_adapter(adapter_name)
        l_outs = batch_generate(model, tokenizer, lora_prompts, max_new_tokens=110, device=device)
        if adapter_name == "lora_v3":
            v3_outs = l_outs
        for (_, _, gt), dsl in zip(holdout, l_outs):
            st, sol = verify_pure_z3_no_prompt_heuristics(dsl)
            if st == "VERIFIED_UNIQUE":
                stats[key]["correct" if sol == gt else "wrong_math"] += 1
            else:
                stats[key]["abstain"] += 1
        print(f"      -> Done in {time.perf_counter() - t_step:.1f}s!")

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    print("[5/5] Running Batched 1.5B Split-VRAM 1-Shot + Pure Z3 (N=50)...", flush=True)
    t_step = time.perf_counter()
    engine_1_5b = NovaSmartEngine()
    outs_15b = batch_generate(engine_1_5b.model, engine_1_5b.tokenizer, oneshot_prompts, max_new_tokens=110, device="cpu", batch_size=2)
    for (_, _, gt), dsl in zip(holdout, outs_15b):
        st, sol = verify_pure_z3_no_prompt_heuristics(dsl)
        if st == "VERIFIED_UNIQUE":
            stats["5. 1.5B Split-VRAM 1-Shot + Pure Z3"]["correct" if sol == gt else "wrong_math"] += 1
        else:
            stats["5. 1.5B Split-VRAM 1-Shot + Pure Z3"]["abstain"] += 1
    print(f"      -> Done in {time.perf_counter() - t_step:.1f}s!")

    print("[6/6] Evaluating Full NOVA-3 Stack (LoRA v3 -> GoT DAG -> 1.5B Teacher)...", flush=True)
    got_engine = Z3GraphOfThoughtsEngine(check_missing_nums=False)
    for (_, prompt, gt), dsl_v3, dsl_15 in zip(holdout, v3_outs, outs_15b):
        res_got = got_engine.solve_with_dag_backtracking(
            prompt,
            dsl_v3,
            feedback_fn=lambda _p, _err, t_dsl=dsl_15: t_dsl,
        )
        if res_got.get("status") == "VERIFIED" and res_got.get("solution") is not None:
            sol_f = res_got["solution"]
            stats["6. Full Stack (LoRA v3+GoT+1.5B)"]["correct" if sol_f == gt else "wrong_math"] += 1
        else:
            stats["6. Full Stack (LoRA v3+GoT+1.5B)"]["abstain"] += 1

    print("\n" + "=" * 102)
    print(f"📊 RESULTS ON BLIND N={N} STRUCTURAL HOLDOUT (PURE Z3 GATE, NO PROMPT-TOTAL HEURISTICS)")
    print("=" * 102)
    for name, d in stats.items():
        c, w, a = d["correct"], d["wrong_math"], d["abstain"]
        lo, hi = wilson_ci(c, N)
        print(
            f"  • {name:36s} | Correct: {c:2d}/{N} ({100*c/N:5.1f}%, CI [{lo:4.1f}%, {hi:5.1f}%]) "
            f"| Verified-Wrong: {w:2d}/{N} ({100*w/N:4.1f}%) | Abstained/Unparsed: {a:2d}/{N} ({100*a/N:4.1f}%)"
        )
    print("=" * 102)
    print(f"[+] Blind Evaluation Completed in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    run_blind_evaluation()
