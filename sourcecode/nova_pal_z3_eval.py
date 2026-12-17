import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR
from nova_gatekeeper import ConstitutionalZ3Gatekeeper
from nova_gpu_brain import NovaSmartEngine
from nova_gsm8k_eval import (
    GSM8K_PATH,
    batch_generate,
    extract_gsm8k_gold,
    verify_gsm8k_dsl,
    wilson_ci,
)
from nova_passk_eval import batch_sample_candidates, select_z3_majority_answer

PAL_Z3_SYS = (
    "Solve math word problems by writing short sequential Python arithmetic assignments inside a ```python block.\n"
    "Rules:\n"
    "- Use simple variable assignments (=, +, -, *, /, +=, -=, *=, /=) and min(), max(), abs() only.\n"
    "- Do NOT use loops (for/while), imports, lists, strings, or print().\n"
    "- End with ANS = <final value>.\n\n"
    "Example:\n"
    "User: A jacket costs $80 and is discounted by 25%, plus $6 shipping. What is the final total?\n"
    "Assistant:\n```python\n"
    "discounted = 80 * (1 - 25 / 100)\n"
    "ANS = discounted + 6\n"
    "```"
)


def verify_hybrid_pal_or_dsl(
    raw_text: str, gatekeeper: ConstitutionalZ3Gatekeeper
) -> Tuple[str, Optional[float], Optional[Dict[str, Any]], str]:
    """
    Compiles LLM math output via AST-whitelisted Sequential SSA -> Z3 (`verify_and_solve_program`) first,
    falling back to simultaneous `VARS:/CONSTRAINTS:` Z3 solving if relational equations are emitted.
    Zero eval()/exec().
    """
    prog_res = gatekeeper.verify_and_solve_program(raw_text, domain="real")
    if prog_res.get("status") == "VERIFIED_UNIQUE_SAFE" and prog_res.get("answer") is not None:
        return (
            "VERIFIED_UNIQUE_SAFE",
            float(prog_res["answer"]),
            prog_res.get("solution"),
            prog_res.get("reason", ""),
        )

    if "VARS:" in raw_text.upper() or "CONSTRAINTS" in raw_text.upper() or "==" in raw_text:
        st, ans, sol, reason = verify_gsm8k_dsl(raw_text, gatekeeper)
        if st == "VERIFIED_UNIQUE_SAFE" and ans is not None:
            return st, ans, sol, reason
    return (
        prog_res.get("status", "REJECTED_SYNTAX"),
        None,
        None,
        prog_res.get("reason", "Could not verify program"),
    )


def select_hybrid_majority(
    candidates: List[str],
    gatekeeper: ConstitutionalZ3Gatekeeper,
    tol: float = 1e-3,
    min_votes: int = 1,
) -> Dict[str, Any]:
    """Runs AST-Z3 verification + majority voting over K sequential PAL/DSL candidates."""
    clusters: List[Dict[str, Any]] = []
    all_verified: List[float] = []
    for idx, cand in enumerate(candidates):
        st, ans, sol, _ = verify_hybrid_pal_or_dsl(cand, gatekeeper)
        if st != "VERIFIED_UNIQUE_SAFE" or ans is None:
            continue
        all_verified.append(ans)
        placed = False
        for cl in clusters:
            if abs(cl["answer"] - ans) <= tol:
                cl["votes"] += 1
                placed = True
                break
        if not placed:
            clusters.append({"answer": ans, "votes": 1, "first_idx": idx, "cand": cand, "solution": sol})

    if not clusters:
        return {
            "ok": False,
            "answer": None,
            "votes": 0,
            "valid_count": 0,
            "total_candidates": len(candidates),
            "all_verified": [],
        }

    clusters.sort(key=lambda c: (-c["votes"], c["first_idx"]))
    best = clusters[0]
    ok = best["votes"] >= min_votes
    return {
        "ok": ok,
        "answer": best["answer"] if ok else None,
        "votes": best["votes"],
        "valid_count": len(all_verified),
        "total_candidates": len(candidates),
        "solution": best["solution"],
        "cand": best["cand"],
        "all_verified": all_verified,
    }


def run_pal_z3_benchmark(limit: int = 50, cache_path: Optional[Path] = None) -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [json.loads(line) for line in GSM8K_PATH.read_text(encoding="utf-8").splitlines()[:limit]]
    problems = [(r["question"], extract_gsm8k_gold(r["answer"])) for r in rows]
    N = len(problems)
    gatekeeper = ConstitutionalZ3Gatekeeper(max_resource_cap=100_000_000, min_var_bound=0, domain="real")

    print("=" * 106)
    print(f"🧩 HYBRID PAL-TO-Z3 EXPERIMENT: SAFE SEQUENTIAL SSA-AST + MIN/MAX/ABS -> Z3 ON GSM8K (N={N})")
    print("=" * 106)

    partial: Dict[str, Any] = {}
    if cache_path and cache_path.with_suffix(".partial.json").exists():
        partial = json.loads(cache_path.with_suffix(".partial.json").read_text(encoding="utf-8"))

    def _save_partial() -> None:
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.with_suffix(".partial.json").write_text(json.dumps(partial), encoding="utf-8")

    # 1. 0.5B Base PAL-to-Z3 (Greedy Pass@1 + K=4 Stochastic -> K=5)
    if "cands_05" in partial:
        greedy_05, cands_05 = partial["greedy_05"], partial["cands_05"]
        print("[1/3] Reused cached 0.5B PAL-to-Z3 completions.", flush=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
        model_05 = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float16 if device == "cuda" else torch.float32
        ).to(device).eval()
        pal_prompts_05 = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": PAL_Z3_SYS}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q, _ in problems
        ]
        print("[1/3] Running Base 0.5B PAL-to-Z3 (Pass@1 + 4 Stochastic, K=5, N=50)...", flush=True)
        t_s = time.perf_counter()
        greedy_05 = batch_generate(model_05, tokenizer, pal_prompts_05, max_new_tokens=160, device=device, batch_size=10)
        samp_05 = batch_sample_candidates(
            model_05, tokenizer, pal_prompts_05, num_samples=4, max_new_tokens=160, device=device, batch_size=12, temperature=0.7, seed=42
        )
        cands_05 = [[g] + s for g, s in zip(greedy_05, samp_05)]
        print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!", flush=True)
        partial["greedy_05"] = greedy_05
        partial["cands_05"] = cands_05
        _save_partial()
        del model_05
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. 1.5B Split-VRAM PAL-to-Z3 (Greedy Pass@1 + Retry + K=4 Stochastic -> K=5)
    engine_15 = NovaSmartEngine()
    pal_prompts_15 = [
        engine_15.tokenizer.apply_chat_template(
            [{"role": "system", "content": PAL_Z3_SYS}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q, _ in problems
    ]

    if "greedy_15" in partial:
        greedy_15 = partial["greedy_15"]
        print("[2/3] Reused cached 1.5B PAL-to-Z3 Greedy.", flush=True)
    else:
        print("[2/3] Running 1.5B Split-VRAM PAL-to-Z3 Greedy Pass@1 (batch_size=2, N=50)...", flush=True)
        t_s = time.perf_counter()
        greedy_15 = batch_generate(engine_15.model, engine_15.tokenizer, pal_prompts_15, max_new_tokens=160, device="cpu", batch_size=2)
        print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!", flush=True)
        partial["greedy_15"] = greedy_15
        _save_partial()

    # Crisp 1-round Z3 feedback retry on Pass@1 rejections
    retry_indices, retry_prompts, pass1_15 = [], [], []
    for idx, ((q, _), raw_g) in enumerate(zip(problems, greedy_15)):
        st, ans, _, reason = verify_hybrid_pal_or_dsl(raw_g, gatekeeper)
        pass1_15.append((st, ans))
        if st != "VERIFIED_UNIQUE_SAFE":
            retry_indices.append(idx)
            fb = f"{q}\n\n[Previous Python-Z3 block rejected ({st}): {reason}]\nWrite clean sequential assignments using +, -, *, /, min, max, abs ending in ANS = ... with no loops or imports."
            retry_prompts.append(
                engine_15.tokenizer.apply_chat_template(
                    [{"role": "system", "content": PAL_Z3_SYS}, {"role": "user", "content": fb}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

    if "retried_15" in partial:
        retried_15 = {int(k): tuple(v) for k, v in partial["retried_15"].items()}
    else:
        retried_15 = {}
        if retry_prompts:
            print(f"[2b/3] Running 1.5B PAL-to-Z3 Feedback Retry on {len(retry_indices)} rejections...", flush=True)
            t_s = time.perf_counter()
            r_outs = batch_generate(engine_15.model, engine_15.tokenizer, retry_prompts, max_new_tokens=160, device="cpu", batch_size=2)
            for idx, rr in zip(retry_indices, r_outs):
                st_r, ans_r, _, _ = verify_hybrid_pal_or_dsl(rr, gatekeeper)
                retried_15[idx] = (st_r, ans_r)
            print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!", flush=True)
        partial["retried_15"] = retried_15
        _save_partial()

    if "samp_15_a" not in partial:
        print("[3/3a] Running 1.5B PAL-to-Z3 Stochastic Sampling A (2 samples/problem, N=50)...", flush=True)
        t_s = time.perf_counter()
        partial["samp_15_a"] = batch_sample_candidates(
            engine_15.model, engine_15.tokenizer, pal_prompts_15, num_samples=2, max_new_tokens=160, device="cpu", batch_size=2, temperature=0.65, seed=42
        )
        print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!", flush=True)
        _save_partial()

    if "samp_15_b" not in partial:
        print("[3/3b] Running 1.5B PAL-to-Z3 Stochastic Sampling B (2 samples/problem, N=50)...", flush=True)
        t_s = time.perf_counter()
        partial["samp_15_b"] = batch_sample_candidates(
            engine_15.model, engine_15.tokenizer, pal_prompts_15, num_samples=2, max_new_tokens=160, device="cpu", batch_size=2, temperature=0.80, seed=43
        )
        print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!", flush=True)
        _save_partial()

    cands_15 = [[g] + a + b for g, a, b in zip(greedy_15, partial["samp_15_a"], partial["samp_15_b"])]

    engine_15.model.to("cpu")
    del engine_15
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    arms = [
        "1. Base 0.5B PAL-to-Z3 Pass@1",
        "2. Base 0.5B PAL-to-Z3 Majority@5",
        "3. Base 0.5B PAL Quorum@5 (Votes>=2)",
        "4. Base 0.5B PAL Oracle@5",
        "5. 1.5B PAL-to-Z3 Pass@1 (Greedy)",
        "6. 1.5B PAL-to-Z3 + Z3 Retry",
        "7. 1.5B PAL-to-Z3 Majority@5",
        "8. 1.5B PAL Quorum@5 (Votes>=2)",
        "9. 1.5B PAL Oracle@5",
    ]
    stats = {k: {"correct": 0, "wrong": 0, "abstain": 0} for k in arms}

    def _rec(arm: str, pred: Optional[float], gold: float) -> None:
        if pred is None:
            stats[arm]["abstain"] += 1
        elif abs(pred - gold) < 1e-3:
            stats[arm]["correct"] += 1
        else:
            stats[arm]["wrong"] += 1

    for idx, (_, gold) in enumerate(problems):
        r05_1 = select_hybrid_majority([greedy_05[idx]], gatekeeper)
        r05_5 = select_hybrid_majority(cands_05[idx], gatekeeper)
        _rec(arms[0], r05_1["answer"], gold)
        _rec(arms[1], r05_5["answer"], gold)
        _rec(arms[2], r05_5["answer"] if r05_5["votes"] >= 2 else None, gold)
        o05 = next((a for a in r05_5["all_verified"] if abs(a - gold) < 1e-3), None)
        _rec(arms[3], o05, gold)

        st1, ans1 = pass1_15[idx]
        _rec(arms[4], ans1 if st1 == "VERIFIED_UNIQUE_SAFE" else None, gold)
        st_ret, ans_ret = retried_15[idx] if (st1 != "VERIFIED_UNIQUE_SAFE" and idx in retried_15) else (st1, ans1)
        _rec(arms[5], ans_ret if st_ret == "VERIFIED_UNIQUE_SAFE" else None, gold)

        r15_5 = select_hybrid_majority(cands_15[idx], gatekeeper)
        _rec(arms[6], r15_5["answer"], gold)
        _rec(arms[7], r15_5["answer"] if r15_5["votes"] >= 2 else None, gold)
        o15 = next((a for a in r15_5["all_verified"] if abs(a - gold) < 1e-3), None)
        _rec(arms[8], o15, gold)

    print("\n" + "=" * 106)
    print(f"📊 HYBRID PAL-TO-Z3 RESULTS ON PUBLIC GSM8K (N={N} | ZERO EXEC/EVAL | {time.perf_counter() - t0:.1f}s)")
    print("=" * 106)
    for arm in arms:
        c, w, a = stats[arm]["correct"], stats[arm]["wrong"], stats[arm]["abstain"]
        lo, hi = wilson_ci(c, N)
        print(
            f"  • {arm:38s} | Correct: {c:2d}/{N} ({100*c/N:5.1f}%, CI [{lo:4.1f}%, {hi:5.1f}%]) "
            f"| Wrong: {w:2d}/{N} ({100*w/N:4.1f}%) | Abstained: {a:2d}/{N} ({100*a/N:4.1f}%)"
        )
    print("=" * 106)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="NOVA-3 Hybrid PAL-to-Z3 GSM8K Benchmark")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--cache-file", type=str, default=None)
    args = parser.parse_args()
    run_pal_z3_benchmark(limit=args.limit, cache_path=Path(args.cache_file) if args.cache_file else None)
