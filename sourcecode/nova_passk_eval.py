import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR
from nova_gatekeeper import ConstitutionalZ3Gatekeeper
from nova_gpu_brain import NovaSmartEngine
from nova_gsm8k_eval import (
    COT_DSL_SYS,
    GSM8K_PATH,
    batch_generate,
    extract_gsm8k_gold,
    extract_prose_final_number,
    verify_gsm8k_dsl,
    wilson_ci,
)

GSM8K_LORA_DIR = Path("/home/abhiram/NOVA-3/sourcecode/nova_gsm8k_cot_lora")


def select_z3_majority_answer(
    candidates: List[str],
    gatekeeper: ConstitutionalZ3Gatekeeper,
    tol: float = 1e-3,
    min_votes: int = 1,
    weights: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Filters K candidate DSL outputs strictly through ConstitutionalZ3Gatekeeper,
    clusters verified unique solutions within `tol`, and returns the winning majority vote.
    """
    clusters: List[Dict[str, Any]] = []
    all_verified_answers: List[float] = []
    cand_weights = weights if weights is not None else [1.0] * len(candidates)

    for idx, cand in enumerate(candidates):
        st, ans, sol, _reason = verify_gsm8k_dsl(cand, gatekeeper)
        if st != "VERIFIED_UNIQUE_SAFE" or ans is None or not math.isfinite(ans):
            continue
        all_verified_answers.append(ans)
        w = float(cand_weights[idx]) if idx < len(cand_weights) else 1.0
        placed = False
        for cl in clusters:
            if abs(cl["answer"] - ans) <= tol:
                cl["votes"] += 1
                cl["score"] += w
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "answer": ans,
                    "votes": 1,
                    "score": w,
                    "first_idx": idx,
                    "dsl": cand,
                    "solution": sol,
                }
            )

    if not clusters:
        return {
            "ok": False,
            "answer": None,
            "votes": 0,
            "score": 0.0,
            "valid_count": 0,
            "total_candidates": len(candidates),
            "dsl": None,
            "solution": None,
            "all_verified_answers": [],
        }

    # Highest weighted score -> highest raw votes -> earliest candidate (greedy preference on ties)
    clusters.sort(key=lambda c: (-c["score"], -c["votes"], c["first_idx"]))
    best = clusters[0]
    ok = best["votes"] >= min_votes
    return {
        "ok": ok,
        "answer": best["answer"] if ok else None,
        "raw_best_answer": best["answer"],
        "votes": best["votes"],
        "score": best["score"],
        "valid_count": len(all_verified_answers),
        "total_candidates": len(candidates),
        "dsl": best["dsl"],
        "solution": best["solution"],
        "all_verified_answers": all_verified_answers,
    }


@torch.no_grad()
def batch_sample_candidates(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    num_samples: int,
    max_new_tokens: int,
    device: str,
    batch_size: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 42,
) -> List[List[str]]:
    """Generates `num_samples` stochastic completions per prompt cleanly inside VRAM limits."""
    if num_samples <= 0:
        return [[] for _ in prompts]
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    torch.manual_seed(seed)
    per_prompt: List[List[str]] = [[] for _ in prompts]
    # Keep total sequences per generate call bounded (<= batch_size)
    prompts_per_call = max(1, batch_size // num_samples)
    for start in range(0, len(prompts), prompts_per_call):
        sub = prompts[start : start + prompts_per_call]
        inp = tokenizer(sub, return_tensors="pt", padding=True).to(device)
        out_ids = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=num_samples,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        in_len = inp.input_ids.shape[1]
        for p_offset in range(len(sub)):
            chunk = out_ids[p_offset * num_samples : (p_offset + 1) * num_samples]
            for row in chunk:
                per_prompt[start + p_offset].append(
                    tokenizer.decode(row[in_len:], skip_special_tokens=True).strip()
                )
        del inp, out_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return per_prompt


def run_passk_gsm8k_benchmark(limit: int = 50, cache_path: Optional[Path] = None) -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [json.loads(line) for line in GSM8K_PATH.read_text(encoding="utf-8").splitlines()[:limit]]
    problems = [(r["question"], extract_gsm8k_gold(r["answer"])) for r in rows]
    N = len(problems)
    gatekeeper = ConstitutionalZ3Gatekeeper(max_resource_cap=100_000_000, min_var_bound=0, domain="real")

    print("=" * 106)
    print(f"🎲 TEST-TIME COMPUTE SCALING: Z3-FILTERED PASS@K MAJORITY VOTING ON PUBLIC GSM8K (N={N})")
    print("=" * 106)

    if cache_path and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        greedy_05 = cached["greedy_05"]
        cands_05 = cached["cands_05"]
        prose_15_nums = cached["prose_15_nums"]
        greedy_15 = cached["greedy_15"]
        cands_15 = cached["cands_15"]
        print(f"[*] Loaded cached completions from {cache_path}.", flush=True)
    else:
        partial_cache: Dict[str, Any] = {}
        if cache_path and cache_path.with_suffix(".partial.json").exists():
            partial_cache = json.loads(cache_path.with_suffix(".partial.json").read_text(encoding="utf-8"))

        def _save_partial() -> None:
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.with_suffix(".partial.json").write_text(json.dumps(partial_cache), encoding="utf-8")

        if "greedy_05" in partial_cache and "cands_05" in partial_cache:
            greedy_05 = partial_cache["greedy_05"]
            cands_05 = partial_cache["cands_05"]
            print("[1/4] Reused partial 0.5B GSM8K-LoRA K=8 cache.", flush=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
            base_05 = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float16 if device == "cuda" else torch.float32
            ).to(device).eval()

            cot_prompts_05 = [
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": COT_DSL_SYS}, {"role": "user", "content": q}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q, _ in problems
            ]

            model_05 = PeftModel.from_pretrained(base_05, str(GSM8K_LORA_DIR)).eval()
            print("[1/4] 0.5B GSM8K-LoRA Pass@1 Greedy + 7 Stochastic Samples (K=8, N=50)...", flush=True)
            t_s = time.perf_counter()
            greedy_05 = batch_generate(model_05, tokenizer, cot_prompts_05, max_new_tokens=220, device=device, batch_size=10)
            samp_05 = batch_sample_candidates(
                model_05, tokenizer, cot_prompts_05, num_samples=7, max_new_tokens=220, device=device, batch_size=14
            )
            cands_05 = [[g] + s for g, s in zip(greedy_05, samp_05)]
            print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!", flush=True)
            partial_cache["greedy_05"] = greedy_05
            partial_cache["cands_05"] = cands_05
            _save_partial()

            del model_05, base_05
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        engine_15 = NovaSmartEngine()
        prose_prompts_15 = [
            engine_15.tokenizer.apply_chat_template(
                [{"role": "system", "content": "Solve step by step concisely. End your answer with #### <number>."}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q, _ in problems
        ]
        cot_prompts_15 = [
            engine_15.tokenizer.apply_chat_template(
                [{"role": "system", "content": COT_DSL_SYS}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q, _ in problems
        ]

        if "prose_15_nums" in partial_cache:
            prose_15_nums = partial_cache["prose_15_nums"]
            print("[2/4] Reused partial 1.5B Prose cache.", flush=True)
        else:
            print("[2/4] 1.5B Split-VRAM Prose Baseline (batch_size=4, N=50)...", flush=True)
            t_s = time.perf_counter()
            prose_15 = batch_generate(engine_15.model, engine_15.tokenizer, prose_prompts_15, max_new_tokens=200, device="cpu", batch_size=4)
            prose_15_nums = [extract_prose_final_number(t) for t in prose_15]
            print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!", flush=True)
            partial_cache["prose_15_nums"] = prose_15_nums
            _save_partial()

        if "greedy_15" in partial_cache:
            greedy_15 = partial_cache["greedy_15"]
            print("[3/4] Reused partial 1.5B Greedy cache.", flush=True)
        else:
            print("[3/4] 1.5B Split-VRAM CoT-to-DSL Greedy Pass@1 (batch_size=2, N=50)...", flush=True)
            t_s = time.perf_counter()
            greedy_15 = batch_generate(engine_15.model, engine_15.tokenizer, cot_prompts_15, max_new_tokens=200, device="cpu", batch_size=2)
            print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!", flush=True)
            partial_cache["greedy_15"] = greedy_15
            _save_partial()

        if "samp_15_a" in partial_cache:
            samp_15_a = partial_cache["samp_15_a"]
            print("[4/4a] Reused partial 1.5B sampling batch A.", flush=True)
        else:
            print("[4/4a] 1.5B Split-VRAM CoT-to-DSL Stochastic Sampling A (2 samples/problem, N=50)...", flush=True)
            t_s = time.perf_counter()
            samp_15_a = batch_sample_candidates(
                engine_15.model, engine_15.tokenizer, cot_prompts_15, num_samples=2, max_new_tokens=200, device="cpu", batch_size=2, temperature=0.65, seed=42
            )
            print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!", flush=True)
            partial_cache["samp_15_a"] = samp_15_a
            _save_partial()

        print("[4/4b] 1.5B Split-VRAM CoT-to-DSL Stochastic Sampling B (2 samples/problem, N=50)...", flush=True)
        t_s = time.perf_counter()
        samp_15_b = batch_sample_candidates(
            engine_15.model, engine_15.tokenizer, cot_prompts_15, num_samples=2, max_new_tokens=200, device="cpu", batch_size=2, temperature=0.80, seed=43
        )
        cands_15 = [[g] + a + b for g, a, b in zip(greedy_15, samp_15_a, samp_15_b)]
        print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!", flush=True)

        engine_15.model.to("cpu")
        del engine_15
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "greedy_05": greedy_05,
                        "cands_05": cands_05,
                        "prose_15_nums": prose_15_nums,
                        "greedy_15": greedy_15,
                        "cands_15": cands_15,
                    }
                ),
                encoding="utf-8",
            )

    arms = [
        "1. 0.5B GSM8K-LoRA Pass@1 (Greedy)",
        "2. 0.5B GSM8K-LoRA Majority@8 (Z3)",
        "3. 0.5B GSM8K-LoRA Quorum@8 (Votes>=2)",
        "4. 0.5B LoRA Oracle Pass@8 (Any OK)",
        "5. Raw 1.5B Prose (Unverified)",
        "6. 1.5B CoT-to-DSL Pass@1 (Greedy Z3)",
        "7. 1.5B CoT-to-DSL Majority@5 (Z3)",
        "8. 1.5B CoT-to-DSL Quorum@5 (Votes>=2)",
        "9. 1.5B Maj@5 == Prose Consensus",
        "10. 1.5B Oracle Pass@5 (Any OK)",
        "11. Cross-Model Ensemble (0.5B@8 + 1.5B@5)",
    ]
    stats = {k: {"correct": 0, "wrong": 0, "abstain": 0} for k in arms}

    def _record(arm: str, pred: Optional[float], gold: float) -> None:
        if pred is None:
            stats[arm]["abstain"] += 1
        elif abs(pred - gold) < 1e-3:
            stats[arm]["correct"] += 1
        else:
            stats[arm]["wrong"] += 1

    for idx, (_, gold) in enumerate(problems):
        # 0.5B Pass@1, Majority@8, Quorum@8, Oracle@8
        r05_1 = select_z3_majority_answer([greedy_05[idx]], gatekeeper)
        r05_8 = select_z3_majority_answer(cands_05[idx], gatekeeper)
        _record(arms[0], r05_1["answer"], gold)
        _record(arms[1], r05_8["answer"], gold)
        _record(arms[2], r05_8["answer"] if r05_8["votes"] >= 2 else None, gold)
        any_05 = next((a for a in r05_8["all_verified_answers"] if abs(a - gold) < 1e-3), None)
        _record(arms[3], any_05 if r05_8["valid_count"] > 0 and any_05 is not None else None, gold)

        # 1.5B Prose, Pass@1, Majority@5, Quorum@5, Maj==Prose Consensus, Oracle@5
        p15 = prose_15_nums[idx]
        _record(arms[4], p15, gold)
        r15_1 = select_z3_majority_answer([greedy_15[idx]], gatekeeper)
        r15_5 = select_z3_majority_answer(cands_15[idx], gatekeeper)
        _record(arms[5], r15_1["answer"], gold)
        _record(arms[6], r15_5["answer"], gold)
        _record(arms[7], r15_5["answer"] if r15_5["votes"] >= 2 else None, gold)
        cons_ans = r15_5["answer"] if (r15_5["answer"] is not None and p15 is not None and abs(r15_5["answer"] - p15) <= 1e-2) else None
        _record(arms[8], cons_ans, gold)
        any_15 = next((a for a in r15_5["all_verified_answers"] if abs(a - gold) < 1e-3), None)
        _record(arms[9], any_15 if r15_5["valid_count"] > 0 and any_15 is not None else None, gold)

        # Cross-model weighted Z3 vote (1.5B weight 1.5x vs 0.5B LoRA weight 1.0x)
        merged_cands = cands_15[idx] + cands_05[idx]
        merged_weights = [1.5] * len(cands_15[idx]) + [1.0] * len(cands_05[idx])
        r_ens = select_z3_majority_answer(merged_cands, gatekeeper, weights=merged_weights)
        _record(arms[10], r_ens["answer"], gold)

    print("\n" + "=" * 106)
    print(f"📊 PASS@K TEST-TIME COMPUTE SCORECARD ON GSM8K (N={N} | TOTAL TIME {time.perf_counter() - t0:.1f}s)")
    print("=" * 106)
    for arm in arms:
        c, w, a = stats[arm]["correct"], stats[arm]["wrong"], stats[arm]["abstain"]
        lo, hi = wilson_ci(c, N)
        print(
            f"  • {arm:42s} | Correct: {c:2d}/{N} ({100*c/N:5.1f}%, CI [{lo:4.1f}%, {hi:5.1f}%]) "
            f"| Wrong: {w:2d}/{N} ({100*w/N:4.1f}%) | Abstained: {a:2d}/{N} ({100*a/N:4.1f}%)"
        )
    print("=" * 106)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="NOVA-3 Pass@K Z3 Majority Voting GSM8K Eval")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--cache-file", type=str, default=None)
    args = parser.parse_args()
    run_passk_gsm8k_benchmark(
        limit=args.limit,
        cache_path=Path(args.cache_file) if args.cache_file else None,
    )
