import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR
from nova_autonomous_evolution import Z3GraphOfThoughtsEngine
from nova_gatekeeper import ConstitutionalZ3Gatekeeper
from nova_gpu_brain import NovaSmartEngine

GSM8K_PATH = Path("/home/abhiram/NOVA-3/NOVA-datacodes/gsm8k_test.jsonl")


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + (z ** 2) / n
    center = (p + (z ** 2) / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) / n) + ((z ** 2) / (4 * (n ** 2))))) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def extract_gsm8k_gold(answer_str: str) -> float:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", answer_str)
    if not m:
        raise ValueError(f"Could not parse GSM8K gold answer: {answer_str!r}")
    return float(m.group(1).replace(",", ""))


def extract_prose_final_number(text: str) -> Optional[float]:
    m = re.search(r"####\s*\$?([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return float(m.group(1).replace(",", ""))
    clean = re.sub(r"[\*\_\\\(\)\[\]\$]", " ", text)
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", clean)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def _extract_dsl_block(raw_text: str) -> str:
    """Extracts the final VARS:/CONSTRAINTS: block cleanly, ignoring prose Plan text and LaTeX delimiters."""
    # Pre-strip LaTeX math wrappers and \text{...} without disturbing prose punctuation
    pre = raw_text.replace("\\left", "").replace("\\right", "")
    pre = re.sub(r"\\text\{([A-Za-z0-9_\s]+)\}", lambda m: m.group(1).strip().replace(" ", "_"), pre)
    pre = pre.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")

    lines = [ln.strip() for ln in pre.splitlines() if ln.strip()]
    vars_lines: List[str] = []
    cons_lines: List[str] = []
    ans_binding: Optional[str] = None
    in_vars = False
    in_cons = False
    for ln in lines:
        up = ln.upper()
        if up.startswith("VARS:"):
            rest = ln.split(":", 1)[1].strip()
            vars_lines = [rest] if rest else []
            in_vars = True
            in_cons = False
        elif re.match(r"^CONSTRAINTS?\s*:", up):
            rest = ln.split(":", 1)[1].strip()
            cons_lines = [rest] if (rest and rest.upper() != "NONE") else []
            in_vars = False
            in_cons = True
        elif up.startswith("ANS:"):
            cand_ans = ln.split(":", 1)[1].strip()
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", cand_ans) and cand_ans.upper() not in ("NONE", "LET'S", "CALCULATE"):
                ans_binding = cand_ans
            elif re.match(r"^[-+]?\d[\d,]*(?:\.\d+)?$", cand_ans):
                ans_binding = cand_ans.replace(",", "")
            in_vars = False
            in_cons = False
        elif in_vars and not up.startswith(("PLAN:", "ANSWER:", "NOTE:", "FINAL", "EXTRA:")):
            vars_lines.append(ln)
        elif in_cons:
            if any(op in ln for op in ("==", "!=", "<=", ">=", "<", ">", "=")) and not up.startswith(
                ("PLAN:", "ANSWER:", "NOTE:", "FINAL", "EXTRA:")
            ):
                cons_lines.append(ln)
            else:
                in_cons = False

    if cons_lines:
        cons_joined = "; ".join(c for c in cons_lines if c)
        if ans_binding and not re.search(r"\bANS\b", cons_joined):
            cons_joined = f"{cons_joined}; ANS == {ans_binding}"
        if vars_lines:
            vars_joined = ", ".join(v.strip(",") for vl in vars_lines for v in vl.split(",") if v.strip(", "))
            return f"VARS: {vars_joined}\nCONSTRAINTS: {cons_joined}"
        return f"CONSTRAINTS: {cons_joined}"
    return raw_text.strip()


def _repair_gsm8k_dsl(dsl_text: str) -> List[str]:
    """Generates clean repair candidates (syntax normalization, unused-var pruning, ANS linking)."""
    extracted = _extract_dsl_block(dsl_text)
    clean = Z3GraphOfThoughtsEngine._normalize_syntax(extracted)

    c_m = re.search(r"CONSTRAINTS?\s*:\s*(.+)", clean, flags=re.S | re.IGNORECASE)
    v_m = re.search(r"VARS\s*:\s*([^\n|]+)", clean, flags=re.IGNORECASE)
    candidates: List[str] = []

    if c_m:
        cons_str = c_m.group(1).strip()
        cons_idents = list(dict.fromkeys(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", cons_str)))
        declared = [v.strip() for v in v_m.group(1).split(",") if v.strip()] if v_m else []

        # Merge declared and referenced identifiers so forgotten variables stay flagged for Z3 retry
        merged_vars = list(dict.fromkeys(declared + cons_idents))
        if merged_vars:
            merged_dsl = f"VARS: {', '.join(merged_vars)}\nCONSTRAINTS: {cons_str}"
            candidates.append(merged_dsl)
            v_m = re.search(r"VARS\s*:\s*([^\n|]+)", merged_dsl, flags=re.IGNORECASE)

        # Fallback: bind ANS if declared without an explicit ANS equation (only if no other vars are unconstrained)
        if v_m and "ANS" in [v.strip() for v in v_m.group(1).split(",")] and not re.search(r"\bANS\b", cons_str):
            vars_list = [v.strip() for v in v_m.group(1).split(",") if v.strip()]
            other_vars = [v for v in vars_list if v != "ANS"]
            if other_vars:
                candidates.append(f"VARS: {', '.join(vars_list)}\nCONSTRAINTS: {cons_str}; ANS == {other_vars[-1]}")
            if len(vars_list) >= 2:
                candidates.append(f"VARS: {', '.join(other_vars)}\nCONSTRAINTS: {cons_str}")
    else:
        candidates.append(clean)

    return candidates or [clean]


def verify_gsm8k_dsl(
    dsl_text: str, gatekeeper: ConstitutionalZ3Gatekeeper
) -> Tuple[str, Optional[float], Optional[Dict], str]:
    last_status = "REJECTED_SYNTAX"
    last_reason = "Malformed DSL"
    for cand in _repair_gsm8k_dsl(dsl_text):
        res = gatekeeper.verify_and_solve(cand, require_unique=True, domain="real")
        last_status = res["status"]
        last_reason = res.get("reason", "")
        if last_status == "VERIFIED_UNIQUE_SAFE" and res["solution"]:
            sol = res["solution"]
            if "ANS" in sol:
                return "VERIFIED_UNIQUE_SAFE", float(sol["ANS"]), sol, last_reason
            return "VERIFIED_UNIQUE_SAFE", float(list(sol.values())[-1]), sol, last_reason
    return last_status, None, None, last_reason


@torch.no_grad()
def batch_generate(model, tokenizer, prompts: List[str], max_new_tokens: int, device: str, batch_size: int = 10) -> List[str]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    outputs: List[str] = []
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


def run_gsm8k_benchmark(limit: int = 50):
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [json.loads(line) for line in GSM8K_PATH.read_text(encoding="utf-8").splitlines()[:limit]]
    N = len(rows)
    problems = [(r["question"], extract_gsm8k_gold(r["answer"])) for r in rows]

    print("=" * 102)
    print(f"📚 PUBLIC GSM8K BENCHMARK (FIRST N={N} | PROSE vs CoT-TO-DSL + Z3 REAL GATE + FEEDBACK RETRY)")
    print("=" * 102)

    cot_dsl_sys = (
        "You translate math word problems into formal Z3 equations.\n"
        "First write 2-4 brief Plan lines mapping every sentence to its exact relationship, "
        "then end with EXACTLY these two lines using +, -, *, / and final variable ANS:\n"
        "VARS: <comma-separated uppercase variables ending with ANS>\n"
        "CONSTRAINTS: <semicolon-separated equations>\n\n"
        "Example 1:\n"
        "User: A store starts with 20 apples, sells 5 in the morning and 3 in the afternoon, and charges $3 per remaining apple. How much money does it make?\n"
        "Assistant:\n"
        "Plan: Remaining apples R = 20 - 5 - 3. Total money ANS = R * 3.\n"
        "VARS: R, ANS\n"
        "CONSTRAINTS: R == 20 - 5 - 3; ANS == R * 3\n\n"
        "Example 2:\n"
        "User: A jacket costs $80 and is discounted by 25%, plus $6 shipping. What is the final total?\n"
        "Assistant:\n"
        "Plan: Discounted price D = 80 * (1 - 25 / 100). Final total ANS = D + 6.\n"
        "VARS: D, ANS\n"
        "CONSTRAINTS: D == 80 * (1 - 25 / 100); ANS == D + 6"
    )

    gatekeeper = ConstitutionalZ3Gatekeeper(max_resource_cap=100_000_000, min_var_bound=0, domain="real")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    model_05b = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()

    prose_prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "Solve step by step concisely. End your answer with #### <number>."},
                {"role": "user", "content": q},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q, _ in problems
    ]
    cot_dsl_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": cot_dsl_sys}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q, _ in problems
    ]

    stats = {
        "1. Raw 0.5B Prose (Unverified)": {"correct": 0, "wrong": 0, "abstain": 0},
        "2. 0.5B CoT-to-DSL + Z3 Real": {"correct": 0, "wrong": 0, "abstain": 0},
        "3. Raw 1.5B Split-VRAM Prose": {"correct": 0, "wrong": 0, "abstain": 0},
        "4. 1.5B CoT-to-DSL + Z3 Real": {"correct": 0, "wrong": 0, "abstain": 0},
        "5. 1.5B CoT-to-DSL + Z3 Retry": {"correct": 0, "wrong": 0, "abstain": 0},
        "6. Reconciled Z3 (Audit)": {"correct": 0, "wrong": 0, "abstain": 0},
        "7. Strict Z3==Prose Consensus": {"correct": 0, "wrong": 0, "abstain": 0},
    }

    print("[1/5] Running Batched Raw 0.5B Prose (N=50)...", flush=True)
    t_s = time.perf_counter()
    prose_05 = batch_generate(model_05b, tokenizer, prose_prompts, max_new_tokens=220, device=device, batch_size=10)
    for (_, gold), txt in zip(problems, prose_05):
        pred = extract_prose_final_number(txt)
        if pred is None:
            stats["1. Raw 0.5B Prose (Unverified)"]["abstain"] += 1
        elif abs(pred - gold) < 1e-3:
            stats["1. Raw 0.5B Prose (Unverified)"]["correct"] += 1
        else:
            stats["1. Raw 0.5B Prose (Unverified)"]["wrong"] += 1
    print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!")

    print("[2/5] Running Batched 0.5B CoT-to-DSL + Z3 Real (N=50)...", flush=True)
    t_s = time.perf_counter()
    dsl_05 = batch_generate(model_05b, tokenizer, cot_dsl_prompts, max_new_tokens=220, device=device, batch_size=10)
    for (_, gold), raw_out in zip(problems, dsl_05):
        st, ans, _, _ = verify_gsm8k_dsl(raw_out, gatekeeper)
        if st == "VERIFIED_UNIQUE_SAFE" and ans is not None:
            stats["2. 0.5B CoT-to-DSL + Z3 Real"]["correct" if abs(ans - gold) < 1e-3 else "wrong"] += 1
        else:
            stats["2. 0.5B CoT-to-DSL + Z3 Real"]["abstain"] += 1
    print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!")

    del model_05b
    gc.collect()
    torch.cuda.empty_cache()

    engine_15b = NovaSmartEngine()

    print("[3/5] Running Batched Raw 1.5B Split-VRAM Prose (N=50)...", flush=True)
    t_s = time.perf_counter()
    prose_15 = batch_generate(engine_15b.model, engine_15b.tokenizer, prose_prompts, max_new_tokens=220, device="cpu", batch_size=1)
    prose_15_nums: List[Optional[float]] = []
    for (_, gold), txt in zip(problems, prose_15):
        pred = extract_prose_final_number(txt)
        prose_15_nums.append(pred)
        if pred is None:
            stats["3. Raw 1.5B Split-VRAM Prose"]["abstain"] += 1
        elif abs(pred - gold) < 1e-3:
            stats["3. Raw 1.5B Split-VRAM Prose"]["correct"] += 1
        else:
            stats["3. Raw 1.5B Split-VRAM Prose"]["wrong"] += 1
    print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!")

    print("[4/6] Running Batched 1.5B CoT-to-DSL + Z3 Real (N=50)...", flush=True)
    t_s = time.perf_counter()
    dsl_15 = batch_generate(engine_15b.model, engine_15b.tokenizer, cot_dsl_prompts, max_new_tokens=240, device="cpu", batch_size=1)

    retry_indices: List[int] = []
    retry_prompts: List[str] = []
    first_pass_results: List[Tuple[str, Optional[float]]] = []

    for idx, ((q, gold), raw_out) in enumerate(zip(problems, dsl_15)):
        st, ans, _, reason = verify_gsm8k_dsl(raw_out, gatekeeper)
        first_pass_results.append((st, ans))
        if st == "VERIFIED_UNIQUE_SAFE" and ans is not None:
            stats["4. 1.5B CoT-to-DSL + Z3 Real"]["correct" if abs(ans - gold) < 1e-3 else "wrong"] += 1
        else:
            stats["4. 1.5B CoT-to-DSL + Z3 Real"]["abstain"] += 1
            retry_indices.append(idx)
            fb_prompt = (
                f"{q}\n\n[Previous DSL rejected by Z3 ({st}): {reason}]\n"
                "Fix the variable declarations and equations so all constraints are valid, unique, and solve for ANS."
            )
            retry_prompts.append(
                engine_15b.tokenizer.apply_chat_template(
                    [{"role": "system", "content": cot_dsl_sys}, {"role": "user", "content": fb_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!")

    print(f"[5/6] Running Crisp Z3-Feedback Retry on {len(retry_indices)} Rejected 1.5B Problems...", flush=True)
    t_s = time.perf_counter()
    retried_map: Dict[int, Tuple[str, Optional[float]]] = {}
    if retry_prompts:
        retry_outs = batch_generate(engine_15b.model, engine_15b.tokenizer, retry_prompts, max_new_tokens=240, device="cpu", batch_size=1)
        for idx, raw_r in zip(retry_indices, retry_outs):
            st_r, ans_r, _, _ = verify_gsm8k_dsl(raw_r, gatekeeper)
            retried_map[idx] = (st_r, ans_r)

    final_z3_results: List[Tuple[str, Optional[float]]] = []
    discrepancy_indices: List[int] = []
    discrepancy_prompts: List[str] = []
    for idx, (_, gold) in enumerate(problems):
        st, ans = first_pass_results[idx]
        if st != "VERIFIED_UNIQUE_SAFE" and idx in retried_map:
            st, ans = retried_map[idx]
        final_z3_results.append((st, ans))
        if st == "VERIFIED_UNIQUE_SAFE" and ans is not None:
            stats["5. 1.5B CoT-to-DSL + Z3 Retry"]["correct" if abs(ans - gold) < 1e-3 else "wrong"] += 1
            p_num = prose_15_nums[idx]
            if p_num is not None and abs(ans - p_num) > 1e-2:
                discrepancy_indices.append(idx)
                disc_q = (
                    f"{problems[idx][0]}\n\n"
                    f"[Discrepancy Audit: One solver gave {p_num:g} while your previous Z3 equations solved to {ans:g}.]\n"
                    "Re-read the problem carefully and rewrite VARS: and CONSTRAINTS: making sure no multiplier, percentage, or step is omitted."
                )
                discrepancy_prompts.append(
                    engine_15b.tokenizer.apply_chat_template(
                        [{"role": "system", "content": cot_dsl_sys}, {"role": "user", "content": disc_q}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        else:
            stats["5. 1.5B CoT-to-DSL + Z3 Retry"]["abstain"] += 1
    print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!")

    print(f"[6/6] Running Dual-Path Z3==Prose Audit & Discrepancy Reconciliation ({len(discrepancy_indices)} mismatches)...", flush=True)
    t_s = time.perf_counter()
    disc_map: Dict[int, Tuple[str, Optional[float]]] = {}
    if discrepancy_prompts:
        disc_outs = batch_generate(engine_15b.model, engine_15b.tokenizer, discrepancy_prompts, max_new_tokens=240, device="cpu", batch_size=1)
        for idx, raw_d in zip(discrepancy_indices, disc_outs):
            st_d, ans_d, _, _ = verify_gsm8k_dsl(raw_d, gatekeeper)
            if st_d == "VERIFIED_UNIQUE_SAFE" and ans_d is not None:
                disc_map[idx] = (st_d, ans_d)

    for idx, (_, gold) in enumerate(problems):
        st, ans = disc_map.get(idx, final_z3_results[idx])
        p_num = prose_15_nums[idx]
        if st == "VERIFIED_UNIQUE_SAFE" and ans is not None:
            stats["6. Reconciled Z3 (Audit)"]["correct" if abs(ans - gold) < 1e-3 else "wrong"] += 1
        else:
            stats["6. Reconciled Z3 (Audit)"]["abstain"] += 1
        if st == "VERIFIED_UNIQUE_SAFE" and ans is not None and p_num is not None and abs(ans - p_num) <= 1e-2:
            stats["7. Strict Z3==Prose Consensus"]["correct" if abs(ans - gold) < 1e-3 else "wrong"] += 1
        else:
            stats["7. Strict Z3==Prose Consensus"]["abstain"] += 1
    print(f"      -> Done in {time.perf_counter() - t_s:.1f}s!")

    print("\n" + "=" * 102)
    print(f"📊 PUBLIC GSM8K RESULTS (N={N}, ZERO GSM8K TRAINING DATA, AST-Z3 REAL GATE)")
    print("=" * 102)
    for name, d in stats.items():
        c, w, a = d["correct"], d["wrong"], d["abstain"]
        lo, hi = wilson_ci(c, N)
        print(
            f"  • {name:32s} | Correct: {c:2d}/{N} ({100*c/N:5.1f}%, CI [{lo:4.1f}%, {hi:5.1f}%]) "
            f"| Verified-Wrong: {w:2d}/{N} ({100*w/N:4.1f}%) | Abstained/Unparsed: {a:2d}/{N} ({100*a/N:4.1f}%)"
        )
    print("=" * 102)
    print(f"[+] GSM8K Benchmark Completed in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    run_gsm8k_benchmark(limit=50)
