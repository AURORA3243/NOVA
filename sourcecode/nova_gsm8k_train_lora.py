import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from peft import LoraConfig, PeftModel, get_peft_model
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

GSM8K_TRAIN_PATH = Path("/home/abhiram/NOVA-3/NOVA-datacodes/gsm8k_train.jsonl")
VERIFIED_SFT_PATH = Path("/home/abhiram/NOVA-3/NOVA-datacodes/gsm8k_verified_sft.jsonl")
GSM8K_LORA_DIR = Path("/home/abhiram/NOVA-3/sourcecode/nova_gsm8k_cot_lora")


def load_disjoint_train_slice(limit: int = 160) -> List[Tuple[str, float]]:
    """Loads GSM8K train questions while asserting zero overlap with gsm8k_test.jsonl."""
    test_questions = {
        json.loads(line)["question"].strip()
        for line in GSM8K_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    rows: List[Tuple[str, float]] = []
    for line in GSM8K_TRAIN_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        q = obj["question"].strip()
        assert q not in test_questions, f"Split leakage detected: {q[:60]}"
        rows.append((q, extract_gsm8k_gold(obj["answer"])))
        if len(rows) >= limit:
            break
    return rows


def distill_z3_verified_gsm8k_train(
    train_limit_05b: int = 450,
    train_limit_15b: int = 0,
) -> List[Dict[str, str]]:
    """Generates candidate CoT-to-DSL trajectories on gsm8k_train and keeps Z3+Gold exact matches."""
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_problems = load_disjoint_train_slice(limit=train_limit_05b)
    gatekeeper = ConstitutionalZ3Gatekeeper(max_resource_cap=100_000_000, min_var_bound=0, domain="real")

    # Preserve any previously verified trajectories from gsm8k_train (e.g., 1.5B teacher outputs)
    solved_by_q: Dict[str, Dict[str, str]] = {}
    if VERIFIED_SFT_PATH.exists():
        for line in VERIFIED_SFT_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                solved_by_q[rec["question"]] = rec

    pending_problems = [(q, gold) for q, gold in train_problems if q not in solved_by_q]
    if not pending_problems:
        return list(solved_by_q.values())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    model_05b = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()

    prompts_05 = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": COT_DSL_SYS}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q, _ in pending_problems
    ]

    print(
        f"[1/4] Distilling 0.5B Greedy + Sampled CoT-to-DSL on {len(pending_problems)} new GSM8K-Train problems "
        f"(seeded with {len(solved_by_q)})...",
        flush=True,
    )
    greedy_outs = batch_generate(model_05b, tokenizer, prompts_05, max_new_tokens=220, device=device, batch_size=16)

    # Sampled pass on remaining unsolved train problems
    unsat_indices: List[int] = []
    for idx, ((q, gold), raw) in enumerate(zip(pending_problems, greedy_outs)):
        st, ans, _, _ = verify_gsm8k_dsl(raw, gatekeeper)
        if st == "VERIFIED_UNIQUE_SAFE" and ans is not None and abs(ans - gold) < 1e-3:
            solved_by_q[q] = {"question": q, "assistant": raw, "source": "0.5B_greedy"}
        else:
            unsat_indices.append(idx)

    if unsat_indices:
        tokenizer.padding_side = "left"
        torch.manual_seed(42)
        samp_prompts = [prompts_05[i] for i in unsat_indices]
        for start in range(0, len(samp_prompts), 16):
            batch_p = samp_prompts[start : start + 16]
            batch_i = unsat_indices[start : start + 16]
            inp = tokenizer(batch_p, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                out_ids = model_05b.generate(
                    **inp,
                    max_new_tokens=220,
                    do_sample=True,
                    temperature=0.65,
                    top_p=0.9,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.eos_token_id,
                )
            in_len = inp.input_ids.shape[1]
            for row, orig_idx in zip(out_ids, batch_i):
                q, gold = pending_problems[orig_idx]
                raw_s = tokenizer.decode(row[in_len:], skip_special_tokens=True).strip()
                st, ans, _, _ = verify_gsm8k_dsl(raw_s, gatekeeper)
                if st == "VERIFIED_UNIQUE_SAFE" and ans is not None and abs(ans - gold) < 1e-3:
                    solved_by_q[q] = {"question": q, "assistant": raw_s, "source": "0.5B_sampled"}
            del inp, out_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    del model_05b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Teacher distillation via 1.5B Split-VRAM on train problems still unsolved by 0.5B
    remaining_for_teacher = (
        [(q, gold) for q, gold in train_problems if q not in solved_by_q][:train_limit_15b]
        if train_limit_15b > 0
        else []
    )
    print(
        f"      -> 0.5B total solved: {len(solved_by_q)}/{len(train_problems)}. "
        f"Teacher limit={train_limit_15b} ({len(remaining_for_teacher)} queued).",
        flush=True,
    )
    if remaining_for_teacher:
        engine_15b = NovaSmartEngine()
        t_prompts = [
            engine_15b.tokenizer.apply_chat_template(
                [{"role": "system", "content": COT_DSL_SYS}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q, _ in remaining_for_teacher
        ]
        t_outs = batch_generate(
            engine_15b.model, engine_15b.tokenizer, t_prompts, max_new_tokens=220, device="cpu", batch_size=1
        )
        for (q, gold), raw_t in zip(remaining_for_teacher, t_outs):
            st, ans, _, _ = verify_gsm8k_dsl(raw_t, gatekeeper)
            if st == "VERIFIED_UNIQUE_SAFE" and ans is not None and abs(ans - gold) < 1e-3:
                solved_by_q[q] = {"question": q, "assistant": raw_t, "source": "1.5B_teacher"}
        engine_15b.model.to("cpu")
        del engine_15b
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    records = list(solved_by_q.values())
    VERIFIED_SFT_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    print(
        f"      -> Saved {len(records)} Z3+Gold verified CoT-to-DSL trajectories to {VERIFIED_SFT_PATH} in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return records


def train_gsm8k_lora(records: List[Dict[str, str]], epochs: int = 4, lr: float = 8e-5, batch_size: int = 4) -> List[float]:
    """Mixed-precision LoRA SFT on Z3+Gold-verified GSM8K-train trajectories (bfloat16 base + float32 LoRA)."""
    import random

    shuffled_records = records[:]
    random.Random(42).shuffle(shuffled_records)
    records = shuffled_records
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        cache_dir=WEIGHTS_DIR,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    losses: List[float] = []

    print(f"[2/4] Training Mixed-Precision 0.5B GSM8K LoRA on {len(records)} trajectories ({epochs} epochs)...", flush=True)
    model.train()
    for ep in range(1, epochs + 1):
        ep_loss = 0.0
        optimizer.zero_grad()
        for idx, rec in enumerate(records, 1):
            msgs = [
                {"role": "system", "content": COT_DSL_SYS},
                {"role": "user", "content": rec["question"]},
                {"role": "assistant", "content": rec["assistant"]},
            ]
            p_str = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            f_str = tokenizer.apply_chat_template(msgs, tokenize=False)
            f_ids = tokenizer(f_str, return_tensors="pt").input_ids.to(device)
            p_len = tokenizer(p_str, return_tensors="pt").input_ids.shape[1]
            labels = f_ids.clone()
            labels[:, :p_len] = -100

            loss = model(input_ids=f_ids, labels=labels).loss
            (loss / batch_size).backward()
            ep_loss += float(loss.item())
            if idx % batch_size == 0 or idx == len(records):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
        avg_l = ep_loss / max(1, len(records))
        losses.append(avg_l)
        print(f"      Epoch {ep}/{epochs}: loss={avg_l:.4f}", flush=True)

    GSM8K_LORA_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(GSM8K_LORA_DIR))
    del model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return losses


def evaluate_lora_on_gsm8k_test(limit: int = 50):
    """Evaluates 0.5B Base vs 0.5B GSM8K-LoRA + Z3 Retry on untouched gsm8k_test.jsonl."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [json.loads(line) for line in GSM8K_PATH.read_text(encoding="utf-8").splitlines()[:limit]]
    problems = [(r["question"], extract_gsm8k_gold(r["answer"])) for r in rows]
    N = len(problems)
    gatekeeper = ConstitutionalZ3Gatekeeper(max_resource_cap=100_000_000, min_var_bound=0, domain="real")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": COT_DSL_SYS}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q, _ in problems
    ]

    print(f"[3/4] Evaluating 0.5B Base vs 0.5B GSM8K-LoRA + Consensus on N={N} Blind gsm8k_test.jsonl...", flush=True)
    prose_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": "Solve step by step concisely. End your answer with #### <number>."}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q, _ in problems
    ]
    prose_outs = batch_generate(base_model, tokenizer, prose_prompts, max_new_tokens=220, device=device, batch_size=10)
    prose_nums = [extract_prose_final_number(t) for t in prose_outs]
    base_outs = batch_generate(base_model, tokenizer, prompts, max_new_tokens=220, device=device, batch_size=10)

    lora_model = PeftModel.from_pretrained(base_model, str(GSM8K_LORA_DIR)).eval()
    lora_outs = batch_generate(lora_model, tokenizer, prompts, max_new_tokens=220, device=device, batch_size=10)

    # Pass-2 crisp retry on LoRA failures
    retry_indices, retry_prompts = [], []
    pass1_res = []
    for idx, ((q, _), raw) in enumerate(zip(problems, lora_outs)):
        st, ans, _, reason = verify_gsm8k_dsl(raw, gatekeeper)
        pass1_res.append((st, ans))
        if st != "VERIFIED_UNIQUE_SAFE":
            retry_indices.append(idx)
            fb = f"{q}\n\n[Previous DSL rejected by Z3 ({st}): {reason}]\nFix the variable declarations and equations so all constraints are valid, unique, and solve for ANS."
            retry_prompts.append(
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": COT_DSL_SYS}, {"role": "user", "content": fb}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    retried_map = {}
    if retry_prompts:
        print(f"[4/4] Running Z3-Feedback Retry on {len(retry_indices)} 0.5B LoRA failures...", flush=True)
        r_outs = batch_generate(lora_model, tokenizer, retry_prompts, max_new_tokens=220, device=device, batch_size=10)
        for idx, raw_r in zip(retry_indices, r_outs):
            st_r, ans_r, _, _ = verify_gsm8k_dsl(raw_r, gatekeeper)
            retried_map[idx] = (st_r, ans_r)

    def _tally(outs_or_res, pre_parsed=False):
        c = w = a = 0
        for idx, (_, gold) in enumerate(problems):
            if pre_parsed:
                st, ans = outs_or_res[idx]
            else:
                st, ans, _, _ = verify_gsm8k_dsl(outs_or_res[idx], gatekeeper)
            if st == "VERIFIED_UNIQUE_SAFE" and ans is not None:
                if abs(ans - gold) < 1e-3:
                    c += 1
                else:
                    w += 1
            else:
                a += 1
        return c, w, a

    lora_retry_res = [
        retried_map[idx] if (pass1_res[idx][0] != "VERIFIED_UNIQUE_SAFE" and idx in retried_map) else pass1_res[idx]
        for idx in range(N)
    ]

    def _tally_consensus():
        c = w = a = 0
        for idx, (_, gold) in enumerate(problems):
            st, ans = lora_retry_res[idx]
            pn = prose_nums[idx]
            if st == "VERIFIED_UNIQUE_SAFE" and ans is not None and pn is not None and abs(ans - pn) <= 1e-2:
                if abs(ans - gold) < 1e-3:
                    c += 1
                else:
                    w += 1
            else:
                a += 1
        return c, w, a

    print("\n" + "=" * 98)
    print(f"🎓 Z3-FILTERED GSM8K-TRAIN LORA EVALUATION (N={N} STRICTLY BLIND gsm8k_test.jsonl)")
    print("=" * 98)
    for label, res_tuple in [
        ("0.5B Base CoT-to-DSL + Z3", _tally(base_outs)),
        ("0.5B GSM8K-LoRA + Z3", _tally(pass1_res, pre_parsed=True)),
        ("0.5B GSM8K-LoRA + Z3 Retry", _tally(lora_retry_res, pre_parsed=True)),
        ("0.5B LoRA (Z3==Prose Consensus)", _tally_consensus()),
    ]:
        c, w, a = res_tuple
        lo, hi = wilson_ci(c, N)
        print(
            f"  • {label:28s} | Correct: {c:2d}/{N} ({100*c/N:5.1f}%, CI [{lo:4.1f}%, {hi:5.1f}%]) "
            f"| Verified-Wrong: {w:2d}/{N} ({100*w/N:4.1f}%) | Abstained: {a:2d}/{N} ({100*a/N:4.1f}%)"
        )
    print("=" * 98)


if __name__ == "__main__":
    import sys

    if VERIFIED_SFT_PATH.exists() and "--train-only" in sys.argv:
        recs = [json.loads(line) for line in VERIFIED_SFT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"[1/4] Reusing {len(recs)} cached Z3+Gold verified trajectories from {VERIFIED_SFT_PATH}.", flush=True)
    else:
        recs = distill_z3_verified_gsm8k_train(train_limit_05b=450, train_limit_15b=0)
    train_gsm8k_lora(recs, epochs=4, lr=8e-5, batch_size=4)
    evaluate_lora_on_gsm8k_test(limit=50)
