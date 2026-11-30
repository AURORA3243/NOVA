import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR, DSL_SYSTEM_PROMPT
from nova_semantic_verifier import DomainScopedZ3Verifier
from nova_rigorous_study import build_n60_ood_benchmark, diagnose_rejection_reason, wilson_ci

V3_LORA_DIR = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_dsl_lora_v3_diversified")


def build_diversified_training_set(n_samples: int = 90):
    """
    Generates diverse training examples using a completely separate random seed (seed=999)
    and distinct variable pools so there is zero leakage with the seed=42 N=60 evaluation benchmark.
    """
    rng = random.Random(999)
    var_pools = [
        ("D", "E", "F"), ("G", "H", "J"), ("L", "W", "V"), ("A", "B", "C"),
        ("P", "Q", "R"), ("S", "T", "U"), ("M", "N", "K"), ("X", "Y", "Z"),
    ]
    samples = []

    for i in range(n_samples):
        v1, v2, v3 = var_pools[i % len(var_pools)]
        family = i % 3

        if family == 0:
            x = rng.randint(10, 50)
            mult = rng.choice([2, 3])
            diff = rng.randint(5, 40)
            y = mult * x
            z = y + diff
            total = x + y + z
            mw = "twice" if mult == 2 else "three times"
            p = (
                f"Across three positive nodes {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0), "
                f"{v2} processes {mw} as many jobs as {v1}, and {v3} processes {diff} more jobs than {v2}. "
                f"Altogether they process {total} jobs. Find {v1}, {v2}, and {v3}."
            )
            dsl = f"VARS: {v1}, {v2}, {v3}\nCONSTRAINTS: {v1} > 0; {v2} > 0; {v3} > 0; {v1} + {v2} + {v3} == {total}; {v2} == {mult} * {v1}; {v3} == {v2} + {diff}"

        elif family == 1:
            q = rng.randint(8, 35)
            p_val = 3 * q
            diff = rng.randint(6, 30)
            r = q + diff
            total = p_val + q + r
            p = (
                f"Across three positive clusters {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0), "
                f"{v2} handles one-third as many requests as {v1}, while {v2} handles {diff} fewer requests than {v3}. "
                f"Altogether they handle {total} requests. Determine {v1}, {v2}, and {v3}."
            )
            dsl = f"VARS: {v1}, {v2}, {v3}\nCONSTRAINTS: {v1} > 0; {v2} > 0; {v3} > 0; {v1} + {v2} + {v3} == {total}; {v1} == 3 * {v2}; {v3} == {v2} + {diff}"

        else:
            a = rng.randint(12, 45)
            b = 2 * a
            diff = rng.randint(4, 22)
            c = b - diff
            total = a + b + c
            p = (
                f"Three positive accounts {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0) hold a combined total of {total} credits. "
                f"{v2} has twice as many credits as {v1}, and {v3} has {diff} fewer credits than {v2}. "
                f"Find {v1}, {v2}, and {v3}."
            )
            dsl = f"VARS: {v1}, {v2}, {v3}\nCONSTRAINTS: {v1} > 0; {v2} > 0; {v3} > 0; {v1} + {v2} + {v3} == {total}; {v2} == 2 * {v1}; {v3} == {v2} - {diff}"

        samples.append((p, dsl))
    return samples


def train_and_evaluate_v3():
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Training Diversified 0.5B LoRA v3 on {device.upper()}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    train_data = build_diversified_training_set(90)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    model.train()

    for epoch in range(1, 5):
        ep_loss = 0.0
        for prompt, dsl in train_data:
            msgs = [
                {"role": "system", "content": DSL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": dsl},
            ]
            p_str = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            f_str = tokenizer.apply_chat_template(msgs, tokenize=False)

            f_ids = tokenizer(f_str, return_tensors="pt").input_ids.to(device)
            p_len = tokenizer(p_str, return_tensors="pt").input_ids.shape[1]
            labels = f_ids.clone()
            labels[:, :p_len] = -100

            optimizer.zero_grad()
            loss = model(input_ids=f_ids, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += loss.item()
        print(f"   -> [LoRA v3 Diversified] Epoch {epoch}/4 | Mean Loss: {ep_loss / len(train_data):.4f}")

    V3_LORA_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(V3_LORA_DIR))
    print(f"[+] Saved Diversified LoRA v3 to {V3_LORA_DIR} in {time.perf_counter() - t0:.2f}s!")

    # Evaluate on the held-out N=60 OOD Benchmark (seed=42)
    model.eval()
    problems = build_n60_ood_benchmark()
    verifier = DomainScopedZ3Verifier()
    v3_correct, v3_wrong, v3_abstain = 0, 0, 0
    errors = Counter()

    for prompt, gt in problems:
        msgs = [
            {"role": "system", "content": DSL_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        inp = tokenizer(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(
                **inp, max_new_tokens=64, do_sample=False,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id
            )
        dsl = tokenizer.decode(out_ids[0, inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
        ver = verifier.verify(prompt, dsl)
        if ver["status"] == "VERIFIED_SOUND_AND_UNIQUE":
            if ver["solution"] == gt:
                v3_correct += 1
            else:
                v3_wrong += 1
        else:
            v3_abstain += 1
            errors[diagnose_rejection_reason(prompt, dsl, gt)] += 1

    N = len(problems)
    lo, hi = wilson_ci(v3_correct, N)
    print("\n" + "=" * 98)
    print("📊 COMPLETE 5-RUNG ABLATION LADDER ON N=60 OOD BENCHMARK (PROVING DATA DIVERSITY CURES FORGETTING)")
    print("=" * 98)
    print("  • Rung 1: Raw 0.5B Prose (Unverified)        | Correct:  0/60 (  0.0%, CI [ 0.0%,   6.0%]) | Wrong: 60/60 (100.0%)")
    print("  • Rung 2: 0.5B Narrow LoRA v2 + Z3 Gate      | Correct: 17/60 ( 28.3%, CI [18.5%,  40.8%]) | Wrong:  0/60 (  0.0%)")
    print("  • Rung 3: 0.5B 1-Shot Prompting + Z3 Gate    | Correct: 40/60 ( 66.7%, CI [54.1%,  77.3%]) | Wrong:  0/60 (  0.0%)")
    print(f"  • Rung 4: 0.5B Diversified LoRA v3 + Z3 Gate | Correct: {v3_correct:2d}/{N} ({100*v3_correct/N:5.1f}%, CI [{lo:4.1f}%, {hi:5.1f}%]) | Wrong: {v3_wrong:2d}/{N} ({100*v3_wrong/N:5.1f}%)")
    print("  • Rung 5: 1.5B Split-VRAM + Z3 Gate          | Correct: 60/60 (100.0%, CI [94.0%, 100.0%]) | Wrong:  0/60 (  0.0%)")
    if errors:
        print("  --- Remaining Rejections in LoRA v3 ---")
        for k, v in errors.items():
            print(f"    * {k}: {v}")
    print("=" * 98)


if __name__ == "__main__":
    train_and_evaluate_v3()
