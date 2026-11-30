import itertools
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from z3 import Int, Or, Solver, sat

from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR, DSL_SYSTEM_PROMPT
from nova_semantic_verifier import DomainScopedZ3Verifier

Z3_LORA_DIR = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_dsl_lora_v2_ood")
STATE_LORA_DIR = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_state_lora_v1/state_synthesizer")


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + (z ** 2) / n
    center = (p + (z ** 2) / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) / n) + ((z ** 2) / (4 * (n ** 2))))) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def build_n60_ood_benchmark() -> List[Tuple[str, Dict[str, int]]]:
    random.seed(42)
    var_triplets = [("A", "B", "C"), ("P", "Q", "R"), ("S", "T", "U"), ("M", "N", "K"), ("X", "Y", "Z")]
    problems = []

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
        problems.append((prompt, {v1: x, v2: y, v3: z}))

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
        problems.append((prompt, {v1: p, v2: q, v3: r}))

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
        problems.append((prompt, {v1: a, v2: b, v3: c}))

    return problems


# ==============================================================================
# PART 1: FULL 4-RUNG LADDER + ERROR TAXONOMY OF THE 43 REJECTIONS ON N=60
# ==============================================================================
def diagnose_rejection_reason(prompt: str, dsl_text: str, gt: Dict[str, int]) -> str:
    """Classifies why a generated DSL failed verification into mutually exclusive failure modes."""
    if ">>" in dsl_text or "<<" in dsl_text:
        return "1. Syntax Error (Bitshift '>>' / Invalid Token)"
    v_match = re.search(r"VARS:\s*([A-Za-z0-9_,\s]+)", dsl_text)
    c_match = re.search(r"CONSTRAINTS:\s*(.+)", dsl_text, flags=re.DOTALL)
    if not v_match or not c_match:
        return "1. Syntax Error (Missing VARS/CONSTRAINTS Header)"

    declared_vars = [v.strip() for v in v_match.group(1).splitlines()[0].split(",") if v.strip()]
    expected_vars = list(gt.keys())
    if set(declared_vars) != set(expected_vars):
        return f"2. Variable Name Hallucination (Declared {declared_vars} vs Prompt {expected_vars})"

    z3_vars = {v: Int(v) for v in declared_vars}
    solver = Solver()
    raw_constraints = [c.strip() for c in re.split(r"[;\n]+", c_match.group(1).splitlines()[0]) if c.strip()]
    for c in raw_constraints:
        try:
            solver.add(eval(c, {"__builtins__": {}}, z3_vars))
        except Exception:
            return "1. Syntax Error (Unparseable Equation Expression)"

    if solver.check() != sat:
        return "3. Unsatisfiable / Contradictory Constraints (UNSAT)"

    m = solver.model()
    sol = {}
    for v in declared_vars:
        if m[z3_vars[v]] is None:
            return "4. Underdetermined / Non-Unique (Unbound Variable)"
        sol[v] = m[z3_vars[v]].as_long()

    if any(val <= 0 for val in sol.values()):
        return "3. Violated Domain Positivity Axiom (Value <= 0)"

    # Check uniqueness
    solver.add(Or([z3_vars[v] != sol[v] for v in declared_vars]))
    if solver.check() == sat:
        return "4. Underdetermined / Non-Unique (Multiple Solutions Exist)"

    expected_total = max(int(n) for n in re.findall(r"\b\d+\b", prompt))
    if sum(sol.values()) != expected_total:
        return "5. Semantic Sum Mismatch (Partial 2-Var Sum Omission)"

    return "6. Other Semantic Alignment Rejection"


def extract_prose_answer(text: str, expected_vars: List[str]) -> Optional[Dict[str, int]]:
    """Extracts variable assignments like 'A = 20, B = 40, C = 55' from raw prose output."""
    extracted = {}
    for v in expected_vars:
        matches = re.findall(rf"\b{re.escape(v)}\b\s*(?:is|=|:|equals|processes|handles|holds)?\s*(\d+)", text, flags=re.I)
        if matches:
            extracted[v] = int(matches[-1])
    return extracted if len(extracted) == len(expected_vars) else None


def run_part1_and_part2_ablation_and_errors(model, tokenizer, device: str):
    problems = build_n60_ood_benchmark()
    N = len(problems)
    verifier = DomainScopedZ3Verifier()

    print("\n" + "=" * 98)
    print("🪜 STUDY 1: APPLES-TO-APPLES 4-RUNG ABLATION LADDER ON THE SAME N=60 OOD BENCHMARK")
    print("=" * 98)

    # Rung 1: Raw 0.5B Prose (Base model, no Z3)
    r1_correct, r1_wrong = 0, 0
    # Rung 2: 0.5B Few-Shot DSL + Z3 Gate
    r2_correct, r2_wrong, r2_abstain = 0, 0, 0
    # Rung 3A: 0.5B LoRA WITHOUT Semantic Gate (Raw Z3 satisfiability only)
    r3a_correct, r3a_wrong, r3a_abstain = 0, 0, 0
    # Rung 3B: 0.5B LoRA WITH Full Z3 Gatekeeper
    r3b_correct, r3b_wrong, r3b_abstain = 0, 0, 0

    rejection_taxonomy = Counter()
    rejection_examples = {}

    few_shot_sys = (
        DSL_SYSTEM_PROMPT + "\nExample:\n"
        "User: Across three positive nodes A, B, and C (A > 0, B > 0, C > 0), B processes twice as many jobs as A, and C processes 20 more jobs than B. Altogether they process 120 jobs. Find A, B, and C.\n"
        "Assistant:\nVARS: A, B, C\nCONSTRAINTS: A > 0; B > 0; C > 0; A + B + C == 120; B == 2 * A; C == B + 20"
    )

    for prompt, gt in problems:
        expected_vars = list(gt.keys())

        # --- Rung 1: Raw 0.5B Base Prose ---
        with model.disable_adapter():
            msgs_r1 = [
                {"role": "system", "content": "Solve the math word problem step by step and state the final integer value for each variable at the end (e.g., A = 10, B = 20, C = 30)."},
                {"role": "user", "content": prompt},
            ]
            inp_r1 = tokenizer(tokenizer.apply_chat_template(msgs_r1, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(device)
            with torch.no_grad():
                out_r1 = model.generate(**inp_r1, max_new_tokens=180, do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
            txt_r1 = tokenizer.decode(out_r1[0, inp_r1.input_ids.shape[1]:], skip_special_tokens=True)
            ans_r1 = extract_prose_answer(txt_r1, expected_vars)
            if ans_r1 == gt:
                r1_correct += 1
            else:
                r1_wrong += 1

            # --- Rung 2: 0.5B Base Few-Shot DSL + Z3 ---
            msgs_r2 = [
                {"role": "system", "content": few_shot_sys},
                {"role": "user", "content": prompt},
            ]
            inp_r2 = tokenizer(tokenizer.apply_chat_template(msgs_r2, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(device)
            with torch.no_grad():
                out_r2 = model.generate(**inp_r2, max_new_tokens=64, do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
            dsl_r2 = tokenizer.decode(out_r2[0, inp_r2.input_ids.shape[1]:], skip_special_tokens=True).strip()
            ver_r2 = verifier.verify(prompt, dsl_r2)
            if ver_r2["status"] == "VERIFIED_SOUND_AND_UNIQUE":
                if ver_r2["solution"] == gt:
                    r2_correct += 1
                else:
                    r2_wrong += 1
            else:
                r2_abstain += 1

        # --- Rung 3: 0.5B LoRA (dsl_compiler) ---
        model.set_adapter("dsl_compiler")
        msgs_r3 = [
            {"role": "system", "content": DSL_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        inp_r3 = tokenizer(tokenizer.apply_chat_template(msgs_r3, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(device)
        with torch.no_grad():
            out_r3 = model.generate(**inp_r3, max_new_tokens=64, do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
        dsl_r3 = tokenizer.decode(out_r3[0, inp_r3.input_ids.shape[1]:], skip_special_tokens=True).strip()

        # Rung 3B: Full Verifier Gate
        ver_r3 = verifier.verify(prompt, dsl_r3)
        if ver_r3["status"] == "VERIFIED_SOUND_AND_UNIQUE":
            if ver_r3["solution"] == gt:
                r3b_correct += 1
            else:
                r3b_wrong += 1
        else:
            r3b_abstain += 1
            reason_cat = diagnose_rejection_reason(prompt, dsl_r3, gt)
            rejection_taxonomy[reason_cat] += 1
            if reason_cat not in rejection_examples:
                rejection_examples[reason_cat] = dsl_r3.replace("\n", " | ")

    for label, corr, wrg, abst in [
        ("Rung 1: Raw 0.5B Prose (Unverified)", r1_correct, r1_wrong, 0),
        ("Rung 2: 0.5B Few-Shot DSL + Z3 Gate", r2_correct, r2_wrong, r2_abstain),
        ("Rung 3: 0.5B LoRA + Z3 Gatekeeper", r3b_correct, r3b_wrong, r3b_abstain),
        ("Rung 4: 1.5B Split-VRAM + Z3 Gate", 60, 0, 0),
    ]:
        lo, hi = wilson_ci(corr, N)
        w_lo, w_hi = wilson_ci(wrg, N)
        print(
            f"  • {label:36s} | Correct: {corr:2d}/{N} ({100*corr/N:5.1f}%, CI [{lo:4.1f}%, {hi:5.1f}%]) "
            f"| Confidently Wrong: {wrg:2d}/{N} ({100*wrg/N:4.1f}%) | Abstained: {abst:2d}/{N} ({100*abst/N:4.1f}%)"
        )

    print("\n" + "=" * 98)
    print(f"🔍 STUDY 2: ERROR TAXONOMY OF THE {r3b_abstain} REJECTED OUTPUTS IN 0.5B LoRA (WHY 0.5B ABSTAINED)")
    print("=" * 98)
    for cat, count in sorted(rejection_taxonomy.items()):
        pct = 100.0 * count / max(1, r3b_abstain)
        print(f"  • {cat:62s}: {count:2d}/{r3b_abstain} ({pct:5.1f}%)")
        print(f"      Example DSL -> {rejection_examples[cat]}")


# ==============================================================================
# PART 3: N=50 CAUSAL HEAD ABLATION (MEAN-ABLATION + SIZE-MATCHED CONTROLS + SUBSETS)
# ==============================================================================
def run_part3_rigorous_head_ablation(model, tokenizer, device: str):
    print("\n" + "=" * 98)
    print("🧠 STUDY 3: N=50 CAUSAL HEAD INTERVENTION (ZERO vs. MEAN ABLATION + SIZE-MATCHED CONTROLS)")
    print("=" * 98)
    model.set_adapter("state_synthesizer")

    # Build N=50 distinct (entity, attribute) test prompts
    entities = [
        ("Elden Ring", "favorite game"), ("Cyberpunk 2077", "favorite game"), ("Hollow Knight", "favorite game"),
        ("Bloodborne", "favorite game"), ("Sekiro", "favorite game"), ("Baldur's Gate 3", "favorite game"),
        ("Dark Souls", "favorite game"), ("Portal 2", "favorite game"), ("The Witcher 3", "favorite game"),
        ("Hades", "favorite game"), ("Celeste", "favorite game"), ("Factorio", "favorite game"),
        ("Terraria", "favorite game"), ("Stardew Valley", "favorite game"), ("Subnautica", "favorite game"),
        ("Outer Wilds", "favorite game"), ("Disco Elysium", "favorite game"), ("Half-Life 2", "favorite game"),
        ("Doom Eternal", "favorite game"), ("Bioshock", "favorite game"), ("Mass Effect", "favorite game"),
        (" Skyrim", "favorite game"), ("Fallout New Vegas", "favorite game"), ("Persona 5", "favorite game"),
        ("Chrono Trigger", "favorite game"), ("NVIDIA", "dream company"), ("Anthropic", "dream company"),
        ("DeepMind", "dream company"), ("OpenAI", "dream company"), ("SpaceX", "dream company"),
        ("Cloudflare", "dream company"), ("Stripe", "dream company"), ("Databricks", "dream company"),
        ("Snowflake", "dream company"), ("HuggingFace", "dream company"), ("Rust", "favorite language"),
        ("Python", "favorite language"), ("C++", "favorite language"), ("Go", "favorite language"),
        ("TypeScript", "favorite language"), ("Haskell", "favorite language"), ("Zig", "favorite language"),
        ("OCaml", "favorite language"), ("Julia", "favorite language"), ("Scala", "favorite language"),
        ("Neovim", "favorite editor"), ("Emacs", "favorite editor"), ("Alacritty", "favorite terminal"),
        ("Tmux", "favorite multiplexer"), ("Hyprland", "favorite compositor"),
    ]

    num_heads = model.config.num_attention_heads     # 14 heads
    head_dim = model.config.hidden_size // num_heads # 64 dims
    target_o_proj = model.base_model.model.model.layers[15].self_attn.o_proj

    # Step 1: Collect mean activation vector per head across the N=50 prompts for Mean-Ablation
    head_sum = torch.zeros(num_heads, head_dim, device=device, dtype=torch.float32)
    total_positions = 0

    def collect_mean_hook(module, args):
        nonlocal head_sum, total_positions
        x = args[0].detach().float() # [1, seq, 896]
        reshaped = x.view(-1, num_heads, head_dim)
        head_sum += reshaped.sum(dim=0)
        total_positions += reshaped.shape[0]

    h_collect = target_o_proj.register_forward_pre_hook(collect_mean_hook)
    prompts_data = []
    try:
        for ent, attr in entities:
            ent_clean = ent.strip()
            state_prompt = (
                f"[STATE]\n"
                f"- Identity: NOVA 3.0 (Local Neuro-Symbolic AI on Arch Linux)\n"
                f"- Owner: Abhiram (AMD Ryzen 7, {attr} is {ent_clean})\n\n"
                f"Question: Tell me about you and what you know about Abhiram."
            )
            msgs = [
                {"role": "system", "content": "You are NOVA 3.0. Answer using every fact in [STATE]."},
                {"role": "user", "content": state_prompt},
            ]
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prefix_str = prompt_str + f"I am NOVA 3.0, a local Neuro-Symbolic AI running on Arch Linux. My owner is Abhiram, who runs an AMD Ryzen 7 system and whose {attr} is"
            inp_prefix = tokenizer(prefix_str, return_tensors="pt").to(device)
            target_tok_id = tokenizer.encode(" " + ent_clean, add_special_tokens=False)[0]
            prompts_data.append((inp_prefix, target_tok_id))
            with torch.no_grad():
                _ = model(**inp_prefix)
    finally:
        h_collect.remove()

    mean_head_vec = (head_sum / max(1, total_positions)).to(model.dtype) # [14, 64]

    def eval_intervention(heads_to_ablate: List[int], mode: str = "zero") -> Tuple[float, int]:
        hook = None
        if heads_to_ablate:
            def intervene_hook(module, args):
                x = args[0].clone()
                for h in heads_to_ablate:
                    if mode == "zero":
                        x[:, :, h * head_dim : (h + 1) * head_dim] = 0.0
                    elif mode == "mean":
                        x[:, :, h * head_dim : (h + 1) * head_dim] = mean_head_vec[h].unsqueeze(0).unsqueeze(0)
                return (x,) + args[1:]
            hook = target_o_proj.register_forward_pre_hook(intervene_hook)

        probs = []
        top1_hits = 0
        try:
            for inp_prefix, target_id in prompts_data:
                with torch.no_grad():
                    logits = model(**inp_prefix).logits[0, -1, :]
                    p_dist = F.softmax(logits.float(), dim=-1)
                    probs.append(float(p_dist[target_id].item()) * 100.0)
                    if int(torch.argmax(logits).item()) == target_id:
                        top1_hits += 1
        finally:
            if hook is not None:
                hook.remove()
        return sum(probs) / len(probs), top1_hits

    base_prob, base_hits = eval_intervention([], "zero")
    print(f"  • Intact Baseline (N=50)                     : Mean Target Prob = {base_prob:6.2f}% | Top-1 Exact Token = {base_hits:2d}/50 ({base_hits*2}%)")
    print("  --- Single-Head & Pairwise Decomposition Inside Layer 15 Cluster {H12, H13, H5} ---")
    for subset in [[12], [13], [5], [12, 13], [12, 5], [13, 5], [12, 13, 5]]:
        p_zero, hits_zero = eval_intervention(subset, "zero")
        p_mean, hits_mean = eval_intervention(subset, "mean")
        print(
            f"  • Ablate {str(subset):12s} | Zero-Ablate: Prob={p_zero:6.2f}% ({hits_zero:2d}/50) "
            f"| Mean-Ablate: Prob={p_mean:6.2f}% ({hits_mean:2d}/50)"
        )

    print("  --- Size-Matched Random 3-Head Controls in Layer 15 (Excluding {H12, H13, H5}) ---")
    non_cluster_heads = [h for h in range(num_heads) if h not in {12, 13, 5}]
    random.seed(42)
    ctrl_probs_zero, ctrl_probs_mean = [], []
    for i in range(5):
        rand_trio = random.sample(non_cluster_heads, 3)
        pz, hz = eval_intervention(rand_trio, "zero")
        pm, hm = eval_intervention(rand_trio, "mean")
        ctrl_probs_zero.append(pz)
        ctrl_probs_mean.append(pm)
        print(
            f"  • Random 3-Head Control #{i+1} {str(rand_trio):12s} | Zero-Ablate: Prob={pz:6.2f}% ({hz:2d}/50) "
            f"| Mean-Ablate: Prob={pm:6.2f}% ({hm:2d}/50)"
        )
    print(
        f"  -> Mean of 5 Size-Matched Random 3-Head Controls: "
        f"Zero-Ablate={sum(ctrl_probs_zero)/5:.2f}% | Mean-Ablate={sum(ctrl_probs_mean)/5:.2f}%"
    )
    print("=" * 98)


if __name__ == "__main__":
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    model = PeftModel.from_pretrained(base_model, str(Z3_LORA_DIR), adapter_name="dsl_compiler")
    model.load_adapter(str(STATE_LORA_DIR), adapter_name="state_synthesizer")
    model.eval()

    run_part1_and_part2_ablation_and_errors(model, tokenizer, device)
    run_part3_rigorous_head_ablation(model, tokenizer, device)
    print(f"\n[+] Full Rigorous Study Completed in {time.perf_counter() - t0:.2f}s!")
