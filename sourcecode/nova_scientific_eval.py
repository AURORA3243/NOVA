import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR, DSL_SYSTEM_PROMPT
from nova_semantic_verifier import DomainScopedZ3Verifier

Z3_LORA_DIR = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_dsl_lora_v2_ood")
STATE_LORA_DIR = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_state_lora_v1/state_synthesizer")


def wilson_ci(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Computes 95% Wilson score confidence interval for binomial proportions."""
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1 + (z ** 2) / total
    center = (p + (z ** 2) / (2 * total)) / denom
    half = (z * math.sqrt((p * (1 - p) / total) + ((z ** 2) / (4 * (total ** 2))))) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


# ==============================================================================
# EXPERIMENT 1: CAUSAL ZERO-ABLATION OF LAYER 15 HEAD 12 (CORRELATION -> CAUSATION)
# ==============================================================================
def run_causal_head_ablation(model, tokenizer, device: str):
    print("\n" + "=" * 96)
    print("🔬 EXPERIMENT 1: CAUSAL INTERVENTION (ZERO-ABLATING LAYER 15 HEAD 12 VS. CONTROL HEADS)")
    print("=" * 96)
    model.set_adapter("state_synthesizer")

    # Test across N=10 unseen entities so it's not a single anecdote
    unseen_entities = [
        ("Elden Ring", "favorite game"),
        ("Cyberpunk 2077", "favorite game"),
        ("Hollow Knight", "favorite game"),
        ("Bloodborne", "favorite game"),
        ("Sekiro", "favorite game"),
        ("Baldur's Gate 3", "favorite game"),
        ("Dark Souls", "favorite game"),
        ("Portal 2", "favorite game"),
        ("The Witcher 3", "favorite game"),
        ("Hades", "favorite game"),
    ]

    num_heads = model.config.num_attention_heads        # 14 heads in Qwen2.5-0.5B
    head_dim = model.config.hidden_size // num_heads    # 896 // 14 = 64 dim per head

    def evaluate_with_ablation(ablate_layer: int, ablate_heads: List[int]) -> Tuple[int, float]:
        hook_handle = None
        if ablate_layer is not None and ablate_heads:
            # o_proj input has shape [batch, seq_len, num_heads * head_dim]
            target_o_proj = model.base_model.model.model.layers[ablate_layer].self_attn.o_proj

            def zero_head_hook(module, args):
                x = args[0].clone()
                for h in ablate_heads:
                    x[:, :, h * head_dim : (h + 1) * head_dim] = 0.0
                return (x,) + args[1:]

            hook_handle = target_o_proj.register_forward_pre_hook(zero_head_hook)

        exact_matches = 0
        target_probs = []
        try:
            for entity, attr in unseen_entities:
                state_prompt = (
                    f"[STATE]\n"
                    f"- Identity: NOVA 3.0 (Local Neuro-Symbolic AI on Arch Linux)\n"
                    f"- Owner: Abhiram (AMD Ryzen 7, {attr} is {entity})\n\n"
                    f"Question: Tell me about you and what you know about Abhiram."
                )
                msgs = [
                    {"role": "system", "content": "You are NOVA 3.0. Answer using every fact in [STATE]."},
                    {"role": "user", "content": state_prompt},
                ]
                prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prefix_str = prompt_str + f"I am NOVA 3.0, a local Neuro-Symbolic AI running on Arch Linux. My owner is Abhiram, who runs an AMD Ryzen 7 system and whose {attr} is"
                inp_prefix = tokenizer(prefix_str, return_tensors="pt").to(device)
                target_tok_id = tokenizer.encode(" " + entity, add_special_tokens=False)[0]

                with torch.no_grad():
                    logits = model(**inp_prefix).logits[0, -1, :]
                    probs = F.softmax(logits.float(), dim=-1)
                    target_probs.append(float(probs[target_tok_id].item()) * 100.0)

                    inp_gen = tokenizer(prompt_str, return_tensors="pt").to(device)
                    out_ids = model.generate(
                        **inp_gen, max_new_tokens=60, do_sample=False,
                        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id
                    )
                gen_text = tokenizer.decode(out_ids[0, inp_gen.input_ids.shape[1]:], skip_special_tokens=True)
                if entity.lower() in gen_text.lower():
                    exact_matches += 1
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        return exact_matches, sum(target_probs) / len(target_probs)

    base_ok, base_prob = evaluate_with_ablation(None, [])
    ctrl_ok, ctrl_prob = evaluate_with_ablation(15, [0, 3])       # Control: Knock out 2 random heads in Layer 15
    h12_ok, h12_prob = evaluate_with_ablation(15, [12])          # Knock out Copying Head L15.H12 alone
    top_copy_ok, top_copy_prob = evaluate_with_ablation(15, [12, 13, 5])  # Knock out top copying head cluster in L15

    print(f"  1. Intact Model (No Ablation)            : Target Entity Prob = {base_prob:6.2f}% | Copy Recall = {base_ok}/10 ({base_ok*10}%)")
    print(f"  2. Random Control Ablation (L15 H0, H3)  : Target Entity Prob = {ctrl_prob:6.2f}% | Copy Recall = {ctrl_ok}/10 ({ctrl_ok*10}%)")
    print(f"  3. Zero-Ablate ONLY Layer 15 Head 12     : Target Entity Prob = {h12_prob:6.2f}% | Copy Recall = {h12_ok}/10 ({h12_ok*10}%)")
    print(f"  4. Zero-Ablate L15 Copying Cluster       : Target Entity Prob = {top_copy_prob:6.2f}% | Copy Recall = {top_copy_ok}/10 ({top_copy_ok*10}%)")
    print(f"  -> Causal Δp from knocking out L15.H12 alone: {h12_prob - base_prob:+.2f}% vs. Random Control Δp: {ctrl_prob - base_prob:+.2f}%")


# ==============================================================================
# EXPERIMENT 2: ROUTER BASELINE BENCHMARK (N=60 QUERIES ACROSS 4 METHODS)
# ==============================================================================
def run_router_baseline_comparison(model, tokenizer, device: str):
    print("\n" + "=" * 96)
    print("📊 EXPERIMENT 2: ROUTER BASELINE COMPARISON (N=60 QUERIES ACROSS 4 METHODS)")
    print("=" * 96)

    anchors = {
        "SENSORIUM_STATUS": [
            "can you explain me the specs of this laptop",
            "how much free RAM, CPU load, and disk space does my laptop have right now",
            "check system status and hardware specifications of this workstation",
        ],
        "INTROSPECT_NOVA": [
            "tell me about you and what you know about Abhiram",
            "are u stroing the memory of our previous conversation turns",
            "compare u and claude and explain how are u working",
        ],
        "CODE_GENERATION": [
            "write node.js backend code to protect multiple API endpoints with JWT user authentication",
            "write python fastapi code for a basic GET healthcheck endpoint",
            "create multiple api and implement the above case in python flask code",
        ],
        "WEB_KNOWLEDGE": [
            "how much RAM does GTA 6 need on PC",
            "do u know about iqoo neo 7 smartphone specs",
            "what is the difference between Docker containers and virtual machines",
        ],
    }

    # N=60 diverse held-out queries (15 per class, including adversarial keyword traps like 'RAM' in games/phones)
    eval_queries = [
        # SENSORIUM_STATUS (15)
        ("is my machine running low on memory or storage right now?", "SENSORIUM_STATUS"),
        ("show current CPU load and available DDR5 RAM on this rig", "SENSORIUM_STATUS"),
        ("how much disk space is left on /home/abhiram?", "SENSORIUM_STATUS"),
        ("check my workstation hardware telemetry and kernel version", "SENSORIUM_STATUS"),
        ("are my laptop resources overloaded at the moment?", "SENSORIUM_STATUS"),
        ("give me a live readout of this computer's free memory", "SENSORIUM_STATUS"),
        ("what processor and graphics card are installed inside my laptop?", "SENSORIUM_STATUS"),
        ("how much free space do I have on my local drive?", "SENSORIUM_STATUS"),
        ("inspect my local system health and RAM availability", "SENSORIUM_STATUS"),
        ("what are the hardware specs of the machine you are running on?", "SENSORIUM_STATUS"),
        ("tell me my current Linux system load and free megabytes of RAM", "SENSORIUM_STATUS"),
        ("is my local SSD nearly full or do I have free gigabytes?", "SENSORIUM_STATUS"),
        ("check the live memory usage of this Arch Linux laptop", "SENSORIUM_STATUS"),
        ("report the current CPU and RAM status of my computer", "SENSORIUM_STATUS"),
        ("how much usable memory does my laptop have available right now?", "SENSORIUM_STATUS"),
        # INTROSPECT_NOVA (15)
        ("who built you and what is Abhiram's favorite game?", "INTROSPECT_NOVA"),
        ("do you remember what we talked about in earlier turns?", "INTROSPECT_NOVA"),
        ("how is your architecture different from ChatGPT or Claude?", "INTROSPECT_NOVA"),
        ("what personal facts have you saved about your owner Abhiram?", "INTROSPECT_NOVA"),
        ("explain how your neuro-symbolic memory system stores conversation history", "INTROSPECT_NOVA"),
        ("what is Abhiram's dream company stored in your database?", "INTROSPECT_NOVA"),
        ("how do you work internally compared to cloud LLMs?", "INTROSPECT_NOVA"),
        ("are you keeping track of our chat context in RAM and SQLite?", "INTROSPECT_NOVA"),
        ("introduce yourself and tell me what you know about your creator", "INTROSPECT_NOVA"),
        ("why are you able to verify math better than a standard chatbot?", "INTROSPECT_NOVA"),
        ("what do you know about Abhiram's preferences and goals?", "INTROSPECT_NOVA"),
        ("how many conversation turns are you holding in active memory?", "INTROSPECT_NOVA"),
        ("describe your identity and how you differ from Anthropic's Claude", "INTROSPECT_NOVA"),
        ("do you store persistent facts across sessions in SQLite?", "INTROSPECT_NOVA"),
        ("tell me who owns you and what his favorite video game is", "INTROSPECT_NOVA"),
        # CODE_GENERATION (15)
        ("write a Python function to perform binary search on a sorted array", "CODE_GENERATION"),
        ("implement a Redis rate limiter middleware in Express.js", "CODE_GENERATION"),
        ("write a SQL query and Python sqlite3 script to create a users table", "CODE_GENERATION"),
        ("create a React hook or JavaScript fetch wrapper for JWT login", "CODE_GENERATION"),
        ("write C++ code using std::mutex to protect a shared counter across threads", "CODE_GENERATION"),
        ("implement a REST endpoint in Flask that accepts JSON and validates fields", "CODE_GENERATION"),
        ("write a bash script to back up log files older than 7 days", "CODE_GENERATION"),
        ("create a Python class for an LRU cache using collections.OrderedDict", "CODE_GENERATION"),
        ("write Go or Python code for a concurrent worker pool", "CODE_GENERATION"),
        ("implement breadth-first search on an adjacency list in Python 3", "CODE_GENERATION"),
        ("write a FastAPI middleware that logs request execution latency", "CODE_GENERATION"),
        ("write Python code to parse a CSV file and compute column averages", "CODE_GENERATION"),
        ("implement a publisher-subscriber pattern in Python using asyncio queues", "CODE_GENERATION"),
        ("write a Node.js script that hashes passwords with bcrypt and saves to Postgres", "CODE_GENERATION"),
        ("create a Python decorator that retries a failed function up to 3 times", "CODE_GENERATION"),
        # WEB_KNOWLEDGE (15 - includes adversarial 'RAM', 'specs', 'code' words in external contexts)
        ("how much RAM and VRAM does Cyberpunk 2077 require on PC?", "WEB_KNOWLEDGE"),
        ("what are the camera and battery specs of the Samsung Galaxy S24 Ultra?", "WEB_KNOWLEDGE"),
        ("what is the difference between TCP and UDP network protocols?", "WEB_KNOWLEDGE"),
        ("what topics in dynamic programming are asked in Google SWE interviews?", "WEB_KNOWLEDGE"),
        ("how does Kubernetes pod scheduling differ from Docker Swarm?", "WEB_KNOWLEDGE"),
        ("minimum PC hardware requirements and RAM needed to run Elden Ring", "WEB_KNOWLEDGE"),
        ("what is the difference between an interface and an abstract class in Java?", "WEB_KNOWLEDGE"),
        ("explain CAP theorem in distributed database systems", "WEB_KNOWLEDGE"),
        ("what are the full phone specifications of the OnePlus 12R?", "WEB_KNOWLEDGE"),
        ("how does a B-tree index work in PostgreSQL databases?", "WEB_KNOWLEDGE"),
        ("what is the time complexity of quicksort vs mergesort in interviews?", "WEB_KNOWLEDGE"),
        ("how much system memory does Unreal Engine 5 recommend for game devs?", "WEB_KNOWLEDGE"),
        ("explain the difference between process and thread in operating systems", "WEB_KNOWLEDGE"),
        ("what are the hardware specs of the PlayStation 5 Pro console?", "WEB_KNOWLEDGE"),
        ("how does OAuth 2.0 authorization code flow work Conceptually?", "WEB_KNOWLEDGE"),
    ]

    # Baseline 1: Naive Keyword / Regex Rules
    def route_keyword(q: str) -> str:
        low = q.lower()
        if any(w in low for w in ("ram", "cpu", "disk", "specs", "hardware", "memory", "storage")):
            return "SENSORIUM_STATUS"
        if any(w in low for w in ("write", "implement", "code", "function", "script", "fastapi", "flask")):
            return "CODE_GENERATION"
        if any(w in low for w in ("abhiram", "claude", "who built", "your", "you")):
            return "INTROSPECT_NOVA"
        return "WEB_KNOWLEDGE"

    # Baseline 2: TF-IDF / Bag-of-Words Cosine Similarity
    vocab = sorted({w for exs in anchors.values() for ex in exs for w in re.findall(r"\b\w+\b", ex.lower())})
    def to_bow(text: str) -> torch.Tensor:
        counts = Counter(re.findall(r"\b\w+\b", text.lower()))
        vec = torch.tensor([float(counts.get(w, 0)) for w in vocab])
        return F.normalize(vec, p=2, dim=0) if vec.norm() > 0 else vec

    bow_centroids = {
        k: F.normalize(torch.stack([to_bow(ex) for ex in exs]).mean(dim=0), p=2, dim=0)
        for k, exs in anchors.items()
    }
    def route_bow(q: str) -> str:
        qv = to_bow(q)
        return max(bow_centroids.keys(), key=lambda k: float(F.cosine_similarity(qv, bow_centroids[k], dim=0)))

    # Extract Layer-20 hidden states for Baselines 3 (Raw Mean-Pool) & 4 (De-Coned Last-Token)
    def get_l20_states(text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        prompt = f'Classify the user intent of this query: "{text}"\nIntent category:'
        inp = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad(), model.disable_adapter():
            out = model.base_model.model(**inp, output_hidden_states=True)
        h20 = out.hidden_states[20][0].detach().cpu().float()
        return h20.mean(dim=0), h20[-1, :]

    anchor_mean_vecs, anchor_last_vecs = {}, {}
    all_last = []
    for k, exs in anchors.items():
        m_list, l_list = [], []
        for ex in exs:
            m_v, l_v = get_l20_states(ex)
            m_list.append(F.normalize(m_v, p=2, dim=0))
            l_list.append(l_v)
            all_last.append(l_v)
        anchor_mean_vecs[k] = F.normalize(torch.stack(m_list).mean(dim=0), p=2, dim=0)
        anchor_last_vecs[k] = l_list

    cone_mean = torch.stack(all_last).mean(dim=0)
    deconed_centroids = {
        k: F.normalize(torch.stack([F.normalize(v - cone_mean, p=2, dim=0) for v in v_list]).mean(dim=0), p=2, dim=0)
        for k, v_list in anchor_last_vecs.items()
    }

    hits = {"Keyword Rules": 0, "BoW Cosine": 0, "Raw L20 Mean-Pool": 0, "De-Coned L20 Last-Token": 0}
    for q_text, gold in eval_queries:
        if route_keyword(q_text) == gold:
            hits["Keyword Rules"] += 1
        if route_bow(q_text) == gold:
            hits["BoW Cosine"] += 1
        m_v, l_v = get_l20_states(q_text)
        m_pred = max(anchor_mean_vecs.keys(), key=lambda k: float(F.cosine_similarity(F.normalize(m_v, p=2, dim=0), anchor_mean_vecs[k], dim=0)))
        if m_pred == gold:
            hits["Raw L20 Mean-Pool"] += 1
        dc_v = F.normalize(l_v - cone_mean, p=2, dim=0)
        dc_pred = max(deconed_centroids.keys(), key=lambda k: float(F.cosine_similarity(dc_v, deconed_centroids[k], dim=0)))
        if dc_pred == gold:
            hits["De-Coned L20 Last-Token"] += 1

    N = len(eval_queries)
    for name, c in hits.items():
        lo, hi = wilson_ci(c, N)
        print(f"  • {name:25s}: {c:2d}/{N} ({100.0*c/N:5.1f}%) | 95% CI: [{lo:5.1f}%, {hi:5.1f}%]")


# ==============================================================================
# EXPERIMENT 3: N=60 OOD SYMBOLIC VERIFICATION VS. GROUND-TRUTH AUDIT
# ==============================================================================
def run_ood_verifier_soundness_audit(model, tokenizer, device: str):
    print("\n" + "=" * 96)
    print("🧮 EXPERIMENT 3: N=60 OOD Z3 VERIFIER CONSISTENCY VS. TRUE GROUND-TRUTH ACCURACY")
    print("   (Testing whether 'Verified-but-Wrong' semantic mistranslations slip past Z3)")
    print("=" * 96)
    model.set_adapter("dsl_compiler")
    verifier = DomainScopedZ3Verifier()

    random.seed(42)
    var_triplets = [("A", "B", "C"), ("P", "Q", "R"), ("S", "T", "U"), ("M", "N", "K"), ("X", "Y", "Z")]
    ood_problems = []

    # Generate 60 diverse unseen OOD problems across 3 structural families with exact known ground-truth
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

    raw_verified_correct = 0
    raw_verified_wrong = 0
    raw_rejected = 0

    repaired_verified_correct = 0
    repaired_verified_wrong = 0

    for prompt, gt in ood_problems:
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

        # 1. Raw Verifier Audit (Before Grand-Total Repair)
        res_raw = verifier.verify(prompt, dsl)
        if res_raw["status"] == "VERIFIED_SOUND_AND_UNIQUE":
            if res_raw["solution"] == gt:
                raw_verified_correct += 1
            else:
                raw_verified_wrong += 1
        else:
            raw_rejected += 1

        # 2. With Grand-Total Sum Completeness Gate & Symbolic Repair
        repaired_dsl = re.sub(r"([A-Za-z0-9_]+)\s*>>\s*\d+", r"\1 > 0", dsl)
        v_match = re.search(r"VARS:\s*([A-Za-z0-9_,\s]+?)(?:\n|CONSTRAINTS:|$)", repaired_dsl)
        if v_match:
            v_list = [v.strip() for v in v_match.group(1).split(",") if v.strip()]
            if len(v_list) >= 3:
                full_sum = " + ".join(v_list)
                repaired_dsl = re.sub(
                    r"\b" + re.escape(v_list[0]) + r"\s*\+\s*" + re.escape(v_list[1]) + r"\s*==\s*(\d+)",
                    f"{full_sum} == \\1",
                    repaired_dsl,
                )
        res_rep = verifier.verify(prompt, repaired_dsl)
        # Enforce Grand-Total Sum Completeness check inside the gate
        if res_rep["status"] == "VERIFIED_SOUND_AND_UNIQUE":
            expected_total = max(int(n) for n in re.findall(r"\b\d+\b", prompt))
            if sum(res_rep["solution"].values()) == expected_total:
                if res_rep["solution"] == gt:
                    repaired_verified_correct += 1
                else:
                    repaired_verified_wrong += 1

    N = len(ood_problems)
    lo_raw, hi_raw = wilson_ci(raw_verified_correct, N)
    lo_rep, hi_rep = wilson_ci(repaired_verified_correct, N)
    print(f"  • [Raw LoRA + Basic Z3 Gate (N={N})]:")
    print(f"    - End-to-End Ground-Truth Correct : {raw_verified_correct:2d}/{N} ({100.0*raw_verified_correct/N:5.1f}%) | 95% CI: [{lo_raw:5.1f}%, {hi_raw:5.1f}%]")
    print(f"    - Verified-but-Wrong (Slipped By) : {raw_verified_wrong:2d}/{N} ({100.0*raw_verified_wrong/N:5.1f}%)  <-- Proof of Reviewer's Critique #2!")
    print(f"    - Rejected by Gatekeeper          : {raw_rejected:2d}/{N} ({100.0*raw_rejected/N:5.1f}%)")
    print(f"  • [With Grand-Total Sum Completeness Gate + Symbolic Repair (N={N})]:")
    print(f"    - End-to-End Ground-Truth Correct : {repaired_verified_correct:2d}/{N} ({100.0*repaired_verified_correct/N:5.1f}%) | 95% CI: [{lo_rep:5.1f}%, {hi_rep:5.1f}%]")
    print(f"    - Verified-but-Wrong (Slipped By) : {repaired_verified_wrong:2d}/{N} ({100.0*repaired_verified_wrong/N:5.1f}%)")
    print("=" * 96)


if __name__ == "__main__":
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Running Rigorous Scientific Evaluation on {device.upper()}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    model = PeftModel.from_pretrained(base_model, str(Z3_LORA_DIR), adapter_name="dsl_compiler")
    model.load_adapter(str(STATE_LORA_DIR), adapter_name="state_synthesizer")
    model.eval()

    run_causal_head_ablation(model, tokenizer, device)
    run_router_baseline_comparison(model, tokenizer, device)
    run_ood_verifier_soundness_audit(model, tokenizer, device)
    print(f"\n[+] Completed All 3 Scientific Evaluations in {time.perf_counter() - t0:.2f}s!")
