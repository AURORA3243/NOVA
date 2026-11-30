import time
from pathlib import Path
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer
from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR

Z3_LORA_DIR = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_dsl_lora_v2_ood")
STATE_LORA_DIR = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_state_lora_v1")


def build_and_verify_dual_lora():
    print("[*] Loading Resident Base Model (Qwen2.5-0.5B-Instruct)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float32
    )

    # 1. Load Adapter #1: 'dsl_compiler' (Your trained Z3 Math LoRA)
    print("[+] Attaching Adapter #1: 'dsl_compiler' (nova_dsl_lora_v2_ood)...")
    model = PeftModel.from_pretrained(base_model, str(Z3_LORA_DIR), adapter_name="dsl_compiler")

    # 2. Add & Train Adapter #2: 'state_synthesizer' (Grounded Fact & Context Reader)
    print("[+] Creating Adapter #2: 'state_synthesizer' (Rank-8 q_proj/v_proj)...")
    state_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
    )
    model.add_adapter("state_synthesizer", state_cfg)
    model.set_adapter("state_synthesizer")

    train_pairs = [
        (
            "[STATE]\n- Identity: NOVA 3.0 (Local AI on Arch Linux)\n- Owner: Rahul (Intel i7, favorite language is Rust)\n\nQuestion: Tell me about you and what you know about Rahul.",
            "I am NOVA 3.0, a local AI running on Arch Linux. My owner is Rahul, who uses an Intel i7 system and whose favorite language is Rust.",
        ),
        (
            "[STATE]\n- Identity: NOVA 3.0 (Neuro-Symbolic Agent with 5 Experts)\n- Owner: Priya (Ubuntu Workstation, favorite drink is Matcha)\n\nQuestion: Tell me about you and what you know about Priya.",
            "I am NOVA 3.0, a Neuro-Symbolic Agent with 5 Experts. My owner is Priya, who works on an Ubuntu Workstation and whose favorite drink is Matcha.",
        ),
        (
            "[STATE]\n- Identity: NOVA 3.0 (Resident Qwen2.5-0.5B + Z3 Verifier)\n- Owner: Vikram (Fedora Linux, drives a Ducati)\n\nQuestion: Tell me about you and what you know about Vikram.",
            "I am NOVA 3.0, powered by a resident Qwen2.5-0.5B model and a Z3 Verifier. My owner is Vikram, who runs Fedora Linux and drives a Ducati.",
        ),
        (
            "[STATE]\n- Active Memory: 3 turns in Tier-1 RAM, 12 facts in Tier-2 SQLite.\n- Recent Topic: Google DSA Arrays.\n\nQuestion: Are you storing the memory and why aren't you answering interlinked questions?",
            "Yes, I store 3 turns in Tier-1 RAM and 12 facts in Tier-2 SQLite, and I automatically link follow-up questions to our recent topic on Google DSA Arrays.",
        ),
        (
            "[STATE]\n- Comparison: Claude is a cloud LLM by Anthropic; NOVA 3.0 is a local Neuro-Symbolic agent on Abhiram's Arch Linux rig using Z3 math verification and SQLite memory.\n\nQuestion: Compare you and Claude.",
            "Unlike Claude, which is a cloud LLM hosted by Anthropic, I am NOVA 3.0—a local Neuro-Symbolic agent running on Abhiram's Arch Linux rig with Z3 math verification and SQLite memory.",
        ),
    ]

    optimizer = torch.optim.AdamW(
        [p for n, p in model.named_parameters() if "state_synthesizer" in n and p.requires_grad],
        lr=5e-4,
    )
    model.train()
    for epoch in range(1, 7):
        ep_loss = 0.0
        for u_text, a_text in train_pairs:
            full_msgs = [
                {"role": "system", "content": "You are NOVA 3.0. Answer using every fact in [STATE]."},
                {"role": "user", "content": u_text},
                {"role": "assistant", "content": a_text},
            ]
            prompt_str = tokenizer.apply_chat_template(full_msgs[:-1], tokenize=False, add_generation_prompt=True)
            full_str = tokenizer.apply_chat_template(full_msgs, tokenize=False)

            full_ids = tokenizer(full_str, return_tensors="pt").input_ids
            prompt_len = tokenizer(prompt_str, return_tensors="pt").input_ids.shape[1]
            labels = full_ids.clone()
            labels[:, :prompt_len] = -100

            optimizer.zero_grad()
            loss = model(input_ids=full_ids, labels=labels).loss
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
        print(f"   -> [state_synthesizer] Epoch {epoch}/6 | Loss: {ep_loss / len(train_pairs):.4f}")

    STATE_LORA_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(STATE_LORA_DIR), selected_adapters=["state_synthesizer"])
    print(f"[+] Saved Adapter #2 ('state_synthesizer') to {STATE_LORA_DIR}!")

    # 3. Verify 0.1ms Hot-Swapping Between Both Neural Adapters on the Same Base Brain!
    model.eval()
    print("\n" + "=" * 92)
    print("⚡ TESTING DUAL-ADAPTER HOT-SWAPPING ON ONE RESIDENT 0.5B BACKBONE")
    print("=" * 92)

    # Test A: Switch to 'state_synthesizer'
    t0 = time.perf_counter()
    model.set_adapter("state_synthesizer")
    sw1_ms = (time.perf_counter() - t0) * 1000.0
    msgs_state = [
        {"role": "system", "content": "You are NOVA 3.0. Answer using every fact in [STATE]."},
        {
            "role": "user",
            "content": (
                "[STATE]\n"
                "- Identity: NOVA 3.0 (Local Neuro-Symbolic AI on Arch Linux with 5 Council Experts)\n"
                "- Owner: Abhiram (AMD Ryzen 7, RTX 3050, favorite game is Elden Ring)\n\n"
                "Question: Tell me about you and what you know about Abhiram."
            ),
        },
    ]
    inp_s = tokenizer(tokenizer.apply_chat_template(msgs_state, tokenize=False, add_generation_prompt=True), return_tensors="pt")
    with torch.no_grad():
        out_s = model.generate(**inp_s, max_new_tokens=70, do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
    ans_s = tokenizer.decode(out_s[0, inp_s.input_ids.shape[1]:], skip_special_tokens=True).strip()
    print(f"  🧠 [Adapter: state_synthesizer | Switch: {sw1_ms:.3f} ms]\n     -> {ans_s}\n")

    # Test B: Switch to 'dsl_compiler' in <1ms and compile a Z3 problem!
    t1 = time.perf_counter()
    model.set_adapter("dsl_compiler")
    sw2_ms = (time.perf_counter() - t1) * 1000.0
    from nova_ablation_ladder import DSL_SYSTEM_PROMPT as SYSTEM_PROMPT
    msgs_z3 = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Across three positive clusters P, Q, and R (P > 0, Q > 0, R > 0), Q handles one-third as many requests as P, while Q handles 18 fewer requests than R. Altogether they handle 108 requests. Determine P, Q, and R."},
    ]
    inp_z = tokenizer(tokenizer.apply_chat_template(msgs_z3, tokenize=False, add_generation_prompt=True), return_tensors="pt")
    with torch.no_grad():
        out_z = model.generate(**inp_z, max_new_tokens=64, do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
    ans_z = tokenizer.decode(out_z[0, inp_z.input_ids.shape[1]:], skip_special_tokens=True).strip()
    print(f"  🧮 [Adapter: dsl_compiler      | Switch: {sw2_ms:.3f} ms]\n     -> {ans_z.replace(chr(10), ' | ')}")
    print("=" * 92)


if __name__ == "__main__":
    build_and_verify_dual_lora()
