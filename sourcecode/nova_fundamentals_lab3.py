import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR
from nova_fundamentals_lab2 import measure_target_attention


def main():
    print("[*] Loading Qwen2.5-0.5B-Instruct (Eager Attention Mode) for Lab 3 (LoRA Attention Shift)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float32, attn_implementation="eager"
    )

    # The UNSEEN test prompt containing 'Elden Ring' (NEVER shown during LoRA training!)
    test_msgs = [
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
    test_prompt = tokenizer.apply_chat_template(test_msgs, tokenize=False, add_generation_prompt=True)

    print("\n1️⃣  MEASURING BASE MODEL (BEFORE LORA TRAINING) ON UNSEEN 'ELDEN RING' PROMPT...")
    base_model.eval()
    before_stats = measure_target_attention(base_model, tokenizer, test_prompt, target_word="Elden")

    # Attach a tiny Rank-8 LoRA adapter to q_proj (Query routing) and v_proj (Value copying)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=5e-4)

    # Train on 4 generic state-reading examples (ZERO mention of 'Elden Ring' or 'games'!)
    # This teaches q_proj/v_proj the *structural circuit* of copying all attributes from [STATE]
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
            "Yes, I store 3 turns in Tier-1 RAM and 12 facts in Tier-2 SQLite, linking follow-up questions automatically to our recent topic on Google DSA Arrays.",
        ),
    ]

    print("\n2️⃣  TRAINING LORA ADAPTER (q_proj, v_proj) ON 4 GENERIC STATE-COPYING EXAMPLES (0% 'ELDEN RING' OVERLAP)...")
    peft_model.train()
    for epoch in range(1, 7):
        ep_loss = 0.0
        for u_text, a_text in train_pairs:
            full_msgs = [
                {"role": "system", "content": "You are NOVA 3.0. Answer using every fact in [STATE]."},
                {"role": "user", "content": u_text},
                {"role": "assistant", "content": a_text},
            ]
            prompt_only_msgs = full_msgs[:-1]
            full_str = tokenizer.apply_chat_template(full_msgs, tokenize=False)
            prompt_str = tokenizer.apply_chat_template(prompt_only_msgs, tokenize=False, add_generation_prompt=True)

            full_ids = tokenizer(full_str, return_tensors="pt").input_ids
            prompt_len = tokenizer(prompt_str, return_tensors="pt").input_ids.shape[1]

            # Mask prompt tokens with -100 so Cross-Entropy Loss ONLY trains on the assistant's answer!
            labels = full_ids.clone()
            labels[:, :prompt_len] = -100

            optimizer.zero_grad()
            loss = peft_model(input_ids=full_ids, labels=labels).loss
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
        print(f"   -> Epoch {epoch}/6 | Masked Answer Cross-Entropy Loss: {ep_loss / len(train_pairs):.4f}")

    print("\n3️⃣  RE-MEASURING ATTENTION & GENERATION ON UNSEEN 'ELDEN RING' PROMPT AFTER LORA...")
    peft_model.eval()
    after_stats = measure_target_attention(peft_model, tokenizer, test_prompt, target_word="Elden")

    print("\n" + "=" * 94)
    print("🔬 LAB 3 RESULTS: HOW LORA BACKPROPAGATION RESHAPES ATTENTION & STOPS RLHF HALLUCINATIONS")
    print("=" * 94)
    print(f"  Metric                          | BEFORE LoRA (Base 0.5B) | AFTER LoRA (6 Epochs on Generic State)")
    print(f"  --------------------------------|-------------------------|---------------------------------------")
    print(f"  Attention Sink (Token 0) Mass   | {before_stats['sink_pct']:6.2f}%                 | {after_stats['sink_pct']:6.2f}%")
    print(f"  Avg Attention on 'Elden Ring'   | {before_stats['avg_target_pct']:6.3f}%                 | {after_stats['avg_target_pct']:6.3f}%")
    print(f"  Peak Head Attn on 'Elden Ring'  | {before_stats['peak_head_pct']:6.2f}%                 | {after_stats['peak_head_pct']:6.2f}%")
    print(f"  Copied Unseen 'Elden Ring'?     | {'YES ✅' if 'elden' in before_stats['reply'].lower() else 'NO ❌':23s} | {'YES ✅' if 'elden' in after_stats['reply'].lower() else 'NO ❌'}")
    print("-" * 94)
    print(f"  ❌ BEFORE LoRA Reply:\n     {before_stats['reply']}\n")
    print(f"  ✅ AFTER LoRA Reply (Unseen 'Abhiram' + 'Elden Ring'):\n     {after_stats['reply']}")
    print("=" * 94)


if __name__ == "__main__":
    main()
