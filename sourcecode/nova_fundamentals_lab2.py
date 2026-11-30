import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR


def measure_target_attention(model, tokenizer, prompt_text: str, target_word: str = "Elden"):
    inputs = tokenizer(prompt_text, return_tensors="pt")
    input_ids = inputs.input_ids[0]
    tokens = [tokenizer.decode([tid]) for tid in input_ids]

    # Find token positions matching target_word ("Elden" / "Ring")
    target_positions = [
        i for i, tok in enumerate(tokens)
        if target_word.lower() in tok.lower() or "ring" in tok.lower()
    ]

    with torch.no_grad():
        # Force eager attention implementation so PyTorch returns the exact [batch, heads, seq, seq] matrices
        out = model(**inputs, output_attentions=True)

    # Average attention from the LAST token (position -1, which generates the reply)
    # across the top semantic retrieval layers (Layers 14..23) and all 14 heads
    retrieval_layers = out.attentions[14:24]  # 10 upper layers
    # Each layer is [1, 14, seq_len, seq_len] -> slice [0, :, -1, :] -> shape [14, seq_len]
    last_tok_attn = torch.stack([layer[0, :, -1, :] for layer in retrieval_layers]).mean(dim=(0, 1))

    sink_mass = float(last_tok_attn[0]) * 100.0
    target_mass = float(last_tok_attn[target_positions].sum()) * 100.0
    max_head_mass = max(
        float(layer[0, h, -1, target_positions].sum()) * 100.0
        for layer in retrieval_layers
        for h in range(layer.shape[1])
    )

    # Also generate the actual answer to see if the model mentions "Elden Ring"!
    gen_ids = model.generate(
        **inputs, max_new_tokens=65, do_sample=False, repetition_penalty=1.15,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id,
    )
    reply = tokenizer.decode(gen_ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    return {
        "seq_len": len(tokens),
        "target_positions": target_positions,
        "sink_pct": sink_mass,
        "avg_target_pct": target_mass,
        "peak_head_pct": max_head_mass,
        "reply": reply,
    }


def main():
    print("[*] Loading Qwen2.5-0.5B-Instruct with Eager Attention X-Ray...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    # CONDITION A: Buried JSON in the middle of system/architecture noise (What failed earlier!)
    msgs_json_buried = [
        {"role": "system", "content": "You are NOVA 3.0."},
        {
            "role": "user",
            "content": (
                '{"owner": "Abhiram", "os": "Arch Linux", "cpu": "AMD Ryzen 7", '
                '"my_favorite_game": "Elden Ring", "gpu": "NVIDIA RTX 3050", '
                '"ram_spec": "15.6 GB DDR5", "architecture": "Resident Qwen2.5-0.5B + 5 Council Experts (z3, arch, redteam, memory, supervisor)"}\n\n'
                "Tell me about you and what you know about Abhiram."
            ),
        },
    ]
    prompt_a = tokenizer.apply_chat_template(msgs_json_buried, tokenize=False, add_generation_prompt=True)

    # CONDITION B: Structured Slot-Aligned Prompt (Separating Identity vs Owner Profile at the Recency Anchor)
    msgs_structured = [
        {"role": "system", "content": "You are NOVA 3.0. Include EVERY fact listed under Abhiram's Profile in your answer."},
        {
            "role": "user",
            "content": (
                "1. About NOVA 3.0: Local Neuro-Symbolic AI on Arch Linux powered by Qwen2.5-0.5B and 5 Council Experts.\n"
                "2. Abhiram's Profile: Owner of NOVA 3.0, runs an AMD Ryzen 7 + RTX 3050 laptop, and his favorite game is Elden Ring.\n\n"
                "Question: Tell me about you and what you know about Abhiram (including his hardware and his favorite game)."
            ),
        },
    ]
    prompt_b = tokenizer.apply_chat_template(msgs_structured, tokenize=False, add_generation_prompt=True)

    res_a = measure_target_attention(model, tokenizer, prompt_a)
    res_b = measure_target_attention(model, tokenizer, prompt_b)

    print("\n" + "=" * 94)
    print("🔬 LAB 2: ATTENTION X-RAY ON 'ELDEN RING' (BURIED JSON vs. RECENCY-ALIGNED STRUCTURE)")
    print("=" * 94)

    print("\n❌ CONDITION A: Raw JSON Dump (Buried in Middle of Punctuation Noise)")
    print(f"   • Sequence Length               : {res_a['seq_len']} tokens ('Elden Ring' at pos {res_a['target_positions']})")
    print(f"   • Attention Sink (Token 0) Mass : {res_a['sink_pct']:.2f}% of total attention")
    print(f"   • Avg Attention on 'Elden Ring' : {res_a['avg_target_pct']:.3f}%  | Peak Retrieval Head: {res_a['peak_head_pct']:.2f}%")
    print(f"   • Mentioned 'Elden Ring'?       : {'YES ✅' if 'elden' in res_a['reply'].lower() else 'NO ❌ (DROPPED!)'}")
    print(f"   • Model Reply                   : {res_a['reply']}")

    print("\n✅ CONDITION B: Punctuation-Free Recency-Aligned Profile")
    print(f"   • Sequence Length               : {res_b['seq_len']} tokens ('Elden Ring' at pos {res_b['target_positions']})")
    print(f"   • Attention Sink (Token 0) Mass : {res_b['sink_pct']:.2f}% of total attention")
    print(f"   • Avg Attention on 'Elden Ring' : {res_b['avg_target_pct']:.3f}%  | Peak Retrieval Head: {res_b['peak_head_pct']:.2f}%")
    print(f"   • Mentioned 'Elden Ring'?       : {'YES ✅' if 'elden' in res_b['reply'].lower() else 'NO ❌ (DROPPED!)'}")
    print(f"   • Model Reply                   : {res_b['reply']}")
    print("=" * 94)


if __name__ == "__main__":
    main()
