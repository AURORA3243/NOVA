import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR


def main():
    print("[*] Loading Qwen2.5-0.5B-Instruct for Fundamental Lab 1 (Tokenization & Embeddings)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, torch_dtype=torch.float32
    ).eval()

    print("\n" + "=" * 92)
    print("🔬 PART 1: BPE SUBWORD TOKENIZATION (WHY 'ABHIRAM' != 'RAM' IN THE NEURAL NETWORK)")
    print("=" * 92)
    sample_texts = [
        "RAM",
        "Abhiram",
        "are u stroing the memory?",
        "tell me about you and what you know about Abhiram",
    ]
    for txt in sample_texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        pieces = [tokenizer.decode([i]) for i in ids]
        print(f"  Input  : {txt!r}")
        print(f"  IDs    : {ids}")
        print(f"  Subwords: {pieces}\n")

    print("=" * 92)
    print("📐 PART 2: THE EMBEDDING MATRIX SHAPE & HIDDEN STATES")
    print("=" * 92)
    embed_matrix = model.model.embed_tokens.weight
    print(f"  • Vocabulary Size x Hidden Dimension : {tuple(embed_matrix.shape)} (151,936 tokens x 896 dims)")
    print(f"  • Number of Transformer Layers       : {len(model.model.layers)} layers")

    # Helper to extract mean-pooled sentence vector from Layer L
    def get_sentence_vector(sentence: str, layer_idx: int = 18) -> torch.Tensor:
        inp = tokenizer(sentence, return_tensors="pt")
        with torch.no_grad():
            out = model.model(**inp, output_hidden_states=True)
        # out.hidden_states[layer_idx] has shape [1, seq_len, 896]
        hidden = out.hidden_states[layer_idx][0]  # [seq_len, 896]
        # Mean-pool across tokens and L2-normalize to unit length
        vec = hidden.mean(dim=0)
        return F.normalize(vec, p=2, dim=0)

    print("\n" + "=" * 92)
    print("🧭 PART 3: ZERO-IF/ELSE VECTOR ROUTING (COSINE SIMILARITY IN 896-D SPACE)")
    print("   Instead of regex hacks, we compare sentence vectors against 4 Intent Anchors:")
    print("=" * 92)

    intent_anchors = {
        "LAPTOP_HARDWARE": [
            "How much free RAM, CPU load, and disk space does my laptop have right now?",
            "Explain the hardware specifications of this workstation.",
        ],
        "WORLD_WEB_SEARCH": [
            "What are the PC system requirements and RAM needed to play the game GTA 6?",
            "Tell me about the Vivo iQOO Neo 7 smartphone specifications and release date.",
            "What Data Structures and Algorithms topics should I prepare for a Google interview?",
        ],
        "SELF_AND_OWNER_MEMORY": [
            "Tell me about yourself, how your memory works, and what facts you know about Abhiram.",
            "Are you storing our conversation history in memory to answer linked questions?",
        ],
        "WRITE_BACKEND_CODE": [
            "Write Node.js Express or Python Flask backend code for API JWT user authentication.",
            "Implement a complete working code snippet for this software engineering problem.",
        ],
    }

    # Pre-compute normalized anchor vectors
    anchor_vecs = {
        intent: torch.stack([get_sentence_vector(ex) for ex in examples]).mean(dim=0)
        for intent, examples in intent_anchors.items()
    }

    test_queries = [
        "can you explain me the specs of this laptop",
        "how much RAM does GTA 6 need on PC?",
        "tell me about you and what you know about Abhiram",
        "are u stroing the memory?",
        "want to get job in google. DSA list to prepare",
        "write node.js backend code",
    ]

    for q in test_queries:
        q_vec = get_sentence_vector(q)
        scores = {
            intent: round(float(F.cosine_similarity(q_vec, a_vec, dim=0)), 4)
            for intent, a_vec in anchor_vecs.items()
        }
        best_intent = max(scores, key=scores.get)
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top2_str = f"{sorted_scores[0][0]} ({sorted_scores[0][1]:.3f}) vs {sorted_scores[1][0]} ({sorted_scores[1][1]:.3f})"
        print(f"  Query : {q!r}")
        print(f"  Winner: [{best_intent:21s}] | Top Scores: {top2_str}\n")


if __name__ == "__main__":
    main()
