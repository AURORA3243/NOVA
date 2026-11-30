import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from nova_ablation_ladder import MODEL_ID, WEIGHTS_DIR


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=WEIGHTS_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=WEIGHTS_DIR, dtype=torch.float32
    ).eval()

    intent_anchors = {
        "LAPTOP_HARDWARE": [
            "can you explain the hardware specs of this laptop",
            "how much free RAM, CPU load, and disk space does my workstation have right now",
            "check system status and available memory on my machine",
        ],
        "WORLD_WEB_SEARCH": [
            "how much RAM does the game GTA 6 need on PC",
            "do you know about the Vivo iQOO Neo 7 smartphone specs",
            "what topics should I prepare in arrays and DSA to get a job in Google or ServiceNow",
        ],
        "SELF_AND_OWNER_MEMORY": [
            "tell me about you and what facts you know about Abhiram",
            "are u stroing the memory of our previous conversation turns",
            "then why aren't you answering the interlinked follow-up questions",
            "compare you and Claude AI and explain how you work",
        ],
        "WRITE_BACKEND_CODE": [
            "write node.js express backend code for JWT user authentication middleware",
            "create multiple API endpoints and implement authentication in Python Flask code",
        ],
    }

    # Extract the LAST token's hidden state (which has causally attended to the FULL sentence!)
    # after framing it as an instruction prompt so the final token summarizes user intent.
    def get_raw_causal_vec(text: str, layer_idx: int = 20) -> torch.Tensor:
        prompt = f"Classify the user intent of this query: \"{text}\"\nIntent category:"
        inp = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.model(**inp, output_hidden_states=True)
        # Take the final token (-1), which has attended to the entire sentence!
        return out.hidden_states[layer_idx][0, -1, :]

    # Collect all anchor vectors to compute the global background cone vector (mu)
    all_anchor_texts = [ex for ex_list in intent_anchors.values() for ex in ex_list]
    raw_all = torch.stack([get_raw_causal_vec(t) for t in all_anchor_texts])
    cone_mean = raw_all.mean(dim=0)  # The 0.995 anisotropic background cone!

    def get_deconed_vec(text: str) -> torch.Tensor:
        v = get_raw_causal_vec(text) - cone_mean
        return F.normalize(v, p=2, dim=0)

    anchor_vecs = {
        intent: F.normalize(
            torch.stack([get_deconed_vec(ex) for ex in examples]).mean(dim=0), p=2, dim=0
        )
        for intent, examples in intent_anchors.items()
    }

    print("=" * 94)
    print("🔬 LAB 1B: REMOVING THE 0.995 ANISOTROPIC CONE (CAUSAL LAST-TOKEN + MEAN CENTERING)")
    print("=" * 94)

    test_queries = [
        ("can you explain me the specs of this laptop", "LAPTOP_HARDWARE"),
        ("how much RAM does GTA 6 need on PC?", "WORLD_WEB_SEARCH"),
        ("tell me about you and what you know about Abhiram", "SELF_AND_OWNER_MEMORY"),
        ("are u stroing the memory?", "SELF_AND_OWNER_MEMORY"),
        ("want to get job in google. DSA list to prepare", "WORLD_WEB_SEARCH"),
        ("write node.js backend code", "WRITE_BACKEND_CODE"),
    ]

    correct = 0
    for q, expected in test_queries:
        q_vec = get_deconed_vec(q)
        scores = {
            intent: round(float(F.cosine_similarity(q_vec, a_vec, dim=0)), 3)
            for intent, a_vec in anchor_vecs.items()
        }
        best = max(scores, key=scores.get)
        ok = (best == expected)
        correct += int(ok)
        sorted_s = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        gap = sorted_s[0][1] - sorted_s[1][1]
        print(f"  {'✅' if ok else '❌'} Query : {q!r}")
        print(f"     Winner: [{best:21s}] (Score: {sorted_s[0][1]:+.3f} | Runner-up: {sorted_s[1][0]} {sorted_s[1][1]:+.3f} | Margin: +{gap:.3f})\n")

    print("-" * 94)
    print(f"🏆 De-Coned Causal Vector Routing Accuracy: {correct}/{len(test_queries)} ({100.0*correct/len(test_queries):.1f}%)")
    print("=" * 94)


if __name__ == "__main__":
    main()
