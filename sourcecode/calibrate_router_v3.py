from dataclasses import dataclass
from typing import List, Tuple
import torch
import torch.nn.functional as F

from router_config import save_config
from nova_custom_core import CustomSplitVRAMNovaCore
from nova_v3_unified import ThresholdedVectorRouter


@dataclass
class RouterEvalItem:
    query: str
    expected_route: str  # Intent name or "FALLBACK_CHAT"


# Separate DEV set (used for threshold selection only; includes earlier smoke queries)
DEV_SET: List[RouterEvalItem] = [
    # SENSORIUM (N=4)
    RouterEvalItem("how much free ram and cpu load does my laptop have", "SENSORIUM"),
    RouterEvalItem("check available memory and cpu usage right now", "SENSORIUM"),
    RouterEvalItem("is my machine running low on ram", "SENSORIUM"),
    RouterEvalItem("show laptop hardware status and memory", "SENSORIUM"),
    # Z3_MATH (N=4)
    RouterEvalItem("two nodes have combined ram of 64 gb and one has twice the other", "Z3_MATH"),
    RouterEvalItem("find positive integers x and y where x is three times y and their sum is 48", "Z3_MATH"),
    RouterEvalItem("solve for two numbers whose sum is 90 and difference is 10", "Z3_MATH"),
    RouterEvalItem("determine integer values for p and q satisfying constraints", "Z3_MATH"),
    # WEB_SEARCH (N=4)
    RouterEvalItem("what is the difference between containers and virtual machines", "WEB_SEARCH"),
    RouterEvalItem("who won the nobel prize in physics in 2023", "WEB_SEARCH"),
    RouterEvalItem("explain how dns resolution works in networking", "WEB_SEARCH"),
    RouterEvalItem("what is the difference between tcp and udp", "WEB_SEARCH"),
    # CODE_GEN (N=4)
    RouterEvalItem("write a python function that returns the square of n", "CODE_GEN"),
    RouterEvalItem("write a python script to read a text file line by line", "CODE_GEN"),
    RouterEvalItem("write a python function to check if brackets are balanced", "CODE_GEN"),
    RouterEvalItem("implement a small python class for a stack", "CODE_GEN"),
    # Ambiguous / underspecified -> FALLBACK_CHAT (N=4)
    RouterEvalItem("what about that thing earlier", "FALLBACK_CHAT"),
    RouterEvalItem("hmm yeah make that better", "FALLBACK_CHAT"),
    RouterEvalItem("compare how fast that runs with the other one", "FALLBACK_CHAT"),
    RouterEvalItem("can you check that again", "FALLBACK_CHAT"),
]

# Untouched HELD-OUT TEST set (evaluated ONCE after selecting thresholds on DEV_SET)
HELD_OUT_TEST_SET: List[RouterEvalItem] = [
    # SENSORIUM (N=4)
    RouterEvalItem("how much ram is currently free on this system", "SENSORIUM"),
    RouterEvalItem("check my cpu load and memory availability", "SENSORIUM"),
    RouterEvalItem("show current ram usage on my workstation", "SENSORIUM"),
    RouterEvalItem("what is the free memory status right now", "SENSORIUM"),
    # Z3_MATH (N=4)
    RouterEvalItem("two servers have total capacity 120 where one has four times the other", "Z3_MATH"),
    RouterEvalItem("find two positive integers whose sum is 72 and one is twice the other", "Z3_MATH"),
    RouterEvalItem("determine integer values for a and b where a plus b equals 50", "Z3_MATH"),
    RouterEvalItem("solve the constraint system for two integer variables", "Z3_MATH"),
    # WEB_SEARCH (N=4)
    RouterEvalItem("what is the difference between http and https", "WEB_SEARCH"),
    RouterEvalItem("who won the turing award for compiler design", "WEB_SEARCH"),
    RouterEvalItem("explain how virtual memory paging works in operating systems", "WEB_SEARCH"),
    RouterEvalItem("what is the difference between sqlite and postgresql", "WEB_SEARCH"),
    # CODE_GEN (N=4)
    RouterEvalItem("write a python function to reverse a list in place", "CODE_GEN"),
    RouterEvalItem("write a python script that counts word frequencies in a file", "CODE_GEN"),
    RouterEvalItem("write a python function to merge two sorted lists", "CODE_GEN"),
    RouterEvalItem("implement a small python helper to parse json safely", "CODE_GEN"),
    # Ambiguous / underspecified -> FALLBACK_CHAT (N=4)
    RouterEvalItem("do the same thing for the second part", "FALLBACK_CHAT"),
    RouterEvalItem("well what if we change that", "FALLBACK_CHAT"),
    RouterEvalItem("give me the other option instead", "FALLBACK_CHAT"),
    RouterEvalItem("not sure what you mean there", "FALLBACK_CHAT"),
]


def precompute_deconed_scores(router: ThresholdedVectorRouter, items: List[RouterEvalItem]):
    """Computes cosine similarity to each intent centroid once per query."""
    records = []
    for item in items:
        q_vec = F.normalize(router._embed_last_token(item.query) - router.cone_mean, p=2, dim=0)
        ranked = sorted(
            ((intent, float(F.cosine_similarity(q_vec, c_vec, dim=0))) for intent, c_vec in router.centroids.items()),
            key=lambda x: x[1],
            reverse=True,
        )
        top_intent, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -1.0
        margin = top_score - second_score
        records.append((item.expected_route, top_intent, top_score, margin))
    return records


def score_with_thresholds(records, min_sim: float, min_margin: float) -> Tuple[int, int]:
    correct = 0
    for expected, top_intent, top_score, margin in records:
        pred = "FALLBACK_CHAT" if (top_score < min_sim or margin < min_margin) else top_intent
        if pred == expected:
            correct += 1
    return correct, len(records)


def main():
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core)

    dev_records = precompute_deconed_scores(router, DEV_SET)

    sim_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    margin_grid = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]

    best_pair = (0.20, 0.04)
    best_dev_correct = -1

    for s_thr in sim_grid:
        for m_thr in margin_grid:
            c, n = score_with_thresholds(dev_records, s_thr, m_thr)
            # Prefer higher dev accuracy; break ties toward moderate margin to guard against close ties
            if (c > best_dev_correct) or (
                c == best_dev_correct and abs(m_thr - 0.04) < abs(best_pair[1] - 0.04)
            ):
                best_dev_correct = c
                best_pair = (s_thr, m_thr)

    chosen_sim, chosen_margin = best_pair
    save_config(chosen_sim, chosen_margin, chosen_on="dev_set", n_dev=len(DEV_SET))
    dev_acc = 100.0 * best_dev_correct / len(DEV_SET)

    # Single evaluation on untouched HELD_OUT_TEST_SET
    test_records = precompute_deconed_scores(router, HELD_OUT_TEST_SET)
    test_correct, test_total = score_with_thresholds(test_records, chosen_sim, chosen_margin)
    test_acc = 100.0 * test_correct / test_total

    print("\n=== ROUTER THRESHOLD CALIBRATION (DEV VS. HELD-OUT TEST) ===")
    print(f"Chosen on DEV (N={len(DEV_SET)}): min_sim={chosen_sim:.2f}, min_margin={chosen_margin:.2f}")
    print(f"DEV Score       : {best_dev_correct}/{len(DEV_SET)} ({dev_acc:.1f}%)")
    print(f"HELD-OUT TEST   : {test_correct}/{test_total} ({test_acc:.1f}%) [single evaluation]")

    # Per-route breakdown on held-out test set
    routes = sorted({x.expected_route for x in HELD_OUT_TEST_SET})
    for r in routes:
        r_items = [
            (exp, top_i, top_s, marg)
            for exp, top_i, top_s, marg in test_records
            if exp == r
        ]
        r_ok = sum(
            1
            for exp, top_i, top_s, marg in r_items
            if ("FALLBACK_CHAT" if (top_s < chosen_sim or marg < chosen_margin) else top_i) == exp
        )
        print(f"  - {r:14s}: {r_ok}/{len(r_items)}")


if __name__ == "__main__":
    main()
