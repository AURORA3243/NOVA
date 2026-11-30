from typing import Dict, List, Tuple
import torch.nn.functional as F

from nova_custom_core import CustomSplitVRAMNovaCore
from nova_v3_unified import ThresholdedVectorRouter, normalize_dsl
from router_config import load_config
from router_eval_100 import DEV_50, TEST_50, LabeledQuery

CHAT_ALIASES = {"CHAT", "FALLBACK_CHAT"}


def norm_text(text: str) -> str:
    return " ".join(text.lower().split())


def outcome(gold: str, pred: str) -> str:
    g = "CHAT" if gold in CHAT_ALIASES else gold
    p = "CHAT" if pred in CHAT_ALIASES else pred
    if p == g:
        return "correct"
    if p == "CHAT":
        return "safe_miss"
    return "harmful"


def decide_route(scores: Dict[str, float], min_sim: float, min_margin: float) -> Tuple[str, str, float, float]:
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (top_intent, top), (_, second) = ranked[0], ranked[1]
    margin = top - second
    final = top_intent
    if top_intent not in CHAT_ALIASES and (top < min_sim or margin < min_margin):
        final = "CHAT"
    return top_intent, final, top, margin


def make_leak_free_test_set(dev_items: List[LabeledQuery], test_items: List[LabeledQuery]) -> List[LabeledQuery]:
    dev_seen = {norm_text(x.query) for x in dev_items}
    return [x for x in test_items if norm_text(x.query) not in dev_seen]


def evaluate_router_split(
    router: ThresholdedVectorRouter,
    items: List[LabeledQuery],
    min_sim: float,
    min_margin: float,
) -> Dict[str, float]:
    counts = {"correct": 0, "safe_miss": 0, "harmful": 0, "spec_total": 0, "spec_hit": 0}
    for item in items:
        q_vec = F.normalize(router._embed_last_token(item.query) - router.cone_mean, p=2, dim=0)
        scores = {
            intent: float(F.cosine_similarity(q_vec, c_vec, dim=0))
            for intent, c_vec in router.centroids.items()
        }
        _, final, _, _ = decide_route(scores, min_sim, min_margin)
        counts[outcome(item.gold, final)] += 1

        g_norm = "CHAT" if item.gold in CHAT_ALIASES else item.gold
        p_norm = "CHAT" if final in CHAT_ALIASES else final
        if g_norm != "CHAT":
            counts["spec_total"] += 1
            if p_norm == g_norm:
                counts["spec_hit"] += 1

    n = len(items)
    spec_n = max(1, counts["spec_total"])
    return {
        "n": n,
        "correct": counts["correct"],
        "safe_miss": counts["safe_miss"],
        "harmful": counts["harmful"],
        "accuracy_pct": 100.0 * counts["correct"] / max(1, n),
        "coverage_hit": counts["spec_hit"],
        "coverage_total": counts["spec_total"],
        "coverage_pct": 100.0 * counts["spec_hit"] / spec_n,
    }


def main():
    min_sim, min_margin = load_config()
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core, min_sim=min_sim, min_margin=min_margin)

    clean_test = make_leak_free_test_set(DEV_50, TEST_50)
    dev_metrics = evaluate_router_split(router, DEV_50, min_sim, min_margin)
    test_metrics = evaluate_router_split(router, clean_test, min_sim, min_margin)

    print("=== NOVA-3 ROUTER DEV HARNESS (NO GIT) ===")
    print(f"Active config : min_sim={min_sim}, min_margin={min_margin}")
    print(
        f"DEV_50  (N={dev_metrics['n']}): "
        f"correct={dev_metrics['correct']}/{dev_metrics['n']} ({dev_metrics['accuracy_pct']:.1f}%) | "
        f"safe_miss={dev_metrics['safe_miss']} | harmful={dev_metrics['harmful']} | "
        f"coverage={dev_metrics['coverage_hit']}/{dev_metrics['coverage_total']} ({dev_metrics['coverage_pct']:.1f}%)"
    )
    print(
        f"CLEAN_TEST (N={test_metrics['n']}): "
        f"correct={test_metrics['correct']}/{test_metrics['n']} ({test_metrics['accuracy_pct']:.1f}%) | "
        f"safe_miss={test_metrics['safe_miss']} | harmful={test_metrics['harmful']} | "
        f"coverage={test_metrics['coverage_hit']}/{test_metrics['coverage_total']} ({test_metrics['coverage_pct']:.1f}%)"
    )

    sample_dsl, rules = normalize_dsl("x + y = 30; x = 2y")
    print(f"DSL check     : rules={rules} -> {sample_dsl.replace(chr(10), ' | ')}")


if __name__ == "__main__":
    main()
