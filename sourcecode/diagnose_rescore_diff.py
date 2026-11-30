from typing import Dict, List, Tuple
import torch.nn.functional as F

from calibrate_router_v3 import HELD_OUT_TEST_SET
from nova_custom_core import CustomSplitVRAMNovaCore
from nova_v3_unified import ThresholdedVectorRouter
from rescore_used_test import summarize

CHAT = {"CHAT", "FALLBACK_CHAT"}


def decide(scores: Dict[str, float], min_sim: float, min_margin: float) -> Tuple[str, str, float, float]:
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (top_intent, top), (_, second) = ranked[0], ranked[1]
    margin = top - second
    final = top_intent
    if top_intent not in CHAT and (top < min_sim or margin < min_margin):
        final = "CHAT"
    return top_intent, final, top, margin


def dump(queries: List[str], golds: List[str], route_scores, min_sim: float, min_margin: float) -> List[Tuple[str, str]]:
    print(f"\nmin_sim={min_sim} min_margin={min_margin}")
    print(f"{'gold':14} {'argmax':14} {'final':8} {'top':>6} {'margin':>7}  query")
    pairs: List[Tuple[str, str]] = []
    spec_total = 0
    spec_reached_tool = 0

    for q, g in zip(queries, golds):
        argmax, final, top, margin = decide(route_scores(q), min_sim, min_margin)
        gg = "CHAT" if g in CHAT else g
        fin = "CHAT" if final in CHAT else final
        pairs.append((g, final))

        if gg != "CHAT":
            spec_total += 1
            if fin == gg:
                spec_reached_tool += 1

        flag = "" if fin == gg else ("  <-- safe_miss" if fin == "CHAT" else "  <-- HARMFUL")
        print(f"{g:14} {argmax:14} {final:8} {top:6.3f} {margin:7.3f}  {q[:45]}{flag}")

    print("\nCounts:")
    summarize(pairs)
    cov_pct = (100.0 * spec_reached_tool / spec_total) if spec_total else 0.0
    print(f"coverage   {spec_reached_tool}/{spec_total} ({cov_pct:.1f}%) of non-CHAT queries reached matching tool")
    return pairs


def main():
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core)

    def route_scores(q: str) -> Dict[str, float]:
        q_vec = F.normalize(router._embed_last_token(q) - router.cone_mean, p=2, dim=0)
        return {
            intent: float(F.cosine_similarity(q_vec, c_vec, dim=0))
            for intent, c_vec in router.centroids.items()
        }

    queries = [item.query for item in HELD_OUT_TEST_SET]
    golds = [item.expected_route for item in HELD_OUT_TEST_SET]

    print("=== TABLE 1: CALIBRATION THRESHOLDS (min_sim=0.10, min_margin=0.06) ===")
    dump(queries, golds, route_scores, min_sim=0.10, min_margin=0.06)

    print("\n=== TABLE 2: RESCORE SCRIPT THRESHOLDS ===")
    print(f"(Router defaults in rescore_used_test.py: min_sim={router.min_sim}, min_margin={router.min_margin})")
    dump(queries, golds, route_scores, min_sim=router.min_sim, min_margin=router.min_margin)


if __name__ == "__main__":
    main()
