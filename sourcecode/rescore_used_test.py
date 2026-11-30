from typing import Dict, List, Tuple
import torch.nn.functional as F

from router_config import load_config
from nova_custom_core import CustomSplitVRAMNovaCore

MIN_SIM, MIN_MARGIN = load_config()
from nova_v3_unified import ThresholdedVectorRouter
from calibrate_router_v3 import HELD_OUT_TEST_SET

CHAT_ALIASES = {"CHAT", "FALLBACK_CHAT"}


def outcome(gold: str, pred: str) -> str:
    g = "CHAT" if gold in CHAT_ALIASES else gold
    p = "CHAT" if pred in CHAT_ALIASES else pred
    if p == g:
        return "correct"
    if p == "CHAT":
        return "safe_miss"
    return "harmful"


def summarize(pairs: List[Tuple[str, str]]) -> Dict[str, int]:
    counts = {"correct": 0, "safe_miss": 0, "harmful": 0}
    for gold, pred in pairs:
        counts[outcome(gold, pred)] += 1
    n = len(pairs)
    for k, v in counts.items():
        print(f"{k:10} {v}/{n}")
    return counts


def main():
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core)

    pairs: List[Tuple[str, str]] = []
    for item in HELD_OUT_TEST_SET:
        q_vec = F.normalize(router._embed_last_token(item.query) - router.cone_mean, p=2, dim=0)
        ranked = sorted(
            ((intent, float(F.cosine_similarity(q_vec, c_vec, dim=0))) for intent, c_vec in router.centroids.items()),
            key=lambda x: x[1],
            reverse=True,
        )
        top_intent, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -1.0
        margin = top_score - second_score
        pred = "FALLBACK_CHAT" if (top_score < MIN_SIM or margin < MIN_MARGIN) else top_intent
        pairs.append((item.expected_route, pred))

    print("=== RESCORE OF ALREADY-USED TEST SET (SCORER FIX ONLY, NO TUNING) ===")
    summarize(pairs)


if __name__ == "__main__":
    main()
