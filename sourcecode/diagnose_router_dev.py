from typing import Dict, List
import numpy as np
import torch
import torch.nn.functional as F

from nova_custom_core import CustomSplitVRAMNovaCore
from nova_v3_unified import ThresholdedVectorRouter
from calibrate_router_v3 import DEV_SET


def make_route_scores_fn(router: ThresholdedVectorRouter):
    """Returns dict[intent, float] of cosine similarities from de-coned router centroids."""
    def route_scores(q: str) -> Dict[str, float]:
        q_vec = F.normalize(router._embed_last_token(q) - router.cone_mean, p=2, dim=0)
        return {
            intent: float(F.cosine_similarity(q_vec, c_vec, dim=0))
            for intent, c_vec in router.centroids.items()
        }
    return route_scores


def diagnose(queries: List[str], labels: List[str], route_scores):
    """queries: list[str]; labels: list[str]; route_scores(q) -> dict[intent, float]"""
    rows = []
    for q, gold in zip(queries, labels):
        s = route_scores(q)
        ranked = sorted(s.items(), key=lambda kv: kv[1], reverse=True)
        top_intent, top = ranked[0]
        margin = top - ranked[1][1] if len(ranked) > 1 else 0.0
        rows.append((gold, top_intent, top, margin, q))

    print(f"{'gold':14} {'pred':14} {'top':>6} {'margin':>7}  query")
    for gold, pred, top, margin, q in sorted(rows, key=lambda r: r[0]):
        flag = "" if gold == pred else "  <-- wrong"
        print(f"{gold:14} {pred:14} {top:6.3f} {margin:7.3f}  {q[:50]}{flag}")

    print("\n--- Per-Class Ranges (DEV ONLY) ---")
    for g in sorted({r[0] for r in rows}):
        tops = [r[2] for r in rows if r[0] == g]
        mars = [r[3] for r in rows if r[0] == g]
        print(
            f"{g:14} top sim {np.min(tops):.3f}..{np.max(tops):.3f}"
            f" | margin {np.min(mars):.3f}..{np.max(mars):.3f}"
        )


if __name__ == "__main__":
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core)
    dev_queries = [x.query for x in DEV_SET]
    dev_labels = [x.expected_route for x in DEV_SET]
    diagnose(dev_queries, dev_labels, make_route_scores_fn(router))
