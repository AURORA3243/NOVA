from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F

from nova_custom_core import CustomSplitVRAMNovaCore
from nova_v3_unified import ROUTER_CACHE_PATH, ThresholdedVectorRouter
from router_config import save_config
from router_eval_100 import DEV_50, TEST_50, LabeledQuery

CHAT_ALIASES = {"CHAT", "FALLBACK_CHAT"}


def outcome(gold: str, pred: str) -> str:
    g = "CHAT" if gold in CHAT_ALIASES else gold
    p = "CHAT" if pred in CHAT_ALIASES else pred
    if p == g:
        return "correct"
    if p == "CHAT":
        return "safe_miss"
    return "harmful"


def enrich_anchors(router: ThresholdedVectorRouter) -> None:
    """Adds varied code and factual who/when/what-year anchors (no dev/test queries copied)."""
    router.ANCHORS["CODE_GEN"] = router.ANCHORS["CODE_GEN"] + [
        "write a python snippet to sort a dictionary by value",
        "write a shell script to check disk usage and clean temp files",
        "write a sql query to join two tables and filter rows",
        "implement a small function to format dates or parse logs",
    ]
    router.ANCHORS["WEB_SEARCH"] = router.ANCHORS["WEB_SEARCH"] + [
        "who discovered penicillin and in what year",
        "when was the first linux kernel released",
        "what is the difference between ssh and tls",
        "who wrote the original unix shell",
    ]
    if ROUTER_CACHE_PATH.exists():
        ROUTER_CACHE_PATH.unlink()
    router._calibrate()


def compute_scores(router: ThresholdedVectorRouter, items: List[LabeledQuery]):
    rows = []
    for item in items:
        q_vec = F.normalize(router._embed_last_token(item.query) - router.cone_mean, p=2, dim=0)
        ranked = sorted(
            ((intent, float(F.cosine_similarity(q_vec, c_vec, dim=0))) for intent, c_vec in router.centroids.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_intent, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -1.0
        margin = top_score - second_score
        rows.append((item.gold, top_intent, top_score, margin))
    return rows


def eval_margin(rows, min_margin: float) -> Dict[str, int]:
    counts = {"correct": 0, "safe_miss": 0, "harmful": 0, "spec_total": 0, "spec_hit": 0}
    for gold, top_intent, _, margin in rows:
        pred = "FALLBACK_CHAT" if (top_intent not in CHAT_ALIASES and margin < min_margin) else top_intent
        out = outcome(gold, pred)
        counts[out] += 1

        g_norm = "CHAT" if gold in CHAT_ALIASES else gold
        p_norm = "CHAT" if pred in CHAT_ALIASES else pred
        if g_norm != "CHAT":
            counts["spec_total"] += 1
            if p_norm == g_norm:
                counts["spec_hit"] += 1
    return counts


def main():
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core, min_sim=0.0, min_margin=0.04)
    enrich_anchors(router)

    dev_rows = compute_scores(router, DEV_50)

    # Tune min_margin on DEV_50 only (drop inactive min_sim -> 0.0)
    margin_grid = [0.00, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
    best_margin = 0.04
    best_tuple = (-1, 999999, -1)  # (correct, -harmful, spec_hit)

    for m_thr in margin_grid:
        c = eval_margin(dev_rows, m_thr)
        cand_tuple = (c["correct"], -c["harmful"], c["spec_hit"])
        if cand_tuple > best_tuple:
            best_tuple = cand_tuple
            best_margin = m_thr

    dev_best = eval_margin(dev_rows, best_margin)
    save_config(min_sim=0.0, min_margin=best_margin, chosen_on="DEV_50_margin_only", n_dev=len(DEV_50))

    # Single evaluation on untouched TEST_50
    test_rows = compute_scores(router, TEST_50)
    test_res = eval_margin(test_rows, best_margin)

    n_dev = len(DEV_50)
    n_test = len(TEST_50)

    print("\n=== DEV_50 TUNED MARGIN & SINGLE TEST_50 EVALUATION ===")
    print(f"Selected on DEV_50 (N={n_dev}): min_sim=0.00 (dropped), min_margin={best_margin:.2f}")
    print(
        f"DEV_50  (N={n_dev}): correct={dev_best['correct']}/{n_dev} ({100.0*dev_best['correct']/n_dev:.1f}%) | "
        f"safe_miss={dev_best['safe_miss']}/{n_dev} | harmful={dev_best['harmful']}/{n_dev} | "
        f"coverage={dev_best['spec_hit']}/{dev_best['spec_total']} ({100.0*dev_best['spec_hit']/max(1,dev_best['spec_total']):.1f}%)"
    )
    print(
        f"TEST_50 (N={n_test}): correct={test_res['correct']}/{n_test} ({100.0*test_res['correct']/n_test:.1f}%) | "
        f"safe_miss={test_res['safe_miss']}/{n_test} | harmful={test_res['harmful']}/{n_test} | "
        f"coverage={test_res['spec_hit']}/{test_res['spec_total']} ({100.0*test_res['spec_hit']/max(1,test_res['spec_total']):.1f}%)"
    )


if __name__ == "__main__":
    main()
