import json
import math
import re
from typing import Dict, List, Tuple
import numpy as np
import torch.nn.functional as F

from calibrate_router_v3 import HELD_OUT_TEST_SET
from nova_custom_core import CustomSplitVRAMNovaCore
from nova_v3_unified import ThresholdedVectorRouter
from router_config import CONFIG_PATH, load_config
from router_eval_100 import DEV_50, TEST_50

CHAT_ALIASES = {"CHAT", "FALLBACK_CHAT"}


def decide(scores: Dict[str, float], min_sim: float, min_margin: float) -> Tuple[str, str, float, float]:
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (top_intent, top), (_, second) = ranked[0], ranked[1]
    margin = top - second
    final = top_intent
    if top_intent not in CHAT_ALIASES and (top < min_sim or margin < min_margin):
        final = "CHAT"
    return top_intent, final, top, margin


def outcome(gold: str, pred: str) -> str:
    g = "CHAT" if gold in CHAT_ALIASES else gold
    p = "CHAT" if pred in CHAT_ALIASES else pred
    if p == g:
        return "correct"
    if p == "CHAT":
        return "safe_miss"
    return "harmful"


def audit_split_and_config(router: ThresholdedVectorRouter) -> None:
    print("=== 1. SPLIT & ANCHOR SEPARATION AUDIT ===")
    old_20 = {x.query.strip().lower() for x in HELD_OUT_TEST_SET}
    test_50_q = [x.query.strip().lower() for x in TEST_50]
    dev_50_q = [x.query.strip().lower() for x in DEV_50]

    overlap_old_20 = sorted(set(test_50_q) & old_20)
    overlap_dev_test = sorted(set(test_50_q) & set(dev_50_q))

    anchor_set = {
        phrase.strip().lower()
        for phrases in router.ANCHORS.values()
        for phrase in phrases
    }
    test_in_anchors = sorted(set(test_50_q) & anchor_set)
    dev_in_anchors = sorted(set(dev_50_q) & anchor_set)

    print(f"TEST_50 overlap with retired 20-query test set : {len(overlap_old_20)} -> {overlap_old_20}")
    print(f"TEST_50 overlap with DEV_50                   : {len(overlap_dev_test)} -> {overlap_dev_test}")
    print(f"TEST_50 queries appearing verbatim in anchors : {len(test_in_anchors)} -> {test_in_anchors}")
    print(f"DEV_50 queries appearing verbatim in anchors  : {len(dev_in_anchors)} -> {dev_in_anchors}")

    print("\n=== 2. ROUTER CONFIG & LOADER AUDIT ===")
    if CONFIG_PATH.exists():
        print(f"router_config.json contents: {json.loads(CONFIG_PATH.read_text(encoding='utf-8'))}")
    else:
        print("router_config.json does NOT exist yet.")
    import nova_v3_unified as agent_mod
    import rescore_used_test as rescore_mod
    print(f"load_config()       : {load_config()}")
    print(f"nova_v3_unified     : MIN_SIM={agent_mod.MIN_SIM}, MIN_MARGIN={agent_mod.MIN_MARGIN}")
    print(f"rescore_used_test   : MIN_SIM={rescore_mod.MIN_SIM}, MIN_MARGIN={rescore_mod.MIN_MARGIN}")


def inspect_test50_errors(router: ThresholdedVectorRouter, min_sim: float, min_margin: float) -> None:
    print("\n=== 3. TEST_50 NON-CORRECT ROWS (DIAGNOSTIC ONLY; TEST_50 TREATED AS USED) ===")
    non_correct = []
    for item in TEST_50:
        q_vec = F.normalize(router._embed_last_token(item.query) - router.cone_mean, p=2, dim=0)
        scores = {
            intent: float(F.cosine_similarity(q_vec, c_vec, dim=0))
            for intent, c_vec in router.centroids.items()
        }
        argmax, final, top, margin = decide(scores, min_sim, min_margin)
        out = outcome(item.gold, final)
        if out != "correct":
            non_correct.append((out, item.gold, argmax, final, top, margin, item.query))

    print(f"Total non-correct rows on TEST_50: {len(non_correct)}/50")
    print(f"{'outcome':10} {'gold':14} {'argmax':14} {'final':14} {'top':>6} {'margin':>7}  query")
    for out, gold, argmax, final, top, margin, q in non_correct:
        print(f"{out:10} {gold:14} {argmax:14} {final:14} {top:6.3f} {margin:7.3f}  {q}")


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def build_bow_router(anchors: Dict[str, List[str]]):
    """Pure-NumPy TF-IDF cosine router over the same anchor strings."""
    docs = [t for ts in anchors.values() for t in ts]
    vocab = sorted({tok for d in docs for tok in _tokenize(d)})
    tok_to_idx = {tok: i for i, tok in enumerate(vocab)}
    n_docs = len(docs)
    n_vocab = len(vocab)

    df = np.zeros(n_vocab, dtype=np.float64)
    for d in docs:
        seen = set(_tokenize(d))
        for tok in seen:
            df[tok_to_idx[tok]] += 1.0
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0

    def tfidf_vec(text: str) -> np.ndarray:
        vec = np.zeros(n_vocab, dtype=np.float64)
        toks = _tokenize(text)
        if not toks or n_vocab == 0:
            return vec
        for tok in toks:
            idx = tok_to_idx.get(tok)
            if idx is not None:
                vec[idx] += 1.0
        vec = vec * idf
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-9)

    cents: Dict[str, np.ndarray] = {}
    for k, ts in anchors.items():
        mat = np.stack([tfidf_vec(t) for t in ts], axis=0)
        mean_v = mat.mean(axis=0)
        cents[k] = mean_v / (np.linalg.norm(mean_v) + 1e-9)

    def scores(q: str) -> Dict[str, float]:
        qv = tfidf_vec(q)
        return {k: float(qv @ c) for k, c in cents.items()}

    return scores


def pick_margin(dev_q: List[str], dev_gold: List[str], scores_fn, harm_weight: int = 3):
    best = None
    for m in np.arange(0.0, 0.31, 0.01):
        c = {"correct": 0, "safe_miss": 0, "harmful": 0}
        for q, g in zip(dev_q, dev_gold):
            _, final, _, _ = decide(scores_fn(q), 0.0, float(m))
            c[outcome(g, final)] += 1
        cost = c["safe_miss"] + harm_weight * c["harmful"]
        if best is None or cost < best[0]:
            best = (cost, float(m), c)
    return best


def eval_split_bow(items, scores_fn, margin: float) -> Dict[str, int]:
    counts = {"correct": 0, "safe_miss": 0, "harmful": 0, "spec_total": 0, "spec_hit": 0}
    for item in items:
        _, final, _, _ = decide(scores_fn(item.query), 0.0, margin)
        counts[outcome(item.gold, final)] += 1
        g_norm = "CHAT" if item.gold in CHAT_ALIASES else item.gold
        p_norm = "CHAT" if final in CHAT_ALIASES else final
        if g_norm != "CHAT":
            counts["spec_total"] += 1
            if p_norm == g_norm:
                counts["spec_hit"] += 1
    return counts


def main():
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core)

    audit_split_and_config(router)
    cfg_sim, cfg_margin = load_config()
    inspect_test50_errors(router, min_sim=cfg_sim, min_margin=cfg_margin)

    print("\n=== 4. BAG-OF-WORDS (TF-IDF) ROUTER BASELINE (SAME DEV_50 -> SINGLE TEST_50) ===")
    bow_scores = build_bow_router(router.ANCHORS)
    dev_q = [x.query for x in DEV_50]
    dev_gold = [x.gold for x in DEV_50]

    best_cost, bow_margin, bow_dev_c = pick_margin(dev_q, dev_gold, bow_scores, harm_weight=3)
    bow_dev_full = eval_split_bow(DEV_50, bow_scores, bow_margin)
    bow_test_full = eval_split_bow(TEST_50, bow_scores, bow_margin)

    n_dev = len(DEV_50)
    n_test = len(TEST_50)
    print(f"BoW chosen margin on DEV_50 (harm_weight=3): {bow_margin:.2f} (dev cost={best_cost})")
    print(
        f"BoW DEV_50  (N={n_dev}): correct={bow_dev_full['correct']}/{n_dev} ({100.0*bow_dev_full['correct']/n_dev:.1f}%) | "
        f"safe_miss={bow_dev_full['safe_miss']}/{n_dev} | harmful={bow_dev_full['harmful']}/{n_dev} | "
        f"coverage={bow_dev_full['spec_hit']}/{bow_dev_full['spec_total']} ({100.0*bow_dev_full['spec_hit']/max(1,bow_dev_full['spec_total']):.1f}%)"
    )
    print(
        f"BoW TEST_50 (N={n_test}): correct={bow_test_full['correct']}/{n_test} ({100.0*bow_test_full['correct']/n_test:.1f}%) | "
        f"safe_miss={bow_test_full['safe_miss']}/{n_test} | harmful={bow_test_full['harmful']}/{n_test} | "
        f"coverage={bow_test_full['spec_hit']}/{bow_test_full['spec_total']} ({100.0*bow_test_full['spec_hit']/max(1,bow_test_full['spec_total']):.1f}%)"
    )


if __name__ == "__main__":
    main()
