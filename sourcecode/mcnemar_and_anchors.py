import re
from math import comb
from typing import Dict, List, Tuple
import numpy as np
import torch.nn.functional as F

from nova_custom_core import CustomSplitVRAMNovaCore
from nova_v3_unified import ROUTER_CACHE_PATH, ThresholdedVectorRouter
from router_config import load_config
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


def mcnemar_exact(a_correct: List[bool], b_correct: List[bool]) -> Tuple[int, int, float]:
    """a_correct, b_correct: aligned lists of bool, one entry per test query."""
    b = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)  # A right, B wrong
    c = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)  # B right, A wrong
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return b, c, min(1.0, p)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def build_bow_router(anchors: Dict[str, List[str]]):
    docs = [t for ts in anchors.values() for t in ts]
    vocab = sorted({tok for d in docs for tok in _tokenize(d)})
    tok_to_idx = {tok: i for i, tok in enumerate(vocab)}
    n_docs = len(docs)
    n_vocab = len(vocab)

    df = np.zeros(n_vocab, dtype=np.float64)
    for d in docs:
        for tok in set(_tokenize(d)):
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
        return vec / (np.linalg.norm(vec) + 1e-9)

    cents: Dict[str, np.ndarray] = {}
    for k, ts in anchors.items():
        mat = np.stack([tfidf_vec(t) for t in ts], axis=0)
        mean_v = mat.mean(axis=0)
        cents[k] = mean_v / (np.linalg.norm(mean_v) + 1e-9)

    def scores(q: str) -> Dict[str, float]:
        qv = tfidf_vec(q)
        return {k: float(qv @ c) for k, c in cents.items()}

    return scores


def add_hard_negative_chat_anchors(router: ThresholdedVectorRouter) -> None:
    """Adds fresh personal/wellness/productivity CHAT anchors (never copied from TEST_50)."""
    hard_neg_chat = [
        "how can i stay energized during long study sessions",
        "tips for better sleep and morning focus",
        "how do i balance work and personal time",
        "ways to stay calm before an exam or interview",
    ]
    existing = {p.strip().lower() for p in router.ANCHORS["CHAT"]}
    for phrase in hard_neg_chat:
        if phrase.lower() not in existing:
            router.ANCHORS["CHAT"].append(phrase)
    if ROUTER_CACHE_PATH.exists():
        ROUTER_CACHE_PATH.unlink()
    router._calibrate()


def main():
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core)
    add_hard_negative_chat_anchors(router)

    min_sim, min_margin = load_config()
    bow_scores = build_bow_router(router.ANCHORS)

    hidden_correct_all: List[bool] = []
    bow_correct_all: List[bool] = []
    dev_q_set = {x.query.strip().lower() for x in DEV_50}

    hidden_correct_clean: List[bool] = []
    bow_correct_clean: List[bool] = []

    for item in TEST_50:
        q_vec = F.normalize(router._embed_last_token(item.query) - router.cone_mean, p=2, dim=0)
        h_scores = {
            intent: float(F.cosine_similarity(q_vec, c_vec, dim=0))
            for intent, c_vec in router.centroids.items()
        }
        _, h_final, _, _ = decide(h_scores, min_sim, min_margin)
        _, b_final, _, _ = decide(bow_scores(item.query), 0.0, min_margin)

        h_ok = outcome(item.gold, h_final) == "correct"
        b_ok = outcome(item.gold, b_final) == "correct"
        hidden_correct_all.append(h_ok)
        bow_correct_all.append(b_ok)

        if item.query.strip().lower() not in dev_q_set:
            hidden_correct_clean.append(h_ok)
            bow_correct_clean.append(b_ok)

    b_all, c_all, p_all = mcnemar_exact(hidden_correct_all, bow_correct_all)
    b_cln, c_cln, p_cln = mcnemar_exact(hidden_correct_clean, bow_correct_clean)

    print("=== PAIRED MCNEMAR TEST: DE-CONED HIDDEN-STATE VS. TF-IDF BoW ===")
    print(
        f"All TEST_50 (N={len(TEST_50)}): hidden={sum(hidden_correct_all)}/{len(TEST_50)} | "
        f"bow={sum(bow_correct_all)}/{len(TEST_50)} | hidden-only right={b_all}, bow-only right={c_all}, exact p={p_all:.3f}"
    )
    print(
        f"Leak-free (N={len(hidden_correct_clean)}): hidden={sum(hidden_correct_clean)}/{len(hidden_correct_clean)} | "
        f"bow={sum(bow_correct_clean)}/{len(hidden_correct_clean)} | hidden-only right={b_cln}, bow-only right={c_cln}, exact p={p_cln:.3f}"
    )


if __name__ == "__main__":
    main()
