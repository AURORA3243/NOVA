import ast
import torch
"""
Clean development & evaluation harness for NOVA-3.
Keeps scoring, split hygiene, and router/DSL checks in one place.
"""

import re
from math import comb
from typing import Dict, List, Tuple
import numpy as np
import torch.nn.functional as F

from nova_custom_core import CustomSplitVRAMNovaCore
from nova_v3_unified import ThresholdedVectorRouter, normalize_dsl
from router_config import load_config
from router_eval_100 import DEV_50, LabeledQuery

CHAT_ALIASES = {"CHAT", "FALLBACK_CHAT"}

# Fresh, disjoint 50-query test set (zero overlap with DEV_50 or router anchors)
FRESH_TEST_50: List[LabeledQuery] = [
    # SENSORIUM (8)
    LabeledQuery("tell me how much free ram is left on this system", "SENSORIUM"),
    LabeledQuery("what is the 1 minute load average right now", "SENSORIUM"),
    LabeledQuery("show available memory on my laptop", "SENSORIUM"),
    LabeledQuery("check current ram and cpu load", "SENSORIUM"),
    LabeledQuery("how much free memory do we have right now", "SENSORIUM"),
    LabeledQuery("inspect ram and load status on this machine", "SENSORIUM"),
    LabeledQuery("is free memory getting low right now", "SENSORIUM"),
    LabeledQuery("report current ram free and cpu load", "SENSORIUM"),

    # Z3_MATH (8)
    LabeledQuery("two routers handle 60 connections together and one handles twice as many", "Z3_MATH"),
    LabeledQuery("find integers x and y where x plus y equals 26 and x is 4 more than y", "Z3_MATH"),
    LabeledQuery("solve for integer variables a and b where a is three times b and a + b = 32", "Z3_MATH"),
    LabeledQuery("two drives store 90 tb combined and the larger one holds twice the smaller", "Z3_MATH"),
    LabeledQuery("find positive integers m and n with sum 21 and difference 5", "Z3_MATH"),
    LabeledQuery("determine integer values for x and y where x + y = 16 and x = 3 * y", "Z3_MATH"),
    LabeledQuery("two jobs take 45 minutes in total and one takes twice as long as the other", "Z3_MATH"),
    LabeledQuery("find integers u and v where u - v = 7 and u + v = 25", "Z3_MATH"),

    # WEB_SEARCH (10)
    LabeledQuery("who won the turing award in 2021", "WEB_SEARCH"),
    LabeledQuery("when was go 1.0 officially released", "WEB_SEARCH"),
    LabeledQuery("who invented the rsa encryption algorithm", "WEB_SEARCH"),
    LabeledQuery("what year was git first released", "WEB_SEARCH"),
    LabeledQuery("who created the vim text editor", "WEB_SEARCH"),
    LabeledQuery("what is the difference between ipv4 and ipv6 headers", "WEB_SEARCH"),
    LabeledQuery("how does zfs copy on write differ from ext4", "WEB_SEARCH"),
    LabeledQuery("when was postgresql first created", "WEB_SEARCH"),
    LabeledQuery("who designed the sed stream editor and when", "WEB_SEARCH"),
    LabeledQuery("what is the difference between symmetric and asymmetric encryption", "WEB_SEARCH"),

    # CODE_GEN (10)
    LabeledQuery("write a python function to transpose a matrix", "CODE_GEN"),
    LabeledQuery("write a bash command to search for a pattern across log files", "CODE_GEN"),
    LabeledQuery("write a python function to remove duplicates from a list", "CODE_GEN"),
    LabeledQuery("write a sql query to list orders above a given amount", "CODE_GEN"),
    LabeledQuery("write a python function to debounce repeated calls", "CODE_GEN"),
    LabeledQuery("write a small python script to parse json lines", "CODE_GEN"),
    LabeledQuery("write a python function to check if a number is prime", "CODE_GEN"),
    LabeledQuery("write a python context manager for temporary directory changes", "CODE_GEN"),
    LabeledQuery("write a python function to split a list into equal chunks", "CODE_GEN"),
    LabeledQuery("write a small python helper to read environment variables safely", "CODE_GEN"),

    # FALLBACK_CHAT: near-misses + short ambiguous queries (14)
    LabeledQuery("explain how consistent hashing works conceptually", "FALLBACK_CHAT"),
    LabeledQuery("what does space complexity mean in plain words", "FALLBACK_CHAT"),
    LabeledQuery("start it now", "FALLBACK_CHAT"),
    LabeledQuery("repeat that step", "FALLBACK_CHAT"),
    LabeledQuery("why did that behave strangely", "FALLBACK_CHAT"),
    LabeledQuery("give me a quick analogy for recursion", "FALLBACK_CHAT"),
    LabeledQuery("how can i keep my focus steady during long debugging", "FALLBACK_CHAT"),
    LabeledQuery("keep it brief", "FALLBACK_CHAT"),
    LabeledQuery("explain deadlocks without heavy jargon", "FALLBACK_CHAT"),
    LabeledQuery("how should i plan a small weekend build", "FALLBACK_CHAT"),
    LabeledQuery("try a simpler approach", "FALLBACK_CHAT"),
    LabeledQuery("what is your take on that", "FALLBACK_CHAT"),
    LabeledQuery("explain idempotency in everyday terms", "FALLBACK_CHAT"),
    LabeledQuery("pause for a moment", "FALLBACK_CHAT"),
]


def norm_q(text: str) -> str:
    return " ".join(text.lower().split())


def verify_disjoint(dev_items: List[LabeledQuery], test_items: List[LabeledQuery], anchors: Dict[str, List[str]]) -> None:
    dev_set = {norm_q(x.query) for x in dev_items}
    test_set = {norm_q(x.query) for x in test_items}
    anc_set = {norm_q(a) for ts in anchors.values() for a in ts}
    assert len(dev_items) == 50, f"Expected 50 dev items, got {len(dev_items)}"
    assert len(test_items) == 50, f"Expected 50 test items, got {len(test_items)}"
    assert not (dev_set & test_set), f"Overlap between DEV and TEST: {dev_set & test_set}"
    assert not (anc_set & (dev_set | test_set)), f"Anchor overlap with queries: {anc_set & (dev_set | test_set)}"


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


def evaluate_split(router: ThresholdedVectorRouter, items: List[LabeledQuery], min_sim: float, min_margin: float) -> Dict[str, object]:
    counts = {"correct": 0, "safe_miss": 0, "harmful": 0, "spec_total": 0, "spec_hit": 0}
    correct_flags: List[bool] = []
    for item in items:
        q_vec = F.normalize(router._embed_last_token(item.query) - router.cone_mean, p=2, dim=0)
        scores = {
            intent: float(F.cosine_similarity(q_vec, c_vec, dim=0))
            for intent, c_vec in router.centroids.items()
        }
        _, final, _, _ = decide_route(scores, min_sim, min_margin)
        out = outcome(item.gold, final)
        counts[out] += 1
        correct_flags.append(out == "correct")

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
        "acc_pct": 100.0 * counts["correct"] / max(1, n),
        "cov_hit": counts["spec_hit"],
        "cov_total": counts["spec_total"],
        "cov_pct": 100.0 * counts["spec_hit"] / spec_n,
        "correct_flags": correct_flags,
    }


def mcnemar_exact(a_correct: List[bool], b_correct: List[bool]) -> Tuple[int, int, float]:
    b = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    c = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return b, c, min(1.0, p)


def main():
    min_sim, min_margin = load_config()
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core, min_sim=min_sim, min_margin=min_margin)

    verify_disjoint(DEV_50, FRESH_TEST_50, router.ANCHORS)
    dev_res = evaluate_split(router, DEV_50, min_sim, min_margin)
    test_res = evaluate_split(router, FRESH_TEST_50, min_sim, min_margin)

    print("=== NOVA-3 CLEAN LAB (DEV_50 & FRESH_TEST_50) ===")
    print(f"Config         : min_sim={min_sim}, min_margin={min_margin}")
    print(
        f"DEV_50         : {dev_res['correct']}/{dev_res['n']} ({dev_res['acc_pct']:.1f}%) | "
        f"safe_miss={dev_res['safe_miss']} | harmful={dev_res['harmful']} | "
        f"coverage={dev_res['cov_hit']}/{dev_res['cov_total']} ({dev_res['cov_pct']:.1f}%)"
    )
    print(
        f"FRESH_TEST_50  : {test_res['correct']}/{test_res['n']} ({test_res['acc_pct']:.1f}%) | "
        f"safe_miss={test_res['safe_miss']} | harmful={test_res['harmful']} | "
        f"coverage={test_res['cov_hit']}/{test_res['cov_total']} ({test_res['cov_pct']:.1f}%)"
    )

    dsl_out, rules = normalize_dsl("x + y = 30; x = 2y")
    print(f"DSL normalizer : {rules} -> {dsl_out.replace(chr(10), ' | ')}")


if __name__ == "__main__":
    main()


# Genuinely unseen sentence structures & messy/compositional prompts (not template number-swaps)
UNSEEN_COMPOSITIONAL_25: List[LabeledQuery] = [
    # SENSORIUM: indirect phrasing, pressure/thermal/resource checks (5)
    LabeledQuery("before i launch a heavy build tell me if memory is tight", "SENSORIUM"),
    LabeledQuery("my fans just spun up whats the load average looking like", "SENSORIUM"),
    LabeledQuery("am i close to swapping out right now", "SENSORIUM"),
    LabeledQuery("give me a quick read on free system memory", "SENSORIUM"),
    LabeledQuery("check if the cpu is pegged at the moment", "SENSORIUM"),

    # Z3_MATH: inverted phrasing, non-standard variable/entity stories, inequalities/offsets (5)
    LabeledQuery("after giving away 7 tokens maya still has twice as many as leo and together they hold 52", "Z3_MATH"),
    LabeledQuery("the second warehouse stores 15 fewer crates than triple the first with 145 across both", "Z3_MATH"),
    LabeledQuery("find three positive integers summing to 30 where each is 2 larger than the previous", "Z3_MATH"),
    LabeledQuery("if alpha exceeds beta by 11 and their combined total is 49 what are both values", "Z3_MATH"),
    LabeledQuery("a budget of 100 is split so design gets 20 more than twice what testing gets", "Z3_MATH"),

    # WEB_SEARCH: current/external specs, historical releases, protocol details (5)
    LabeledQuery("which linux kernel version first merged io_uring", "WEB_SEARCH"),
    LabeledQuery("what consensus algorithm does etcd rely on under the hood", "WEB_SEARCH"),
    LabeledQuery("who authored the original raft consensus paper", "WEB_SEARCH"),
    LabeledQuery("what is the default port and transport protocol for wireguard", "WEB_SEARCH"),
    LabeledQuery("when did python officially remove the gil in an optional free threaded build", "WEB_SEARCH"),

    # CODE_GEN: messy/practical coding requests without "write a python function" prefix (5)
    LabeledQuery("give me a clean regex and python helper to strip ansi color codes from logs", "CODE_GEN"),
    LabeledQuery("need a quick jq or python snippet to flatten nested json keys with dots", "CODE_GEN"),
    LabeledQuery("show how to implement an lru cache in python using collections OrderedDict", "CODE_GEN"),
    LabeledQuery("build a minimal sqlite connection context manager that rolls back on exception", "CODE_GEN"),
    LabeledQuery("i need a systemd user service unit file to restart a python worker on crash", "CODE_GEN"),

    # FALLBACK_CHAT: conceptual explanations, ambiguous follow-ups, personal/meta prompts (5)
    LabeledQuery("why do people say premature optimization is the root of all evil", "FALLBACK_CHAT"),
    LabeledQuery("can you rephrase that last part more clearly", "FALLBACK_CHAT"),
    LabeledQuery("what makes z3 different from a brute force loop conceptually", "FALLBACK_CHAT"),
    LabeledQuery("i feel stuck debugging this late at night any advice", "FALLBACK_CHAT"),
    LabeledQuery("compare trade offs between latency and throughput in plain english", "FALLBACK_CHAT"),
]


def inspect_errors(router: ThresholdedVectorRouter, items: List[LabeledQuery], min_sim: float, min_margin: float, label: str) -> None:
    print(f"\n--- NON-CORRECT ROWS ON {label} ---")
    for item in items:
        q_vec = F.normalize(router._embed_last_token(item.query) - router.cone_mean, p=2, dim=0)
        scores = {
            intent: float(F.cosine_similarity(q_vec, c_vec, dim=0))
            for intent, c_vec in router.centroids.items()
        }
        argmax, final, top, margin = decide_route(scores, min_sim, min_margin)
        out = outcome(item.gold, final)
        if out != "correct":
            print(f"{out:10} | gold={item.gold:13} | argmax={argmax:10} -> final={final:10} | top={top:.3f} margin={margin:.3f} | {item.query}")


def run_extended_lab() -> None:
    min_sim, min_margin = load_config()
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core, min_sim=min_sim, min_margin=min_margin)

    inspect_errors(router, DEV_50, min_sim, min_margin, "DEV_50")

    comp_res = evaluate_split(router, UNSEEN_COMPOSITIONAL_25, min_sim, min_margin)
    print(
        f"\nUNSEEN_COMPOSITIONAL_25 (N={comp_res['n']}): "
        f"{comp_res['correct']}/{comp_res['n']} ({comp_res['acc_pct']:.1f}%) | "
        f"safe_miss={comp_res['safe_miss']} | harmful={comp_res['harmful']} | "
        f"coverage={comp_res['cov_hit']}/{comp_res['cov_total']} ({comp_res['cov_pct']:.1f}%)"
    )
    inspect_errors(router, UNSEEN_COMPOSITIONAL_25, min_sim, min_margin, "UNSEEN_COMPOSITIONAL_25")


def evaluate_max_anchor_dev50() -> None:
    """Tests per-anchor max similarity on DEV_50 to compare against mean-centroid routing."""
    min_sim, min_margin = load_config()
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core, min_sim=0.0, min_margin=min_margin)

    anchor_vecs: Dict[str, List] = {}
    for intent, phrases in router.ANCHORS.items():
        vecs = [
            F.normalize(router._embed_last_token(p) - router.cone_mean, p=2, dim=0)
            for p in phrases
        ]
        anchor_vecs[intent] = vecs

    counts = {"correct": 0, "safe_miss": 0, "harmful": 0, "spec_total": 0, "spec_hit": 0}
    fixed_hijacks = []

    for item in DEV_50:
        q_vec = F.normalize(router._embed_last_token(item.query) - router.cone_mean, p=2, dim=0)
        scores = {
            intent: max(float(F.cosine_similarity(q_vec, a_vec, dim=0)) for a_vec in vecs)
            for intent, vecs in anchor_vecs.items()
        }
        _, final, top, margin = decide_route(scores, min_sim=0.0, min_margin=min_margin)
        out = outcome(item.gold, final)
        counts[out] += 1

        g_norm = "CHAT" if item.gold in CHAT_ALIASES else item.gold
        p_norm = "CHAT" if final in CHAT_ALIASES else final
        if g_norm != "CHAT":
            counts["spec_total"] += 1
            if p_norm == g_norm:
                counts["spec_hit"] += 1

        if item.gold == "WEB_SEARCH" and any(k in item.query.lower() for k in ("linux 1.0", "btrfs", "sqlite")):
            fixed_hijacks.append((item.query, final, round(top, 3), round(margin, 3), out))

    n = len(DEV_50)
    print("\n=== DEV_50 MAX-ANCHOR SCORING CHECK ===")
    print(
        f"DEV_50 (N={n}): {counts['correct']}/{n} ({100.0*counts['correct']/n:.1f}%) | "
        f"safe_miss={counts['safe_miss']} | harmful={counts['harmful']} | "
        f"coverage={counts['spec_hit']}/{counts['spec_total']} ({100.0*counts['spec_hit']/max(1,counts['spec_total']):.1f}%)"
    )
    for q, fin, top, marg, out in fixed_hijacks:
        print(f"  - {q} -> final={fin} (top={top:.3f}, margin={marg:.3f}) [{out}]")


def evaluate_sensorium_web_tweak_dev50(margin_override: float = 0.08) -> None:
    """Tests stronger WEB_SEARCH OS/history anchors on DEV_50 without touching router_config.json."""
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core, min_sim=0.0, min_margin=margin_override)

    # Clone ANCHORS so we don't mutate module globals permanently during an experiment
    tuned_anchors = {k: list(v) for k, v in router.ANCHORS.items()}
    tuned_anchors["WEB_SEARCH"] = tuned_anchors["WEB_SEARCH"] + [
        "linux kernel version release history and filesystem internals",
        "database engine release year and storage architecture",
        "how a filesystem or protocol works under the hood",
        "who created a programming language or tool and when it was released",
    ]

    all_texts = [ex for ex_list in tuned_anchors.values() for ex in ex_list]
    raw_vecs = torch.stack([router._embed_last_token(t) for t in all_texts])
    cone_mean = raw_vecs.mean(dim=0)

    centroids = {}
    for intent, examples in tuned_anchors.items():
        deconed = torch.stack([
            F.normalize(router._embed_last_token(ex) - cone_mean, p=2, dim=0)
            for ex in examples
        ])
        centroids[intent] = F.normalize(deconed.mean(dim=0), p=2, dim=0)

    counts = {"correct": 0, "safe_miss": 0, "harmful": 0, "spec_total": 0, "spec_hit": 0}
    probes = []

    for item in DEV_50:
        q_vec = F.normalize(router._embed_last_token(item.query) - cone_mean, p=2, dim=0)
        scores = {
            intent: float(F.cosine_similarity(q_vec, c_vec, dim=0))
            for intent, c_vec in centroids.items()
        }
        _, final, top, margin = decide_route(scores, min_sim=0.0, min_margin=margin_override)
        out = outcome(item.gold, final)
        counts[out] += 1

        g_norm = "CHAT" if item.gold in CHAT_ALIASES else item.gold
        p_norm = "CHAT" if final in CHAT_ALIASES else final
        if g_norm != "CHAT":
            counts["spec_total"] += 1
            if p_norm == g_norm:
                counts["spec_hit"] += 1

        if item.gold == "WEB_SEARCH" and any(k in item.query.lower() for k in ("linux 1.0", "btrfs", "sqlite")):
            probes.append((item.query, final, top, margin, out))

    n = len(DEV_50)
    print(f"\n=== DEV_50 WEB_SEARCH VS SENSORIUM ANCHOR CHECK (margin={margin_override:.2f}) ===")
    print(
        f"DEV_50 (N={n}): {counts['correct']}/{n} ({100.0*counts['correct']/n:.1f}%) | "
        f"safe_miss={counts['safe_miss']} | harmful={counts['harmful']} | "
        f"coverage={counts['spec_hit']}/{counts['spec_total']} ({100.0*counts['spec_hit']/max(1,counts['spec_total']):.1f}%)"
    )
    for q, fin, top, marg, out in probes:
        print(f"  - {q} -> final={fin} (top={top:.3f}, margin={marg:.3f}) [{out}]")


def evaluate_code_gen_anchors_dev50(margin_override: float = 0.08) -> None:
    """Tests broader CODE_GEN anchors on DEV_50 without touching router_config.json."""
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core, min_sim=0.0, min_margin=margin_override)

    tuned_anchors = {k: list(v) for k, v in router.ANCHORS.items()}
    tuned_anchors["CODE_GEN"] = tuned_anchors["CODE_GEN"] + [
        "write a python function or decorator for data structures or retries",
        "write a sql query with group by or aggregate counts",
        "implement a helper function to parse or transform collections",
        "create a small script or utility function in python or shell",
    ]

    all_texts = [ex for ex_list in tuned_anchors.values() for ex in ex_list]
    raw_vecs = torch.stack([router._embed_last_token(t) for t in all_texts])
    cone_mean = raw_vecs.mean(dim=0)

    centroids = {}
    for intent, examples in tuned_anchors.items():
        deconed = torch.stack([
            F.normalize(router._embed_last_token(ex) - cone_mean, p=2, dim=0)
            for ex in examples
        ])
        centroids[intent] = F.normalize(deconed.mean(dim=0), p=2, dim=0)

    counts = {"correct": 0, "safe_miss": 0, "harmful": 0, "spec_total": 0, "spec_hit": 0}
    code_hits = 0
    code_total = 0

    for item in DEV_50:
        q_vec = F.normalize(router._embed_last_token(item.query) - cone_mean, p=2, dim=0)
        scores = {
            intent: float(F.cosine_similarity(q_vec, c_vec, dim=0))
            for intent, c_vec in centroids.items()
        }
        _, final, _, _ = decide_route(scores, min_sim=0.0, min_margin=margin_override)
        out = outcome(item.gold, final)
        counts[out] += 1

        g_norm = "CHAT" if item.gold in CHAT_ALIASES else item.gold
        p_norm = "CHAT" if final in CHAT_ALIASES else final
        if g_norm != "CHAT":
            counts["spec_total"] += 1
            if p_norm == g_norm:
                counts["spec_hit"] += 1
        if item.gold == "CODE_GEN":
            code_total += 1
            if final == "CODE_GEN":
                code_hits += 1

    n = len(DEV_50)
    print(f"\n=== DEV_50 CODE_GEN ANCHOR CHECK (margin={margin_override:.2f}) ===")
    print(
        f"DEV_50 (N={n}): {counts['correct']}/{n} ({100.0*counts['correct']/n:.1f}%) | "
        f"safe_miss={counts['safe_miss']} | harmful={counts['harmful']} | "
        f"coverage={counts['spec_hit']}/{counts['spec_total']} ({100.0*counts['spec_hit']/max(1,counts['spec_total']):.1f}%) | "
        f"CODE_GEN={code_hits}/{code_total}"
    )


def inspect_code_gen_dev50() -> None:
    """Prints per-query scores and routing decisions for all CODE_GEN items on DEV_50."""
    min_sim, min_margin = load_config()
    core = CustomSplitVRAMNovaCore()
    router = ThresholdedVectorRouter(core, min_sim=min_sim, min_margin=min_margin)

    code_items = [x for x in DEV_50 if x.gold == "CODE_GEN"]
    print(f"\n=== DEV_50 CODE_GEN DIAGNOSTIC (min_sim={min_sim}, min_margin={min_margin}) ===")
    print(f"{'argmax':12} {'final':12} {'top':>6} {'margin':>7} {'out':10}  query")
    for item in code_items:
        q_vec = F.normalize(router._embed_last_token(item.query) - router.cone_mean, p=2, dim=0)
        scores = {
            intent: float(F.cosine_similarity(q_vec, c_vec, dim=0))
            for intent, c_vec in router.centroids.items()
        }
        argmax, final, top, margin = decide_route(scores, min_sim, min_margin)
        out = outcome(item.gold, final)
        print(f"{argmax:12} {final:12} {top:6.3f} {margin:7.3f} {out:10}  {item.query}")


def _parse_z3_linear_dsl(dsl_text: str):
    """Parses `VARS: a, b | CONSTRAINTS: ...` (or newline-separated) into Z3 Ints + constraints."""
    try:
        from z3 import Int, Solver, Or, sat
    except ImportError as exc:
        return None, f"z3 import failed: {exc}"

    if not isinstance(dsl_text, str) or not dsl_text.strip():
        return None, "empty or non-string DSL text"

    vars_line = ""
    cons_line = ""
    for raw_line in dsl_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line and "VARS:" in line.upper() and "CONSTRAINTS:" in line.upper():
            left, right = line.split("|", 1)
            vars_line = left.split(":", 1)[1].strip()
            cons_line = right.split(":", 1)[1].strip()
            break
        if line.upper().startswith("VARS:"):
            vars_line = line.split(":", 1)[1].strip()
        elif line.upper().startswith("CONSTRAINTS:"):
            cons_line = line.split(":", 1)[1].strip()

    if not vars_line or not cons_line:
        return None, "missing VARS or CONSTRAINTS section"

    var_names = [v.strip() for v in vars_line.split(",") if v.strip()]
    if not var_names or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", v) for v in var_names):
        return None, f"invalid variable names: {var_names}"

    z3_vars = {name: Int(name) for name in var_names}
    env = {"__builtins__": {}, **z3_vars}

    exprs = [c.strip() for c in cons_line.split(";") if c.strip()]
    if not exprs:
        return None, "empty CONSTRAINTS list"

    constraints = []
    for expr in exprs:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            return None, f"syntax error in '{expr}': {exc}"
        for node in ast.walk(tree):
            if isinstance(
                node,
                (
                    ast.Call,
                    ast.Attribute,
                    ast.Lambda,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.Import,
                    ast.ImportFrom,
                ),
            ):
                return None, f"disallowed AST construct '{type(node).__name__}' in '{expr}'"
        try:
            compiled = eval(compile(tree, "<dsl>", "eval"), env, {})
        except Exception as exc:
            return None, f"failed evaluating '{expr}': {exc}"
        constraints.append(compiled)

    return (z3_vars, constraints, Solver, Or, sat), "OK"


def verify_dsl_with_uniqueness(raw_dsl: str, prompt_text: str = "") -> Dict[str, object]:
    """Normalizes DSL safely, checks prompt number grounding, solves via Z3, and checks uniqueness."""
    norm_res = normalize_dsl(raw_dsl)
    if isinstance(norm_res, tuple):
        normalized_dsl = norm_res[0] if norm_res and isinstance(norm_res[0], str) else raw_dsl
        rules = norm_res[1] if len(norm_res) > 1 else []
    else:
        normalized_dsl = norm_res if isinstance(norm_res, str) else raw_dsl
        rules = []

    if not isinstance(normalized_dsl, str):
        normalized_dsl = str(raw_dsl or "")

    prompt_nums = re.findall(r"\b\d+\b", prompt_text or "")
    dsl_nums = set(re.findall(r"\b\d+\b", normalized_dsl))
    missing_nums = [n for n in prompt_nums if n not in dsl_nums]

    parsed, parse_msg = _parse_z3_linear_dsl(normalized_dsl)
    if parsed is None:
        return {
            "status": "PARSE_ERROR",
            "reason": parse_msg,
            "rules": rules,
            "missing_prompt_nums": missing_nums,
            "normalized_dsl": normalized_dsl,
            "model": None,
            "unique": False,
        }

    z3_vars, constraints, Solver, Or, sat = parsed
    solver = Solver()
    solver.set("timeout", 500)
    solver.add(*constraints)

    if solver.check() != sat:
        return {
            "status": "UNSAT",
            "reason": "constraints are unsatisfiable or timed out",
            "rules": rules,
            "missing_prompt_nums": missing_nums,
            "normalized_dsl": normalized_dsl,
            "model": None,
            "unique": False,
        }

    m1 = solver.model()
    sol1 = {name: int(m1[var].as_long()) for name, var in z3_vars.items() if m1[var] is not None}

    solver.push()
    solver.add(Or([z3_vars[k] != v for k, v in sol1.items()]))
    is_unique = solver.check() != sat
    solver.pop()

    return {
        "status": "VERIFIED_UNIQUE" if is_unique else "VERIFIED_NON_UNIQUE",
        "reason": "unique integer model" if is_unique else "multiple valid integer models exist",
        "rules": rules,
        "missing_prompt_nums": missing_nums,
        "normalized_dsl": normalized_dsl,
        "model": sol1,
        "unique": is_unique,
    }


def run_z3_verification_check() -> None:
    """Runs verification + uniqueness + prompt-number grounding on sample cases."""
    cases = [
        (
            "Unique linear system with implicit mult",
            "Find integers x and y where x + y = 30 and x = 2y",
            "x + y = 30; x = 2y",
        ),
        (
            "Under-constrained system (non-unique)",
            "Find positive integers x and y where x + y = 20",
            "VARS: x, y | CONSTRAINTS: x > 0; y > 0; x + y == 20",
        ),
        (
            "Contradictory system (UNSAT)",
            "Find x where x = 5 and x = 10",
            "VARS: x | CONSTRAINTS: x == 5; x == 10",
        ),
    ]
    print("\n=== NOVA-3 Z3 + DSL VERIFICATION CHECK ===")
    for label, prompt, raw_dsl in cases:
        res = verify_dsl_with_uniqueness(raw_dsl, prompt_text=prompt)
        print(
            f"- {label}: status={res['status']} | unique={res['unique']} | "
            f"model={res['model']} | missing_nums={res['missing_prompt_nums']} | rules={res['rules']}"
        )

def _extract_math_adjacent_vars(cons_part: str):
    reserved = {"AND", "OR", "NOT", "VARS", "CONSTRAINTS", "Int", "Distinct"}
    candidates = []
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", cons_part):
        tok = m.group(1)
        if tok in reserved or len(tok) > 3:
            continue
        left_ctx = cons_part[max(0, m.start() - 3) : m.start()]
        right_ctx = cons_part[m.end() : min(len(cons_part), m.end() + 4)]
        near_op = bool(
            re.search(r"[=<>+\-*%]$", left_ctx.strip())
            or re.search(r"^[=<>+\-*%0-9]", right_ctx.strip())
        )
        if near_op and tok not in candidates:
            candidates.append(tok)
    return candidates


def repair_dsl_once(raw_dsl: str, prompt_text: str = ""):
    initial = verify_dsl_with_uniqueness(raw_dsl, prompt_text=prompt_text)
    if initial["status"] != "PARSE_ERROR":
        return {
            "attempted_repair": False,
            "repair_steps": [],
            "initial": initial,
            "final": initial,
        }

    steps = []
    candidate = (raw_dsl or "").strip()

    cleaned = re.sub(r"\s+(?:and|also|,)\s+", "; ", candidate, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n+", "; ", cleaned)
    if cleaned != candidate:
        steps.append("joined_clauses_with_semicolon")
        candidate = cleaned

    has_vars = bool(re.search(r"\bVARS\s*:", candidate, flags=re.IGNORECASE))
    has_cons = bool(re.search(r"\bCONSTRAINTS\s*:", candidate, flags=re.IGNORECASE))
    if not has_vars:
        cons_part = candidate.split(":", 1)[1] if has_cons else candidate
        inferred_vars = _extract_math_adjacent_vars(cons_part)
        if inferred_vars:
            body = cons_part.strip()
            candidate = f"VARS: {', '.join(inferred_vars)} | CONSTRAINTS: {body}"
            steps.append(f"inferred_vars_{','.join(inferred_vars)}")
    elif not has_cons and "|" in candidate:
        left, right = candidate.split("|", 1)
        candidate = f"{left.strip()} | CONSTRAINTS: {right.strip()}"
        steps.append("added_CONSTRAINTS_prefix")

    rechecked = verify_dsl_with_uniqueness(candidate, prompt_text=prompt_text)
    return {
        "attempted_repair": True,
        "repair_steps": steps,
        "initial": initial,
        "final": rechecked,
    }

def run_lab_verifier_check() -> None:
    """Runs integrated Z3 verification + 1-step repair checks inside nova_lab.py."""
    res = repair_dsl_once(
        "x + y = 30; x = 2y",
        prompt_text="Find integers x and y where x + y = 30 and x = 2y",
    )
    print("\n=== NOVA_LAB INTEGRATED VERIFIER CHECK ===")
    print("Status:", res["final"]["status"], "| Model:", res["final"]["model"])

# === NOVA_LAB Z3 VERIFIER & 1-STEP REPAIR ===
def format_two_line_dsl(raw_dsl: str) -> str:
    text = (raw_dsl or "").strip()
    upper = text.upper()
    if "VARS:" in upper and "CONSTRAINTS:" in upper and "\n" not in text:
        parts = re.split(r"\s*\|\s*CONSTRAINTS\s*:\s*", text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            vars_part = re.sub(r"^VARS\s*:\s*", "", parts[0].strip(), flags=re.IGNORECASE)
            return f"VARS: {vars_part}\nCONSTRAINTS: {parts[1].strip()}"
    if "VARS:" not in upper and "CONSTRAINTS:" not in upper and "|" in text:
        text = text.replace("|", "; ")
    return text


def _parse_z3_linear_dsl(dsl_text: str):
    try:
        from z3 import Int, Or, Solver, sat
    except ImportError as exc:
        return None, f"z3 import failed: {exc}"

    if not isinstance(dsl_text, str) or not dsl_text.strip():
        return None, "empty or non-string DSL text"

    vars_line = ""
    cons_line = ""
    for raw_line in dsl_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line and "VARS:" in line.upper() and "CONSTRAINTS:" in line.upper():
            left, right = line.split("|", 1)
            vars_line = left.split(":", 1)[1].strip()
            cons_line = right.split(":", 1)[1].strip()
            break
        if line.upper().startswith("VARS:"):
            vars_line = line.split(":", 1)[1].strip()
        elif line.upper().startswith("CONSTRAINTS:"):
            cons_line = line.split(":", 1)[1].strip()

    if not vars_line or not cons_line:
        return None, "missing VARS or CONSTRAINTS section"

    var_names = [v.strip() for v in vars_line.split(",") if v.strip()]
    if not var_names or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", v) for v in var_names):
        return None, f"invalid variable names: {var_names}"

    z3_vars = {name: Int(name) for name in var_names}
    env = {"__builtins__": {}, **z3_vars}

    exprs = [c.strip() for c in cons_line.split(";") if c.strip()]
    if not exprs:
        return None, "empty CONSTRAINTS list"

    constraints = []
    for expr in exprs:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            return None, f"syntax error in '{expr}': {exc}"
        for node in ast.walk(tree):
            if isinstance(
                node,
                (
                    ast.Call,
                    ast.Attribute,
                    ast.Lambda,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.Import,
                    ast.ImportFrom,
                ),
            ):
                return None, f"disallowed AST construct '{type(node).__name__}' in '{expr}'"
        try:
            constraints.append(eval(compile(tree, "<dsl>", "eval"), env, {}))
        except Exception as exc:
            return None, f"failed evaluating '{expr}': {exc}"

    return (z3_vars, constraints, Solver, Or, sat), "OK"


def _detect_fraction_inversion(prompt_text: str, dsl_text: str):
    frac_map = {"half": 2, "one-third": 3, "one-fourth": 4, "one-fifth": 5}
    low_p = (prompt_text or "").lower()
    for word, mult in frac_map.items():
        m = re.search(
            rf"\b([a-z_][a-z0-9_]*)\b[^.;\n]*\b{re.escape(word)}\b[^.;\n]*\b([a-z_][a-z0-9_]*)\b",
            low_p,
        )
        if m:
            small_v, large_v = m.group(1).upper(), m.group(2).upper()
            pat = rf"\b{re.escape(small_v)}\s*==\s*{mult}\s*\*\s*{re.escape(large_v)}\b"
            if re.search(pat, dsl_text, flags=re.IGNORECASE):
                return f"{small_v} == {mult} * {large_v} (expected {large_v} == {mult} * {small_v})"
    return None


def verify_dsl_with_uniqueness(raw_dsl: str, prompt_text: str = ""):
    prepped = format_two_line_dsl(raw_dsl)
    norm_res = normalize_dsl(prepped)
    if isinstance(norm_res, tuple):
        normalized_dsl = norm_res[0] if norm_res and isinstance(norm_res[0], str) else prepped
        rules = norm_res[1] if len(norm_res) > 1 else []
    else:
        normalized_dsl = norm_res if isinstance(norm_res, str) else prepped
        rules = []

    if not isinstance(normalized_dsl, str):
        normalized_dsl = str(prepped or "")

    prompt_nums = re.findall(r"\b\d+\b", prompt_text or "")
    dsl_nums = set(re.findall(r"\b\d+\b", normalized_dsl))
    missing_nums = list(dict.fromkeys(n for n in prompt_nums if n not in dsl_nums))
    inversion_hint = _detect_fraction_inversion(prompt_text, normalized_dsl)

    parsed, parse_msg = _parse_z3_linear_dsl(normalized_dsl)
    if parsed is None:
        return {
            "status": "PARSE_ERROR",
            "reason": parse_msg,
            "rules": rules,
            "missing_prompt_nums": missing_nums,
            "inversion_hint": inversion_hint,
            "normalized_dsl": normalized_dsl,
            "model": None,
            "unique": False,
        }

    z3_vars, constraints, Solver, Or, sat = parsed
    solver = Solver()
    solver.set("timeout", 500)
    solver.add(*constraints)

    if solver.check() != sat:
        return {
            "status": "UNSAT",
            "reason": "constraints are unsatisfiable or timed out",
            "rules": rules,
            "missing_prompt_nums": missing_nums,
            "inversion_hint": inversion_hint,
            "normalized_dsl": normalized_dsl,
            "model": None,
            "unique": False,
        }

    m1 = solver.model()
    sol1 = {name: int(m1[var].as_long()) for name, var in z3_vars.items() if m1[var] is not None}

    solver.push()
    solver.add(Or([z3_vars[k] != v for k, v in sol1.items()]))
    is_unique = solver.check() != sat
    solver.pop()

    return {
        "status": "VERIFIED_UNIQUE" if is_unique else "VERIFIED_NON_UNIQUE",
        "reason": "unique integer model" if is_unique else "multiple valid integer models exist",
        "rules": rules,
        "missing_prompt_nums": missing_nums,
        "inversion_hint": inversion_hint,
        "normalized_dsl": normalized_dsl,
        "model": sol1,
        "unique": is_unique,
    }


def _extract_math_adjacent_vars(cons_part: str):
    reserved = {"AND", "OR", "NOT", "VARS", "CONSTRAINTS", "Int", "Distinct"}
    candidates = []
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", cons_part):
        tok = m.group(1)
        if tok in reserved or len(tok) > 3:
            continue
        left_ctx = cons_part[max(0, m.start() - 3) : m.start()].strip()
        right_ctx = cons_part[m.end() : min(len(cons_part), m.end() + 4)].strip()
        near_op = bool(
            re.search(r"[=<>+\-*%]$", left_ctx)
            or re.search(r"^[=<>+\-*%0-9]", right_ctx)
        )
        if near_op and tok not in candidates:
            candidates.append(tok)
    return candidates


def repair_dsl_once(raw_dsl: str, prompt_text: str = ""):
    initial = verify_dsl_with_uniqueness(raw_dsl, prompt_text=prompt_text)
    if initial["status"] != "PARSE_ERROR":
        return {
            "attempted_repair": False,
            "repair_steps": [],
            "initial": initial,
            "final": initial,
        }

    steps = []
    candidate = (raw_dsl or "").strip()

    has_vars = bool(re.search(r"\bVARS\s*:", candidate, flags=re.IGNORECASE))
    has_cons = bool(re.search(r"\bCONSTRAINTS\s*:", candidate, flags=re.IGNORECASE))
    if not has_vars and not has_cons and "|" in candidate:
        candidate = candidate.replace("|", "; ")
        steps.append("replaced_headerless_pipe_with_semicolon")

    cleaned = re.sub(r"\s+(?:and|also|,)\s+", "; ", candidate, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n+", "; ", cleaned)
    if cleaned != candidate:
        steps.append("joined_clauses_with_semicolon")
        candidate = cleaned

    if not re.search(r"\bVARS\s*:", candidate, flags=re.IGNORECASE):
        inferred_vars = _extract_math_adjacent_vars(candidate)
        if inferred_vars:
            candidate = f"VARS: {', '.join(inferred_vars)} | CONSTRAINTS: {candidate}"
            steps.append(f"inferred_vars_{','.join(inferred_vars)}")

    rechecked = verify_dsl_with_uniqueness(candidate, prompt_text=prompt_text)
    return {
        "attempted_repair": True,
        "repair_steps": steps,
        "initial": initial,
        "final": rechecked,
    }


def run_lab_verifier_check() -> None:
    res = repair_dsl_once(
        "X + Y = 45 | X = 4Y",
        prompt_text="Find X and Y where X + Y = 45 and X = 4Y",
    )
    print("\n=== NOVA_LAB INTEGRATED VERIFIER CHECK ===")
    print("Status:", res["final"]["status"], "| Model:", res["final"]["model"], "| Missing:", res["final"]["missing_prompt_nums"], "| Inversion:", res["final"]["inversion_hint"])
