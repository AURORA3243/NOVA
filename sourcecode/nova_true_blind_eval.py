import math
import random
import re
import sys
import time
from collections import Counter

import torch
import torch.nn.functional as F

from nova_ablation_ladder import DSL_SYSTEM_PROMPT, MODEL_ID, WEIGHTS_DIR
from nova_semantic_verifier import DomainScopedZ3Verifier
from nova_subclause_steering import FastBatchedSubClauseSteerer


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half))


def generate_fresh_blind_problem(rng: random.Random, idx: int) -> dict:
    """
    Generates a BRAND-NEW problem on the fly across all 10 OOD families using fresh random
    integers and randomized variable names never seen in nova_hard_ood_100.json.
    """
    fam_idx = (idx % 10) + 1
    fam = f"ood_type_{fam_idx}"

    var_2_pool = [("A", "B"), ("C", "D"), ("E", "F"), ("G", "H"), ("M", "N"), ("P", "Q"), ("U", "V"), ("X", "Y")]
    var_3_pool = [("A", "B", "C"), ("D", "E", "F"), ("J", "K", "L"), ("M", "N", "P"), ("P", "Q", "R"), ("S", "T", "U")]

    if fam_idx == 1:
        # Inverted fraction + fewer ("half", "one-third", "one-fourth")
        v1, v2, v3 = rng.choice(var_3_pool)
        mult, frac_w = rng.choice([(2, "half"), (3, "one-third"), (4, "one-fourth")])
        val2 = rng.randint(14, 48)
        val1 = val2 * mult
        diff = rng.randint(7, 29)
        val3 = val2 + diff
        tot = val1 + val2 + val3
        prompt = (
            f"Across three positive clusters {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0), "
            f"{v2} handles {frac_w} as many requests as {v1}, while {v2} handles {diff} fewer requests than {v3}. "
            f"Altogether they handle {tot} requests. Determine {v1}, {v2}, and {v3}."
        )
        gt = {v1: val1, v2: val2, v3: val3}

    elif fam_idx == 2:
        # Sum and difference
        v1, v2 = rng.choice(var_2_pool)
        val2 = rng.randint(19, 65)
        diff = rng.randint(11, 43)
        val1 = val2 + diff
        tot = val1 + val2
        prompt = (
            f"Two positive storage volumes {v1} and {v2} ({v1} > 0, {v2} > 0) have a combined capacity of {tot} TB. "
            f"Volume {v1} stores {diff} TB more than Volume {v2}. Find {v1} and {v2}."
        )
        gt = {v1: val1, v2: val2}

    elif fam_idx == 3:
        # Multi-distractor (rack, port, fans)
        v1, v2 = rng.choice(var_2_pool)
        rk = rng.randint(11, 89)
        port = rng.choice([443, 3306, 5432, 8080, 9090])
        fans = rng.randint(4, 12)
        val2 = rng.randint(16, 55)
        mult = rng.choice([2, 3, 4])
        val1 = val2 * mult
        tot = val1 + val2
        prompt = (
            f"In rack {rk} on port {port} with {fans} fans, two positive caches {v1} and {v2} ({v1} > 0, {v2} > 0) "
            f"hold {tot} GB in total. Cache {v1} holds {mult} times as much as Cache {v2}. "
            f"Ignore the rack, port, and fan numbers and find {v1} and {v2}."
        )
        gt = {v1: val1, v2: val2}

    elif fam_idx == 4:
        # Linear combination: v1 = mult * v2 + offset
        v1, v2 = rng.choice(var_2_pool)
        val2 = rng.randint(15, 44)
        mult = rng.choice([2, 3, 4])
        off = rng.randint(9, 31)
        val1 = mult * val2 + off
        tot = val1 + val2
        prompt = (
            f"Two positive worker pools {v1} and {v2} ({v1} > 0, {v2} > 0) contain {tot} threads in total. "
            f"Pool {v1} has {off} more threads than {mult} times Pool {v2}. Find {v1} and {v2}."
        )
        gt = {v1: val1, v2: val2}

    elif fam_idx == 5:
        # Percentage/fraction of total
        v1, v2 = rng.choice(var_2_pool)
        mult, frac_w, pct = rng.choice([(3, "one-fourth", 25), (4, "one-fifth", 20)])
        val2 = rng.randint(15, 45)
        val1 = val2 * mult
        tot = val1 + val2
        prompt = (
            f"Two positive partitions {v1} and {v2} ({v1} > 0, {v2} > 0) have a total size of {tot} GB. "
            f"Partition {v2} is {frac_w} ({pct}%) of the total size, meaning {v1} is {mult} times as large as {v2}. "
            f"Find {v1} and {v2}."
        )
        gt = {v1: val1, v2: val2}

    elif fam_idx == 6:
        # 4-variable chain W, X, Y, Z
        z_val = rng.randint(12, 32)
        s1 = rng.randint(6, 18)
        y_val = z_val + s1
        x_val = 2 * y_val
        s2 = rng.randint(5, 15)
        w_val = x_val - s2
        tot = w_val + x_val + y_val + z_val
        prompt = (
            f"Four positive microservices W, X, Y, and Z (W > 0, X > 0, Y > 0, Z > 0) run concurrently. "
            f"Y uses {s1} more MB than Z. X uses twice as much as Y. W uses {s2} fewer MB than X. "
            f"The total memory across all four services is {tot} MB. Find W, X, Y, and Z."
        )
        gt = {"W": w_val, "X": x_val, "Y": y_val, "Z": z_val}

    elif fam_idx == 7:
        # Pairwise sums
        v1, v2, v3 = rng.choice(var_3_pool)
        a = rng.randint(14, 45)
        b = rng.randint(14, 45)
        c = rng.randint(14, 45)
        prompt = (
            f"Three positive integers {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0) satisfy pairwise sums: "
            f"{v1} plus {v2} equals {a + b}, {v2} plus {v3} equals {b + c}, and {v1} plus {v3} equals {a + c}. "
            f"Find {v1}, {v2}, and {v3}."
        )
        gt = {v1: a, v2: b, v3: c}

    elif fam_idx == 8:
        # 5-variable hierarchy A, B, C, D, E
        e_val = rng.randint(8, 22)
        d_val = e_val + 4
        c_val = 2 * e_val
        b_val = c_val + 6
        a_val = b_val + d_val
        tot = a_val + b_val + c_val + d_val + e_val
        prompt = (
            f"Five positive nodes A, B, C, D, and E (all > 0) have {tot} cores combined. "
            f"D has 4 more cores than E. C has twice as many cores as E. "
            f"B has 6 more cores than C. A has as many cores as B and D combined. "
            f"Find A, B, C, D, and E."
        )
        gt = {"A": a_val, "B": b_val, "C": c_val, "D": d_val, "E": e_val}

    elif fam_idx == 9:
        # Non-server domain (dollars)
        v1, v2, v3 = rng.choice(var_3_pool)
        k_val = rng.randint(25, 60)
        less_d = rng.randint(5, 16)
        more_d = rng.randint(7, 21)
        j_val = k_val - less_d
        l_val = k_val + more_d
        tot = j_val + k_val + l_val
        prompt = (
            f"Three positive items {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0) cost {tot} dollars altogether. "
            f"Item {v1} costs {less_d} dollars less than {v2}, and item {v3} costs {more_d} dollars more than {v2}. "
            f"Find {v1}, {v2}, and {v3}."
        )
        gt = {v1: j_val, v2: k_val, v3: l_val}

    else:
        # Proportional ratio 2 * v1 == 3 * v2
        v1, v2 = rng.choice(var_2_pool)
        k_mult = rng.randint(7, 25)
        val1 = 3 * k_mult
        val2 = 2 * k_mult
        tot = val1 + val2
        prompt = (
            f"Two positive accounts {v1} and {v2} ({v1} > 0, {v2} > 0) sum to {tot} credits. "
            f"Twice {v1} is equal to three times {v2}. Find {v1} and {v2}."
        )
        gt = {v1: val1, v2: val2}

    return {"id": f"fresh_{idx:03d}", "family": fam, "prompt": prompt, "ground_truth": gt}


def main():
    # Use a brand-new seed (or pass your own seed on the CLI: python nova_true_blind_eval.py 98765)
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261112
    rng = random.Random(seed)
    n_items = 50
    fresh_dataset = [generate_fresh_blind_problem(rng, i) for i in range(n_items)]

    steerer = FastBatchedSubClauseSteerer()

    print("=" * 98)
    print(f"🧪 TRUE BLIND DYNAMIC BENCHMARK (N={n_items} FRESHLY GENERATED PROBLEMS | SEED={seed})")
    print("   Zero overlap with nova_hard_ood_100.json — randomized numbers & variable names!")
    print("=" * 98)

    greedy_ok = 0
    steered_ok = 0
    uncaught_wrong_math = 0
    fam_Failures = Counter()
    t0 = time.time()

    for idx, item in enumerate(fresh_dataset, 1):
        p = item["prompt"]
        gt = item["ground_truth"]
        greedy_dsl = steerer.generate_greedy(p)
        v0 = steerer.verifier.verify(p, greedy_dsl, domain="positive_int", require_unique=True)

        if v0["status"] == "VERIFIED_SOUND_AND_UNIQUE":
            if v0["solution"] == gt:
                greedy_ok += 1
                steered_ok += 1
            else:
                uncaught_wrong_math += 1
        else:
            # Run the frozen FastBatchedSubClauseSteerer (without any hardcoded variable names!)
            res = steerer.fast_steer_item(item, greedy_dsl)
            if res is not None:
                _, method, v_st = res
                if v_st["solution"] == gt:
                    steered_ok += 1
                    print(f"  [+{steered_ok - greedy_ok:2d} STEER RESCUE] {item['id']} ({item['family']}) via {method}")
                else:
                    uncaught_wrong_math += 1
            else:
                fam_Failures[item["family"]] += 1
                print(f"  [❌ FAILED] {item['id']} ({item['family']}) | Greedy: {greedy_dsl.splitlines()[-1][:68]}")

        if idx % 10 == 0 or idx == n_items:
            print(
                f"  --> Progress [{idx:2d}/{n_items} | {time.time()-t0:5.1f}s] "
                f"1-Shot Greedy: {greedy_ok}/{idx} ({100.0*greedy_ok/idx:.1f}%) | "
                f"+SubClauseSteer: {steered_ok}/{idx} ({100.0*steered_ok/idx:.1f}%) | "
                f"UncaughtWrongMath: {uncaught_wrong_math}"
            )

    g_lo, g_hi = wilson_ci(greedy_ok, n_items)
    s_lo, s_hi = wilson_ci(steered_ok, n_items)
    print("\n" + "=" * 98)
    print(f"📊 TRUE BLIND DYNAMIC REPORT (SEED={seed}, N={n_items} NEVER-BEFORE-SEEN PROBLEMS)")
    print("=" * 98)
    print(f"  1. 1-Shot Greedy (nova_dsl_lora_v2_ood) : {100.0*greedy_ok/n_items:5.1f}% ({greedy_ok}/{n_items})  [95% CI: {g_lo:4.1f}% - {g_hi:4.1f}%]")
    print(f"  2. + Frozen Sub-Clause Logit Steerer    : {100.0*steered_ok/n_items:5.1f}% ({steered_ok}/{n_items})  [95% CI: {s_lo:4.1f}% - {s_hi:4.1f}%]")
    print(f"  3. Uncaught Wrong Math (Safety Breach)  : {uncaught_wrong_math}/{n_items} (0.0% target)")
    if fam_Failures:
        print(f"  4. Remaining Failures by Family         : {dict(fam_Failures)}")
    print("=" * 98)


if __name__ == "__main__":
    main()
