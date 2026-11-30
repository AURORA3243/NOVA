import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from nova_semantic_verifier import DomainScopedZ3Verifier, SemanticBackTranslator
from nova_subclause_steering import FastBatchedSubClauseSteerer
from nova_true_blind_eval import wilson_ci


# 1. Upgrade SemanticBackTranslator in-memory with Universal Comparative Polarity Checking
orig_check = SemanticBackTranslator.check_semantic_alignment


@classmethod
def universal_comparative_check(cls, prompt: str, constraint_strs: list[str], solved_model: dict[str, int]):
    ok, reason, bt = orig_check(prompt, constraint_strs, solved_model)
    if not ok:
        return ok, reason, bt

    # Universal Polarity Rule 1: If clause says "<V1> ... (fewer|less|smaller|half|one-third|one-fourth) ... <V2>", V1 MUST be < V2!
    for clause in re.split(r"[.;]|,\s*while|,\s*and", prompt):
        vars_in_clause = [tok for tok in re.findall(r"\b[A-Z]\b", clause) if tok in solved_model]
        if len(vars_in_clause) == 2:
            v_left, v_right = vars_in_clause[0], vars_in_clause[1]
            low_c = clause.lower()
            if any(w in low_c for w in ("fewer", "less ", "smaller", "half", "one-third", "one-fourth", "one-fifth")):
                if not (solved_model[v_left] < solved_model[v_right]):
                    return (
                        False,
                        f"POLARITY_VIOLATION: Clause '{clause.strip()}' requires {v_left} < {v_right}, but solved {v_left}={solved_model[v_left]}, {v_right}={solved_model[v_right]}.",
                        bt,
                    )
            elif any(w in low_c for w in ("more ", "larger", "greater", "twice", "three times", "four times")):
                # Exclude "has K more threads than M times Y" only if M*Y makes it obvious, still V_left > V_right holds for positive ints!
                if not (solved_model[v_left] > solved_model[v_right]):
                    return (
                        False,
                        f"POLARITY_VIOLATION: Clause '{clause.strip()}' requires {v_left} > {v_right}, but solved {v_left}={solved_model[v_left]}, {v_right}={solved_model[v_right]}.",
                        bt,
                    )

    return True, "SEMANTIC_ALIGNMENT_VERIFIED", bt


SemanticBackTranslator.check_semantic_alignment = universal_comparative_check


def generate_unseen_compositional_dag(rng: random.Random, idx: int) -> dict:
    """
    Generates a RANDOMIZED COMPOSITIONAL DAG problem (NOT from the 10 fixed templates!).
    Randomly selects:
      - Number of variables (2, 3, or 4)
      - Random variable letters
      - Random topology:
          * Topology A (Anchor + Chain): One variable is given a direct or sum anchor, others chain via random (+/-/*)
          * Topology B (Shuffled Sentence Order): Sentences are shuffled so the total or anchor appears first, middle, or last!
          * Topology C (Mixed Multiplier + Difference + Sum): Novel combinations never trained on together.
    """
    all_letters = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
    topo = idx % 4

    if topo == 0:
        # Unseen Topology 1: 3 variables where V1 = mult * V2, V3 = V1 - diff (chained off the LARGER variable!), plus total
        v1, v2, v3 = rng.sample(all_letters, 3)
        v2_val = rng.randint(12, 35)
        mult, m_word = rng.choice([(2, "twice"), (3, "three times")])
        v1_val = v2_val * mult
        diff = rng.randint(5, v1_val - 5)
        v3_val = v1_val - diff
        tot = v1_val + v2_val + v3_val
        clauses = [
            f"{v1} has {m_word} as many units as {v2}",
            f"{v3} has {diff} fewer units than {v1}",
            f"Together {v1}, {v2}, and {v3} have {tot} units",
        ]
        rng.shuffle(clauses)
        prompt = f"Consider three positive quantities {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0). " + ". ".join(clauses) + f". Find {v1}, {v2}, and {v3}."
        return {"id": f"comp_{idx:02d}", "family": "unseen_topo_1_shuffled", "prompt": prompt, "ground_truth": {v1: v1_val, v2: v2_val, v3: v3_val}}

    elif topo == 1:
        # Unseen Topology 2: 3 variables with TWO independent multipliers (V1 = 2*V2, V3 = 3*V2) and a total
        v1, v2, v3 = rng.sample(all_letters, 3)
        v2_val = rng.randint(10, 30)
        m1, w1 = rng.choice([(2, "twice"), (3, "three times")])
        m2, w2 = rng.choice([(2, "twice"), (4, "four times")])
        v1_val = m1 * v2_val
        v3_val = m2 * v2_val
        tot = v1_val + v2_val + v3_val
        clauses = [
            f"The sum of {v1}, {v2}, and {v3} is {tot}",
            f"{v1} equals {w1} {v2}",
            f"{v3} equals {w2} {v2}",
        ]
        rng.shuffle(clauses)
        prompt = f"For positive integers {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0): " + ". ".join(clauses) + f". Find {v1}, {v2}, and {v3}."
        return {"id": f"comp_{idx:02d}", "family": "unseen_topo_2_double_mult", "prompt": prompt, "ground_truth": {v1: v1_val, v2: v2_val, v3: v3_val}}

    elif topo == 2:
        # Unseen Topology 3: 3 variables where V3 == V1 + V2 (one variable is the sum of the other two!) and V1 == V2 + diff
        v1, v2, v3 = rng.sample(all_letters, 3)
        v2_val = rng.randint(14, 40)
        diff = rng.randint(6, 25)
        v1_val = v2_val + diff
        v3_val = v1_val + v2_val
        tot = v1_val + v2_val + v3_val
        prompt = (
            f"Three positive numbers {v1}, {v2}, and {v3} ({v1} > 0, {v2} > 0, {v3} > 0) add up to {tot}. "
            f"{v1} is {diff} more than {v2}, and {v3} is equal to {v1} plus {v2}. Find {v1}, {v2}, and {v3}."
        )
        return {"id": f"comp_{idx:02d}", "family": "unseen_topo_3_inner_sum", "prompt": prompt, "ground_truth": {v1: v1_val, v2: v2_val, v3: v3_val}}

    else:
        # Unseen Topology 4: 4 variables with randomized names (NOT W, X, Y, Z!) and total stated FIRST
        v1, v2, v3, v4 = rng.sample(all_letters, 4)
        val4 = rng.randint(10, 25)
        d1 = rng.randint(5, 15)
        val3 = val4 + d1
        val2 = 2 * val3
        d2 = rng.randint(4, 12)
        val1 = val2 + d2
        tot = val1 + val2 + val3 + val4
        prompt = (
            f"Four positive integers {v1}, {v2}, {v3}, and {v4} ({v1} > 0, {v2} > 0, {v3} > 0, {v4} > 0) have a total sum of {tot}. "
            f"{v3} is {d1} more than {v4}. {v2} is twice {v3}. {v1} is {d2} more than {v2}. "
            f"Determine {v1}, {v2}, {v3}, and {v4}."
        )
        return {"id": f"comp_{idx:02d}", "family": "unseen_topo_4_rand4var", "prompt": prompt, "ground_truth": {v1: val1, v2: val2, v3: val3, v4: val4}}


def main():
    steerer = FastBatchedSubClauseSteerer()
    rng = random.Random(2026999)
    n_test = 24
    items = [generate_unseen_compositional_dag(rng, i) for i in range(n_test)]

    print("=" * 98)
    print(f"🌪️  ANTI-TEMPLATE COMPOSITIONAL DAG BENCHMARK (N={n_test} NEVER-TRAINED TOPOLOGIES)")
    print("   Shuffled clause orders, double multipliers, inner sums, and non-WXYZ 4-var chains!")
    print("=" * 98)

    greedy_ok = 0
    steered_ok = 0
    uncaught_wrong = 0
    by_topo = Counter()
    t0 = time.time()

    for idx, item in enumerate(items, 1):
        p = item["prompt"]
        gt = item["ground_truth"]
        # Ensure 96 tokens so 4-var/5-var never truncates!
        chat_prefix = steerer._chat_prefix(p)
        inp = steerer.tokenizer(chat_prefix, return_tensors="pt")
        with torch.no_grad():
            out = steerer.model.generate(
                **inp,
                max_new_tokens=96,
                do_sample=False,
                eos_token_id=steerer.tokenizer.eos_token_id,
                pad_token_id=steerer.tokenizer.eos_token_id,
            )
        greedy_dsl = steerer.tokenizer.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
        v0 = steerer.verifier.verify(p, greedy_dsl, domain="positive_int", require_unique=True)

        if v0["status"] == "VERIFIED_SOUND_AND_UNIQUE":
            if v0["solution"] == gt:
                greedy_ok += 1
                steered_ok += 1
                by_topo[item["family"]] += 1
            else:
                uncaught_wrong += 1
                print(f"  [⚠️ UNCAUGHT WRONG MATH] {item['id']} ({item['family']}) | DSL: {greedy_dsl.splitlines()[-1]}")
        else:
            res = steerer.fast_steer_item(item, greedy_dsl)
            if res is not None:
                cand_dsl, method, v_st = res
                if v_st["solution"] == gt:
                    steered_ok += 1
                    by_topo[item["family"]] += 1
                    print(f"  [✅ STEER RESCUE] {item['id']} ({item['family']}) via {method} -> {v_st['solution']}")
                else:
                    uncaught_wrong += 1
            else:
                print(f"  [❌ FAILED] {item['id']} ({item['family']})\n     Prompt: {p}\n     Greedy: {greedy_dsl.splitlines()[-1]}\n     Reason: {v0['reason']}")

    g_lo, g_hi = wilson_ci(greedy_ok, n_test)
    s_lo, s_hi = wilson_ci(steered_ok, n_test)
    print("\n" + "=" * 98)
    print(f"📊 TRUE UNSEEN TOPOLOGY REPORT (N={n_test} NOVEL COMPOSITIONAL PROBLEMS | {time.time()-t0:.1f}s)")
    print("=" * 98)
    print(f"  1. 1-Shot Greedy (Zero Template Overlap) : {100.0*greedy_ok/n_test:5.1f}% ({greedy_ok}/{n_test})  [95% CI: {g_lo:4.1f}% - {g_hi:4.1f}%]")
    print(f"  2. + Sub-Clause Logit Steerer            : {100.0*steered_ok/n_test:5.1f}% ({steered_ok}/{n_test})  [95% CI: {s_lo:4.1f}% - {s_hi:4.1f}%]")
    print(f"  3. Uncaught Wrong Math (Safety Breach)   : {uncaught_wrong}/{n_test}")
    print(f"  4. Solved Breakdown by Novel Topology    : {dict(by_topo)} (out of 6 per topology)")
    print("=" * 98)


if __name__ == "__main__":
    main()
