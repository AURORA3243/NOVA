import copy
import json
import time
from collections import Counter
from pathlib import Path

import torch
from nova_ablation_ladder import DSL_SYSTEM_PROMPT, SPLIT_CACHE_PATH
from nova_template_ood_eval import UpgradedOODAblationRunner, wilson_ci

OOD_DATASET_PATH = Path("/home/abhiram/NOVA-3/sourcecode/nova_hard_ood_100.json")
CONSOLIDATED_ADAPTER_DIR = Path("/home/abhiram/NOVA-3/weights/lora_adapters/nova_dsl_lora_v2_ood")


def build_gold_dsl_for_ood_item(item: dict) -> str:
    """Constructs verified ground-truth DSL for the N=20 calibration replay buffer."""
    gt = item["ground_truth"]
    vars_list = list(gt.keys())
    vars_header = f"VARS: {', '.join(vars_list)}"
    bounds = [f"{v} > 0" for v in vars_list]
    p = item["prompt"]
    fam = item["family"]

    eqs = []
    if fam == "ood_type_1":
        # Across three positive clusters P, Q, and R ... Q handles (half|one-third|one-fourth) as many as P, while Q handles D fewer than R. Altogether T.
        v1, v2, v3 = vars_list
        mult = gt[v1] // gt[v2]
        diff = gt[v3] - gt[v2]
        tot = sum(gt.values())
        eqs = [f"{v1} + {v2} + {v3} == {tot}", f"{v1} == {mult} * {v2}", f"{v3} == {v2} + {diff}"]
    elif fam == "ood_type_2":
        v1, v2 = vars_list
        tot = sum(gt.values())
        diff = gt[v1] - gt[v2]
        eqs = [f"{v1} + {v2} == {tot}", f"{v1} - {v2} == {diff}"]
    elif fam == "ood_type_3":
        v1, v2 = vars_list
        tot = sum(gt.values())
        mult = gt[v1] // gt[v2]
        eqs = [f"{v1} + {v2} == {tot}", f"{v1} == {mult} * {v2}"]
    elif fam == "ood_type_4":
        v1, v2 = vars_list
        tot = sum(gt.values())
        nums = [int(x) for x in p.split() if x.isdigit()]
        # total, offset, mult
        tot_n, offset_n, mult_n = nums[0], nums[1], nums[2]
        eqs = [f"{v1} + {v2} == {tot_n}", f"{v1} == {mult_n} * {v2} + {offset_n}"]
    elif fam == "ood_type_5":
        v1, v2 = vars_list
        tot = sum(gt.values())
        mult = gt[v1] // gt[v2]
        eqs = [f"{v1} + {v2} == {tot}", f"{v1} == {mult} * {v2}"]
    elif fam == "ood_type_6":
        # W, X, Y, Z chain
        step1 = gt["Y"] - gt["Z"]
        step2 = gt["X"] - gt["W"]
        tot = sum(gt.values())
        eqs = [
            f"W + X + Y + Z == {tot}",
            f"Y == Z + {step1}",
            f"X == 2 * Y",
            f"W == X - {step2}",
        ]
    elif fam == "ood_type_7":
        v1, v2, v3 = vars_list
        eqs = [
            f"{v1} + {v2} == {gt[v1] + gt[v2]}",
            f"{v2} + {v3} == {gt[v2] + gt[v3]}",
            f"{v1} + {v3} == {gt[v1] + gt[v3]}",
        ]
    elif fam == "ood_type_8":
        tot = sum(gt.values())
        eqs = [
            f"A + B + C + D + E == {tot}",
            "D == E + 4",
            "C == 2 * E",
            "B == C + 6",
            "A == B + D",
        ]
    elif fam == "ood_type_9":
        v1, v2, v3 = vars_list
        tot = sum(gt.values())
        less_amt = gt[v2] - gt[v1]
        more_amt = gt[v3] - gt[v2]
        eqs = [
            f"{v1} + {v2} + {v3} == {tot}",
            f"{v1} == {v2} - {less_amt}",
            f"{v3} == {v2} + {more_amt}",
        ]
    else:
        v1, v2 = vars_list
        tot = sum(gt.values())
        eqs = [f"{v1} + {v2} == {tot}", f"2 * {v1} == 3 * {v2}"]

    return f"{vars_header}\nCONSTRAINTS: {'; '.join(bounds + eqs)}"


def run_regression_gated_ood_consolidation():
    all_ood = json.loads(OOD_DATASET_PATH.read_text(encoding="utf-8"))
    orig_splits = json.loads(SPLIT_CACHE_PATH.read_text(encoding="utf-8"))
    frozen_in_dist_check = orig_splits["frozen_test"][:20]

    # Split HARD_OOD_100 into:
    #   - Calibration Replay Buffer: first 20 items (indices 0..19 -> 2 items per family)
    #   - Held-Out Blind OOD Test : remaining 80 items (indices 20..99 -> 8 items per family)
    replay_ood = all_ood[:20]
    blind_test_ood = all_ood[20:]

    runner = UpgradedOODAblationRunner()

    # Verify gold DSLs on replay_ood before training
    replay_pairs = []
    for item in replay_ood:
        gold_dsl = build_gold_dsl_for_ood_item(item)
        v_res = runner.verifier.verify(item["prompt"], gold_dsl, domain="positive_int", require_unique=True)
        assert v_res["status"] == "VERIFIED_SOUND_AND_UNIQUE" and v_res["solution"] == item["ground_truth"], (
            f"Gold DSL failed verification on {item['id']}: {v_res}"
        )
        replay_pairs.append((item["prompt"], gold_dsl))

    # Mix 20 OOD replay items + 20 original train items to prevent catastrophic forgetting (Balanced Replay)
    from nova_ablation_ladder import build_verified_gold_dsl
    for orig_item in orig_splits["train"][:20]:
        replay_pairs.append((orig_item["prompt"], build_verified_gold_dsl(orig_item)))

    print(f"[+] Built Balanced Experience Replay Buffer: {len(replay_pairs)} verified pairs (20 OOD + 20 Original)")

    # Backup current LoRA weights in case regression gate fails
    backup_lora = {k: v.cpu().clone() for k, v in runner.model.state_dict().items() if "lora_" in k}

    print("[*] Running 4-Epoch Float32 Experience Replay Consolidation...")
    t0 = time.time()
    runner.model.to(torch.float32)
    runner.model.train()
    for name, param in runner.model.named_parameters():
        param.requires_grad = ("lora_" in name)

    optimizer = torch.optim.AdamW([p for p in runner.model.parameters() if p.requires_grad], lr=2.5e-4)

    for epoch in range(1, 5):
        total_loss = 0.0
        for prompt_str, target_dsl in replay_pairs:
            messages = [
                {"role": "system", "content": DSL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt_str},
                {"role": "assistant", "content": target_dsl},
            ]
            full_text = runner.tokenizer.apply_chat_template(messages, tokenize=False)
            inputs = runner.tokenizer(full_text, return_tensors="pt")
            optimizer.zero_grad()
            loss = runner.model(input_ids=inputs.input_ids, labels=inputs.input_ids).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"  [Epoch {epoch}/4 | {time.time()-t0:5.1f}s] Avg Replay Loss: {total_loss/len(replay_pairs):.5f}")

    runner.model.to(torch.bfloat16)
    runner.model.eval()

    # Step 1: Regression Gate Check on Original Frozen Test (N=20)
    print("\n[*] Checking Regression Gate on Original In-Distribution Frozen Test (N=20)...")
    reg_passed = 0
    for item in frozen_in_dist_check:
        raw_dsl = runner.generate_dsl(item["prompt"], use_logit_ban=True, temperature=0.0, max_new_tokens=96)
        res = runner.evaluate_candidate(item, raw_dsl, apply_normalizer=True, enforce_semantic_and_uniqueness=False)
        if res["correct"]:
            reg_passed += 1
    print(f"[+] Regression Gate Score: {reg_passed}/{len(frozen_in_dist_check)} ({100.0*reg_passed/len(frozen_in_dist_check):.1f}%)")

    if reg_passed < len(frozen_in_dist_check):
        print("[!] REGRESSION DETECTED! Rolling back LoRA weights...")
        state = runner.model.state_dict()
        for k, v in backup_lora.items():
            state[k].copy_(v.to(torch.bfloat16))
        return

    CONSOLIDATED_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    runner.model.save_pretrained(str(CONSOLIDATED_ADAPTER_DIR))
    print(f"[+] Regression Gate PASSED! Saved consolidated adapter to {CONSOLIDATED_ADAPTER_DIR}")

    # Step 2: Evaluate on Strictly Held-Out Blind OOD Test Set (N=80)
    runner.run_upgraded_ood_ladder(blind_test_ood, "BLIND_HELD_OUT_OOD_80_POST_REPLAY")


if __name__ == "__main__":
    run_regression_gated_ood_consolidation()
