# --- START OF FILE: nova_ood_eval.py ---
import json
import random
import re
import time
from pathlib import Path

import torch
import z3
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from nova_z3_benchmark import MODEL_ID, SYSTEM_PROMPT, WEIGHTS_DIR, SafeZ3Verifier, build_datasets

ADAPTER_SAVE_PATH = WEIGHTS_DIR / "lora_adapters" / "z3_slot_lora"


def build_ood_adversarial_testset(seed: int = 99) -> list[dict]:
    """
    Generates N=30 Out-of-Distribution (OOD) word problems that break the training templates:
    - Type 1: Distractor numbers (e.g. 'Running kernel 6.12 across 4 racks, two caches X and Y...')
    - Type 2: Inverted/Reversed relational phrasing ('Y is a third of X' instead of 'X is 3 times Y')
    - Type 3: 4-Variable systems (W, X, Y, Z) never seen during 2/3-var training
    """
    rng = random.Random(seed)
    ood_set = []

    for i in range(30):
        ood_type = i % 3

        if ood_type == 0:
            # Type 1: Distractor numbers in the prompt
            distractor_rack = rng.choice([7, 12, 16, 24])
            y_val = rng.randint(15, 50)
            mult = rng.choice([2, 3])
            x_val = mult * y_val
            total = x_val + y_val
            prompt = (
                f"In datacenter rack {distractor_rack}, two memory pools (X and Y) hold a combined {total} GB. "
                f"Pool X holds {mult} times as much as Pool Y. Find X and Y (ignore the rack number)."
            )
            truth = {"X": x_val, "Y": y_val}
            required_nums = [str(total)]

        elif ood_type == 1:
            # Type 2: Reversed phrasing ("B is 15 less than C, and B is half of A")
            b_val = rng.randint(20, 50)
            mult = rng.choice([2, 3])
            offset = rng.randint(8, 25)
            a_val = mult * b_val
            c_val = b_val + offset
            total = a_val + b_val + c_val
            word_mult = "half" if mult == 2 else "one-third"
            prompt = (
                f"Three queues (A, B, C) process {total} jobs in total. "
                f"Queue B processes { word_mult } as many jobs as Queue A, "
                f"and Queue B processes {offset} fewer jobs than Queue C. Find A, B, and C."
            )
            truth = {"A": a_val, "B": b_val, "C": c_val}
            required_nums = [str(total), str(offset)]

        else:
            # Type 3: Unseen 4-Variable System (A, B, C, D)
            d_val = rng.randint(10, 30)
            c_val = d_val + 10
            b_val = 2 * d_val
            a_val = b_val + c_val
            total = a_val + b_val + c_val + d_val
            prompt = (
                f"Four nodes (A, B, C, D) have {total} cores in total. "
                f"C has 10 more than D. B has 2 times as many as D. "
                f"A has as many cores as B and C combined (A == B + C). Find A, B, C, and D."
            )
            truth = {"A": a_val, "B": b_val, "C": c_val, "D": d_val}
            required_nums = [str(total), "10"]

        ood_set.append({
            "type": f"Type {ood_type + 1}",
            "prompt": prompt,
            "ground_truth": truth,
            "required_nums": required_nums,
        })

    return ood_set


def check_ood_roundtrip(raw_llm_output: str, item: dict) -> tuple[bool, str, dict]:
    """
    Performs SafeZ3Verifier check AND generates deterministic error feedback
    if syntax fails, variable count mismatches, or distractor numbers corrupt the equations.
    """
    res = SafeZ3Verifier.solve_and_verify(raw_llm_output, item["prompt"], item["ground_truth"])
    if not res["syntax_valid"]:
        return False, f"Z3 Syntax/Parse Error: {res.get('reason', 'Invalid JSON')}. Output strictly valid JSON.", res

    solved = res["solved"]
    expected_vars = set(item["ground_truth"].keys())
    if set(solved.keys()) != expected_vars:
        return (
            False,
            f"Variable mismatch: expected variables {sorted(expected_vars)}, but got {sorted(solved.keys())}.",
            res,
        )

    # Check if total sum constraint holds on the solved values!
    expected_total = sum(item["ground_truth"].values())
    actual_total = sum(solved.values())
    if actual_total != expected_total:
        return (
            False,
            f"Sum check failed: variables sum to {actual_total}, but the problem states the total is {expected_total}!",
            res,
        )

    return True, "VERIFIED", res


class OODEvaluator:
    def __init__(self):
        local_dir = WEIGHTS_DIR / MODEL_ID.split("/")[-1]
        torch.set_num_threads(8)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(local_dir))
        self.base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, cache_dir=str(local_dir), dtype=torch.float32, low_cpu_mem_usage=True
        )
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"]
        )
        self.model = get_peft_model(self.base_model, lora_cfg)

        if (ADAPTER_SAVE_PATH / "adapter_model.safetensors").exists():
            print(f"[*] Loading saved LoRA adapter from {ADAPTER_SAVE_PATH}...")
            self.model.load_adapter(str(ADAPTER_SAVE_PATH), adapter_name="default")
        else:
            print("[*] Training and saving LoRA adapter once so we never have to retrain from scratch...")
            train_data, _ = build_datasets(seed=42)
            self.model.train()
            opt = torch.optim.AdamW(self.model.parameters(), lr=4e-4)
            for ep in range(1, 5):
                for row in train_data:
                    msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": row["target_json"]},
                    ]
                    inp = self.tokenizer(self.tokenizer.apply_chat_template(msgs, tokenize=False), return_tensors="pt")
                    opt.zero_grad()
                    loss = self.model(input_ids=inp.input_ids, labels=inp.input_ids).loss
                    loss.backward()
                    opt.step()
            self.model.save_pretrained(str(ADAPTER_SAVE_PATH))
            print(f"[+] Saved trained LoRA weights to {ADAPTER_SAVE_PATH}!\n")

    @torch.no_grad()
    def generate(self, messages: list[dict]) -> str:
        self.model.eval()
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")
        out_ids = self.model.generate(
            **inputs, max_new_tokens=100, do_sample=False, eos_token_id=self.tokenizer.eos_token_id
        )
        return self.tokenizer.decode(out_ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    def run_ood_ablation(self, ood_set: list[dict]):
        print(f"[*] Evaluating Trained LoRA on N={len(ood_set)} Out-of-Distribution (Adversarial) Problems...")
        pass_1shot = 0
        pass_with_retry = 0
        syntax_valid_1shot = 0
        verification_gap_cases = 0  # Z3 SAT, but wrong ground-truth answer!

        for idx, item in enumerate(ood_set, 1):
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["prompt"]},
            ]
            out1 = self.generate(msgs)
            ok_roundtrip, feedback, res1 = check_ood_roundtrip(out1, item)

            if res1["syntax_valid"]:
                syntax_valid_1shot += 1
                if not res1["answer_correct"]:
                    verification_gap_cases += 1

            if res1["answer_correct"]:
                pass_1shot += 1
                pass_with_retry += 1
            else:
                # Closed-Loop Verifier Feedback (1 Retry Attempt with Deterministic Error)
                msgs.append({"role": "assistant", "content": out1})
                msgs.append({
                    "role": "user",
                    "content": f"VERIFIER REJECTED: {feedback}\nFix the JSON equations for: {item['prompt']}",
                })
                out2 = self.generate(msgs)
                _, _, res2 = check_ood_roundtrip(out2, item)
                if res2["answer_correct"]:
                    pass_with_retry += 1

            if idx % 10 == 0:
                print(
                    f"    -> OOD Progress {idx:2d}/30 | "
                    f"1-Shot Correct: {pass_1shot}/{idx} | "
                    f"After Verifier Retry: {pass_with_retry}/{idx} | "
                    f"Verification Gap (SAT but Wrong): {verification_gap_cases}"
                )

        n = len(ood_set)
        print("\n==================================================================================")
        print("        OUT-OF-DISTRIBUTION (OOD) STRESS TEST & VERIFICATION GAP REPORT           ")
        print("==================================================================================")
        print(f"  1. OOD Z3 Syntax Validity (1-Shot)          : {(syntax_valid_1shot/n)*100:5.1f}% ({syntax_valid_1shot}/{n})")
        print(f"  2. Verification Gap (Z3 SAT on Wrong Math!) : {(verification_gap_cases/max(syntax_valid_1shot,1))*100:5.1f}% ({verification_gap_cases}/{syntax_valid_1shot} valid SATs were wrong!)")
        print(f"  3. OOD Exact Accuracy (1-Shot LoRA)         : {(pass_1shot/n)*100:5.1f}% ({pass_1shot}/{n})")
        print(f"  4. OOD Exact Accuracy (LoRA + 1 Retry Loop) : {(pass_with_retry/n)*100:5.1f}% ({pass_with_retry}/{n})")
        print("==================================================================================")


if __name__ == "__main__":
    ood_problems = build_ood_adversarial_testset(seed=99)
    evaluator = OODEvaluator()
    evaluator.run_ood_ablation(ood_problems)
# --- END OF FILE: nova_ood_eval.py ---
