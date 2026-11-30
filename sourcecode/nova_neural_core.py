# --- START OF FILE: nova_neural_core.py ---
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from nova_foundation import ASTSecurityInterceptor

WEIGHTS_DIR = Path("/home/abhiram/NOVA-3/weights")
ADAPTERS_DIR = WEIGHTS_DIR / "lora_adapters"
ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_HF_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

Z3_TRAINING_PAIRS = [
    (
        "Solve with Z3: A + B == 30 and A == 2 * B.",
        "from z3 import *\nA, B = Ints('A B')\ns = Solver()\ns.add(A + B == 30)\ns.add(A == 2 * B)\nif s.check() == sat:\n    print(s.model())",
    ),
    (
        "Solve with Z3: 3 servers (A, B, C) have 90GB RAM total. A has twice B, and C has 10GB more than B.",
        "from z3 import *\nA, B, C = Ints('A B C')\ns = Solver()\ns.add(A + B + C == 90)\ns.add(A == 2 * B)\ns.add(C == B + 10)\nif s.check() == sat:\n    print(s.model())",
    ),
    (
        "Solve with Z3: 3 switches (S1, S2, S3) handle 120 Gbps. S1 is twice S2. S3 is 20 more than S2.",
        "from z3 import *\nS1, S2, S3 = Ints('S1 S2 S3')\ns = Solver()\ns.add(S1 + S2 + S3 == 120)\ns.add(S1 == 2 * S2)\ns.add(S3 == S2 + 20)\nif s.check() == sat:\n    print(s.model())",
    ),
]


class IndependentNovaEngine:
    def __init__(self, model_id: str = DEFAULT_HF_MODEL):
        self.local_dir = WEIGHTS_DIR / model_id.split("/")[-1]
        torch.set_num_threads(8)

        print(f"[*] Loading Cached Weights from {self.local_dir}...")
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=str(self.local_dir))
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            cache_dir=str(self.local_dir),
            dtype=torch.float32,  # Use float32 for stable CPU backpropagation
            low_cpu_mem_usage=True,
        )
        print(f"[+] Loaded base model in {time.time() - t0:.2f}s!\n")

        # Configure LoRA
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=4,
            lora_alpha=8,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        )
        self.model = get_peft_model(self.base_model, lora_cfg)
        self.model.print_trainable_parameters()
        print()

    def train_z3_lora_weights(self, epochs: int = 8):
        print(f"=== 🧠 TRAINING LORA NEURAL WEIGHTS ({epochs} Epochs on Ryzen 7 CPU) ===")
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=5e-4)

        t0 = time.time()
        for ep in range(1, epochs + 1):
            total_loss = 0.0
            for q, target_code in Z3_TRAINING_PAIRS:
                messages = [
                    {"role": "system", "content": "You are NOVA-Z3. Output ONLY valid Python Z3 code."},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": target_code},
                ]
                full_text = self.tokenizer.apply_chat_template(messages, tokenize=False)
                inputs = self.tokenizer(full_text, return_tensors="pt")

                optimizer.zero_grad()
                outputs = self.model(
                    input_ids=inputs.input_ids,
                    labels=inputs.input_ids,
                )
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(Z3_TRAINING_PAIRS)
            print(f"  -> Epoch {ep:2d}/{epochs} | Loss: {avg_loss:.4f}")

        self.model.eval()
        save_path = ADAPTERS_DIR / "nova_z3_lora"
        self.model.save_pretrained(str(save_path))
        print(f"[+] LoRA Training complete in {time.time() - t0:.1f}s!\n")

    @torch.no_grad()
    def generate_response(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 80) -> str:
        self.model.eval()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")

        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = out_ids[0, inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


if __name__ == "__main__":
    engine = IndependentNovaEngine()
    unseen_test = "Solve with Z3: A + B == 45 and A == 2 * B."

    print("=== 1. BEFORE LORA TRAINING ===")
    print(engine.generate_response("You are NOVA-Z3. Output ONLY valid Python Z3 code.", unseen_test))
    print()

    engine.train_z3_lora_weights(epochs=8)

    print("=== 2. AFTER LORA TRAINING ===")
    after_out = engine.generate_response("You are NOVA-Z3. Output ONLY valid Python Z3 code.", unseen_test)
    print(after_out)

    clean_code = "\n".join(ln for ln in after_out.splitlines() if not ln.strip().startswith("`")).strip()
    safe, ast_msg = ASTSecurityInterceptor.verify_code(clean_code)
    proc = subprocess.run([sys.executable, "-c", clean_code], capture_output=True, text=True, timeout=10)
    print("=====================================================================")
    print(f"  AST Security Check : {'PASS' if safe else 'FAIL'} ({ast_msg})")
    print(f"  Z3 Execution Proof : {proc.stdout.strip() or proc.stderr.strip()}")
    print("=====================================================================")
# --- END OF FILE: nova_neural_core.py ---
