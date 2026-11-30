import gc
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

WEIGHTS_DIR = Path("/home/abhiram/NOVA-3/weights")
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def get_free_vram_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free_bytes, _ = torch.cuda.mem_get_info()
    return round(free_bytes / (1024 ** 2), 1)


def get_allocated_vram_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.memory_allocated() / (1024 ** 2), 1)


class CustomSplitVRAMNovaCore:
    """
    Custom Nova Core with:
      1. Explicit VRAM budget check (prevents accidental OOM spills).
      2. Embedding lookup offloaded to CPU/DDR5 RAM + Transformer compute on CUDA.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        max_vram_budget_mib: float = 2650.0,
        reserve_headroom_mib: float = 450.0,
    ):
        self.model_id = model_id
        self.max_vram_budget_mib = max_vram_budget_mib
        self.reserve_headroom_mib = reserve_headroom_mib
        self.has_cuda = torch.cuda.is_available()
        self.device = "cuda" if self.has_cuda else "cpu"

        cache_dir = WEIGHTS_DIR / model_id.split("/")[-1]
        cache_dir.mkdir(parents=True, exist_ok=True)

        print(f"[*] Loading tokenizer & backbone: {self.model_id}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=str(cache_dir))

        dtype = torch.float16 if self.has_cuda else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            cache_dir=str(cache_dir),
            dtype=dtype,
            low_cpu_mem_usage=True,
        )

        if self.has_cuda:
            self._apply_split_vram_hooks()
        else:
            self.model.to("cpu")

        self.model.eval()
        print(
            f"[+] Ready on {self.device} | Allocated VRAM: {get_allocated_vram_mib()} MiB "
            f"| Free VRAM: {get_free_vram_mib()} MiB"
        )

    def _apply_split_vram_hooks(self):
        inner = getattr(self.model, "model", self.model)
        embed = getattr(inner, "embed_tokens", None)
        layers = getattr(inner, "layers", None)
        norm = getattr(inner, "norm", None)
        rotary = getattr(inner, "rotary_emb", None)
        lm_head = getattr(self.model, "lm_head", None)

        if embed is None or layers is None:
            self.model.to("cuda")
            return

        # Keep embed_tokens on CPU to save VRAM for Transformer layers
        embed.to("cpu")

        def pre_embed_hook(module, args):
            target_dev = module.weight.device
            if args and hasattr(args[0], "to"):
                idx_aligned = args[0].to(device=target_dev, dtype=torch.long)
                return (idx_aligned,) + args[1:]
            return args

        def post_embed_hook(module, args, output):
            if hasattr(output, "to"):
                return output.to("cuda", non_blocking=True)
            return output

        embed.register_forward_pre_hook(pre_embed_hook)
        embed.register_forward_hook(post_embed_hook)

        # Move Transformer compute blocks and norm onto CUDA
        for layer in layers:
            layer.to("cuda")
        if norm is not None:
            norm.to("cuda")

        if rotary is not None:
            rotary.to("cuda")

            def pre_rotary_hook(module, args):
                new_args = []
                for idx, arg in enumerate(args):
                    if hasattr(arg, "to") and idx in (0, 1):
                        new_args.append(arg.to("cuda"))
                    else:
                        new_args.append(arg)
                return tuple(new_args)

            rotary.register_forward_pre_hook(pre_rotary_hook)

        # Place lm_head on CUDA if enough headroom exists, else keep on CPU with device hooks
        if lm_head is not None:
            free_mib = get_free_vram_mib()
            weight_mib = (lm_head.weight.numel() * lm_head.weight.element_size()) / (1024 ** 2)
            if free_mib > (weight_mib + 180.0):
                lm_head.to("cuda")
            else:
                lm_head.to("cpu")

            def pre_lm_head_hook(module, args):
                target_dev = module.weight.device
                if args and hasattr(args[0], "to"):
                    return (args[0].to(target_dev),) + args[1:]
                return args

            def post_lm_head_hook(module, args, output):
                if hasattr(output, "to"):
                    return output.to("cuda", non_blocking=True)
                return output

            lm_head.register_forward_pre_hook(pre_lm_head_hook)
            lm_head.register_forward_hook(post_lm_head_hook)

    def can_fit_generation(self, prompt_tokens: int, max_new_tokens: int) -> bool:
        if not self.has_cuda:
            return True
        free_mib = get_free_vram_mib()
        alloc_mib = get_allocated_vram_mib()
        est_needed_mib = ((prompt_tokens + max_new_tokens) * 0.25) + 120.0
        within_cap = (alloc_mib + est_needed_mib) <= self.max_vram_budget_mib
        has_headroom = (free_mib - est_needed_mib) >= self.reserve_headroom_mib
        return within_cap and has_headroom

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        system_prompt: str = "You are NOVA Core, a concise and accurate local assistant.",
        max_new_tokens: int = 128,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = f"{system_prompt}\n\nUser: {prompt}\nAssistant:"

        inputs = self.tokenizer(text, return_tensors="pt")
        in_len = inputs["input_ids"].shape[1]

        if self.has_cuda and not self.can_fit_generation(in_len, max_new_tokens):
            max_new_tokens = min(max_new_tokens, 64)

        # Keep inputs on CPU to match model.device (embed_tokens on CPU)
        model_inputs = {k: v.to("cpu") for k, v in inputs.items()}

        t0 = time.perf_counter()
        out_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        dt = time.perf_counter() - t0
        gen_ids = out_ids[0, in_len:]
        reply = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        if self.has_cuda:
            torch.cuda.empty_cache()
        gc.collect()

        print(
            f"[STATS] {dt:.2f}s | Alloc VRAM: {get_allocated_vram_mib()} MiB "
            f"| Free VRAM: {get_free_vram_mib()} MiB"
        )
        return reply


if __name__ == "__main__":
    core = CustomSplitVRAMNovaCore()
    out = core.generate(
        "Explain in two short sentences why keeping embedding lookups in system RAM helps on a 4GB GPU."
    )
    print(f"\nResponse:\n{out}")
