# --- START OF FILE: nova_micro_llm.py ---
import ast
import math
import random
import re
import sys
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import z3

r"""
MicroNovaLLM: A lightweight 4-layer custom Transformer for algorithmic induction.
Includes a 2-Hop Causal Q/K Shift (`q_prev_proj`, `k_prev_proj`, `k_prev2_proj`),
4:1 Grouped-Query Attention with exact stateful O(T) KV-cache parity,
hybrid word + single-digit (\d) tokenization, and live Z3 verification.
"""


@dataclass
class MicroNovaConfig:
    vocab_size: int = 128         # Compact Subword + Single-Digit (0-9) vocabulary
    dim: int = 128                # Embedding / Residual stream dimension (d_model)
    n_layers: int = 4             # Number of Transformer Decoder blocks
    n_heads: int = 8              # Number of Query heads (H_q)
    n_kv_heads: int = 2           # Number of Key/Value heads (H_kv) -> 4:1 GQA ratio
    intermediate_size: int = 384  # SwiGLU hidden expansion dimension
    max_seq_len: int = 128        # Max sequence window
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0          # Zero MLP dropout keeps syntactic DSL structure crisp


# =====================================================================
# PILLAR 0: Hybrid Word + Single-Digit Tokenizer (Zero <unk> on Numbers)
# =====================================================================
class MicroTokenizer:
    r"""
    Words and operators ('Pool', 'twice', 'VARS:', '==') are atomic tokens,
    while numbers are tokenized into individual digits (\d: '0'..'9') so the
    model can synthesize arbitrary multi-digit integers without <unk> collapse.
    """

    TOKEN_PATTERN = re.compile(
        r"VARS:|CONSTRAINTS:|->|==|>=|<=|\n|\d|[A-Za-z_]+|[;,|\+\-\*\/\%><]"
    )

    def __init__(self):
        self.tok_to_id = {"<pad>": 0, "<unk>": 1}
        self.id_to_tok = {0: "<pad>", 1: "<unk>"}
        for d in "0123456789":
            idx = len(self.tok_to_id)
            self.tok_to_id[d] = idx
            self.id_to_tok[idx] = d

    def build_vocab(self, texts: list[str]):
        for txt in texts:
            for tok in self.TOKEN_PATTERN.findall(txt):
                if tok not in self.tok_to_id:
                    idx = len(self.tok_to_id)
                    self.tok_to_id[tok] = idx
                    self.id_to_tok[idx] = tok

    def encode(self, text: str) -> list[int]:
        return [self.tok_to_id.get(t, 1) for t in self.TOKEN_PATTERN.findall(text)]

    def decode(self, ids: list[int]) -> str:
        tokens = [self.id_to_tok.get(i, "") for i in ids if i not in (0, 1)]
        out = " ".join(tokens)
        out = re.sub(r"(?<=\d)\s+(?=\d)", "", out)
        out = re.sub(r"\s+([;,])", r"\1", out)
        return out.strip()


# =====================================================================
# PILLAR 1: RMSNorm
# =====================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


# =====================================================================
# PILLAR 2: Offset-Aware RoPE
# =====================================================================
def precompute_rope_cos_sin(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int = 0,
):
    seq_len = q.shape[2]
    c = cos[start_pos : start_pos + seq_len, :].unsqueeze(0).unsqueeze(0)
    s = sin[start_pos : start_pos + seq_len, :].unsqueeze(0).unsqueeze(0)
    q_rot = (q * c) + (rotate_half(q) * s)
    k_rot = (k * c) + (rotate_half(k) * s)
    return q_rot, k_rot


# =====================================================================
# PILLAR 3: GQA with 2-Hop Causal Q/K Shift & Exact KV-Cache
# =====================================================================
class GroupedQueryAttention(nn.Module):
    """
    Symmetric 2-Hop Causal Shift:
    - Query encodes (x[t], x[t-1], x[t-2]) -> distinguishes '== 10' from '+ 10' (prevents 104 -> 10 truncation).
    - Key encodes (x[t], x[t-1], x[t-2]) -> disambiguates 'sum 126' vs 'plus 16'.
    """

    def __init__(self, cfg: MicroNovaConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads

        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

        # 2-Hop Causal Shift Projections (Hardware Induction Fix)
        self.q_prev_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.q_prev2_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.k_prev_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.k_prev2_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)

        # GQA Cache Buffers
        self.register_buffer(
            "k_cache",
            torch.zeros(1, cfg.n_kv_heads, cfg.max_seq_len, self.head_dim),
            persistent=False,
        )
        self.register_buffer(
            "v_cache",
            torch.zeros(1, cfg.n_kv_heads, cfg.max_seq_len, self.head_dim),
            persistent=False,
        )

        # Stateful X Buffers for 2-Hop Causal Shift during O(T) Decoding
        self.register_buffer("prev_x1_cache", torch.zeros(1, 1, cfg.dim), persistent=False)
        self.register_buffer("prev_x2_cache", torch.zeros(1, 1, cfg.dim), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int = 0,
        use_cache: bool = False,
    ):
        bsz, seq_len, dim = x.shape

        if use_cache and start_pos > 0:
            x_prev1 = torch.cat([self.prev_x1_cache[:bsz], x[:, :-1, :]], dim=1)
            if seq_len == 1:
                x_prev2 = self.prev_x2_cache[:bsz].clone()
            else:
                x_prev2 = torch.cat(
                    [self.prev_x2_cache[:bsz], self.prev_x1_cache[:bsz], x[:, :-2, :]], dim=1
                )
        else:
            z1 = torch.zeros((bsz, 1, dim), dtype=x.dtype, device=x.device)
            x_prev1 = torch.cat([z1, x[:, :-1, :]], dim=1)
            if seq_len > 1:
                z2 = torch.zeros((bsz, 2, dim), dtype=x.dtype, device=x.device)
                x_prev2 = torch.cat([z2, x[:, :-2, :]], dim=1)
            else:
                x_prev2 = z1

        # Compute Q, K, V before updating stateful prev_x caches to avoid in-place aliasing
        q = (self.q_proj(x) + self.q_prev_proj(x_prev1) + self.q_prev2_proj(x_prev2)).view(
            bsz, seq_len, self.n_heads, self.head_dim
        ).transpose(1, 2)
        k = (self.k_proj(x) + self.k_prev_proj(x_prev1) + self.k_prev2_proj(x_prev2)).view(
            bsz, seq_len, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if use_cache:
            if seq_len >= 2:
                self.prev_x2_cache[:bsz] = x[:, -2:-1, :].clone()
                self.prev_x1_cache[:bsz] = x[:, -1:, :].clone()
            else:
                self.prev_x2_cache[:bsz] = self.prev_x1_cache[:bsz].clone()
                self.prev_x1_cache[:bsz] = x[:, -1:, :].clone()

        q, k = apply_rope(q, k, cos, sin, start_pos=start_pos)

        if use_cache:
            end_pos = start_pos + seq_len
            self.k_cache[:bsz, :, start_pos:end_pos, :] = k
            self.v_cache[:bsz, :, start_pos:end_pos, :] = v
            k = self.k_cache[:bsz, :, :end_pos, :]
            v = self.v_cache[:bsz, :, :end_pos, :]

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if seq_len > 1:
            total_len = k.shape[2]
            causal_mask = torch.full((seq_len, total_len), float("-inf"), device=x.device)
            causal_mask = torch.triu(causal_mask, diagonal=1 + start_pos)
            scores = scores + causal_mask

        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out)


# =====================================================================
# PILLAR 4: SwiGLU MLP
# =====================================================================
class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: MicroNovaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.dropout(hidden)


# =====================================================================
# PILLAR 5: Transformer Block & Model
# =====================================================================
class TransformerBlock(nn.Module):
    def __init__(self, cfg: MicroNovaConfig):
        super().__init__()
        self.input_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.post_attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int = 0,
        use_cache: bool = False,
    ):
        x = x + self.attn(self.input_norm(x), cos, sin, start_pos=start_pos, use_cache=use_cache)
        x = x + self.mlp(self.post_attn_norm(x))
        return x


class MicroNovaLLM(nn.Module):
    def __init__(self, cfg: MicroNovaConfig, tokenizer: Optional[MicroTokenizer] = None):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_embeddings.weight

        head_dim = cfg.dim // cfg.n_heads
        cos, sin = precompute_rope_cos_sin(head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def reset_kv_cache(self):
        for layer in self.layers:
            layer.attn.k_cache.zero_()
            layer.attn.v_cache.zero_()
            layer.attn.prev_x1_cache.zero_()
            layer.attn.prev_x2_cache.zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ):
        x = self.tok_embeddings(input_ids)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin, start_pos=start_pos, use_cache=use_cache)
        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.cfg.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 44,
        use_cache: bool = True,
        eos_token_id: int = -1,
    ) -> list[int]:
        self.eval()
        dev = self.tok_embeddings.weight.device

        if not use_cache:
            ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            generated: list[int] = []
            for _ in range(max_new_tokens):
                if ids.shape[1] >= self.cfg.max_seq_len:
                    break
                logits, _ = self(ids[:, -self.cfg.max_seq_len :], start_pos=0, use_cache=False)
                next_id = int(torch.argmax(logits[0, -1, :]).item())
                if next_id == eos_token_id:
                    break
                generated.append(next_id)
                ids = torch.cat([ids, torch.tensor([[next_id]], dtype=torch.long, device=dev)], dim=1)
            return generated

        self.reset_kv_cache()
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        logits, _ = self(inp, start_pos=0, use_cache=True)
        next_token = int(torch.argmax(logits[0, -1, :]).item())

        generated_ids: list[int] = []
        cur_pos = len(prompt_ids)

        for _ in range(max_new_tokens):
            if next_token == eos_token_id or cur_pos >= self.cfg.max_seq_len - 1:
                break
            generated_ids.append(next_token)
            if len(generated_ids) >= max_new_tokens:
                break
            step_inp = torch.tensor([[next_token]], dtype=torch.long, device=dev)
            logits, _ = self(step_inp, start_pos=cur_pos, use_cache=True)
            next_token = int(torch.argmax(logits[0, -1, :]).item())
            cur_pos += 1

        return generated_ids

    @torch.no_grad()
    def generate_text(
        self,
        prompt_str: str,
        tokenizer: Optional[MicroTokenizer] = None,
        max_new_tokens: int = 44,
        use_cache: bool = True,
    ) -> str:
        tok = tokenizer or self.tokenizer
        if tok is None:
            raise ValueError("Tokenizer must be provided to generate_text")
        prompt_ids = tok.encode(prompt_str)
        eos_id = tok.tok_to_id.get("\n", -1)
        gen_ids = self.generate(
            prompt_ids, max_new_tokens=max_new_tokens, use_cache=use_cache, eos_token_id=eos_id
        )
        return tok.decode(gen_ids)


# =====================================================================
# AST-WHITELISTED Z3 SOLVER FOR MICRO-DSL (NO eval())
# =====================================================================
_ALLOWED_AST = (
    ast.Expression,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Mod,
    ast.UnaryOp,
    ast.USub,
    ast.UAdd,
    ast.Name,
    ast.Load,
    ast.Constant,
)


def _ast_to_z3_expr(node: ast.AST, z3_env: dict[str, z3.ArithRef]):
    if not isinstance(node, _ALLOWED_AST):
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")
    if isinstance(node, ast.Expression):
        return _ast_to_z3_expr(node.body, z3_env)
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, int) or isinstance(node.value, bool):
            raise ValueError("Only integer constants allowed")
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in z3_env:
            raise ValueError(f"Undeclared var: {node.id}")
        return z3_env[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _ast_to_z3_expr(node.operand, z3_env)
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.BinOp):
        left = _ast_to_z3_expr(node.left, z3_env)
        right = _ast_to_z3_expr(node.right, z3_env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Mod):
            return left % right
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("Chained comparisons unsupported")
        left = _ast_to_z3_expr(node.left, z3_env)
        right = _ast_to_z3_expr(node.comparators[0], z3_env)
        op = node.ops[0]
        if isinstance(op, ast.Eq):
            return left == right
        if isinstance(op, ast.NotEq):
            return left != right
        if isinstance(op, ast.Lt):
            return left < right
        if isinstance(op, ast.LtE):
            return left <= right
        if isinstance(op, ast.Gt):
            return left > right
        if isinstance(op, ast.GtE):
            return left >= right
    raise ValueError(f"Unsupported AST construct: {ast.dump(node)}")


def solve_micro_dsl_with_z3(dsl_str: str) -> dict[str, int] | None:
    if "|" not in dsl_str:
        return None
    var_part, con_part = dsl_str.split("|", 1)
    var_names = re.findall(r"\b[A-Z]\b", var_part)
    if not var_names:
        return None
    z3_env = {v: z3.Int(v) for v in var_names}
    solver = z3.Solver()
    solver.set("timeout", 500)
    for v in var_names:
        solver.add(z3_env[v] > 0)
    clauses = [c.strip() for c in con_part.split(";") if c.strip()]
    if not clauses:
        return None
    for expr in clauses:
        try:
            tree = ast.parse(expr, mode="eval")
            solver.add(_ast_to_z3_expr(tree, z3_env))
        except Exception:
            return None
    if solver.check() != z3.sat:
        return None
    m = solver.model()
    return {v: m[z3_env[v]].as_long() for v in var_names if m[z3_env[v]] is not None}


def verify_kv_cache_parity(model: MicroNovaLLM, sample_ids: list[int]) -> float:
    """Checks max logit discrepancy between uncached full-sequence and stateful KV-cached decoding."""
    model.eval()
    dev = model.tok_embeddings.weight.device
    ids_t = torch.tensor([sample_ids], dtype=torch.long, device=dev)
    with torch.no_grad():
        full_l, _ = model(ids_t, start_pos=0, use_cache=False)
        model.reset_kv_cache()
        _, _ = model(ids_t[:, :-1], start_pos=0, use_cache=True)
        cached_l, _ = model(ids_t[:, -1:], start_pos=ids_t.shape[1] - 1, use_cache=True)
        return float((full_l[:, -1, :] - cached_l[:, -1, :]).abs().max().item())


def run_blind_50_micro_benchmark() -> dict[str, float]:
    """Trains MicroNovaLLM from scratch and verifies KV-cache parity + blind N=50 integer exact match."""
    torch.manual_seed(42)
    rng = random.Random(9999)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    var2_pairs = [("X", "Y"), ("P", "Q"), ("M", "N")]
    var3_triples = [("A", "B", "C"), ("S", "T", "U")]
    mult2_map = [("twice", 2), ("three times", 3), ("four times", 4)]
    mult3_map = [("half", 2), ("one-third", 3)]

    all_fam2, all_fam3 = [], []
    for v1, v2 in var2_pairs:
        for mw, mn in mult2_map:
            for tot in range(20, 200):
                if tot % (mn + 1) == 0:
                    rk = rng.randint(10, 99)
                    p = f"In rack {rk}, Pool {v1} is {mw} Pool {v2}, sum {tot} -> "
                    t = f"VARS: {v1}, {v2} | {v1} + {v2} == {tot}; {v1} == {mn} * {v2}\n"
                    all_fam2.append((p, t))

    for v1, v2, v3 in var3_triples:
        for mw, mn in mult3_map:
            for tot in range(40, 200):
                for off in range(10, 40, 3):
                    if (tot - off) > 0 and (tot - off) % (mn + 2) == 0:
                        p = f"Queues {v1}, {v2}, {v3} sum {tot}. {v2} is {mw} {v1}, {v3} is {v2} plus {off} -> "
                        t = f"VARS: {v1}, {v2}, {v3} | {v1} + {v2} + {v3} == {tot}; {v1} == {mn} * {v2}; {v3} == {v2} + {off}\n"
                        all_fam3.append((p, t))

    rng.shuffle(all_fam2)
    rng.shuffle(all_fam3)
    blind_tests = all_fam2[:25] + all_fam3[:25]
    train_data = all_fam2[25:265] + all_fam3[25:265]
    rng.shuffle(train_data)

    tokenizer = MicroTokenizer()
    tokenizer.build_vocab([p + t for p, t in train_data + blind_tests])
    cfg = MicroNovaConfig()
    model = MicroNovaLLM(cfg, tokenizer=tokenizer).to(device)

    encoded_train = []
    for p, t in train_data:
        p_ids = tokenizer.encode(p)
        full_ids = tokenizer.encode(p + t)
        inp = torch.tensor(full_ids, dtype=torch.long)
        lbl = inp.clone()
        lbl[: len(p_ids)] = -100
        encoded_train.append((inp, lbl))

    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-4)
    t0 = time.perf_counter()
    model.train()
    for _ in range(30):
        rng.shuffle(encoded_train)
        for i in range(0, len(encoded_train), 16):
            b = encoded_train[i : i + 16]
            ml = max(x[0].size(0) for x in b)
            ib = torch.zeros((len(b), ml), dtype=torch.long)
            lb = torch.full((len(b), ml), -100, dtype=torch.long)
            for r, (inp, lbl) in enumerate(b):
                ib[r, : inp.size(0)] = inp
                lb[r, : lbl.size(0)] = lbl
            ib = ib.to(device)
            lb = lb.to(device)
            optimizer.zero_grad()
            _, loss = model(ib, labels=lb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

    max_diff = verify_kv_cache_parity(model, tokenizer.encode(blind_tests[0][0]))
    passed = 0
    for p, expected_t in blind_tests:
        pred_dsl = model.generate_text(p, use_cache=True)
        z3_pred = solve_micro_dsl_with_z3(pred_dsl)
        z3_exp = solve_micro_dsl_with_z3(expected_t.strip())
        if z3_pred == z3_exp and z3_exp is not None:
            passed += 1
        else:
            print(f"  [MISS] Prompt: {p} | Pred DSL: {pred_dsl!r} (z3={z3_pred}) | Exp: {expected_t.strip()!r} (z3={z3_exp})")

    elapsed = time.perf_counter() - t0
    print("=" * 82)
    print(f"MICRONOVA-LLM 2-HOP SHIFT ({sum(p.numel() for p in model.parameters()):,} params | {elapsed:.1f}s)")
    print(f"  * Stateful KV + 2-Hop Cache Max Logit Diff : {max_diff:.2e}")
    print(f"  * 50-Problem Blind Stress Test             : {passed}/50 ({passed/50*100:.1f}%)")
    print("=" * 82)
    return {"passed": passed, "total": 50, "max_logit_diff": max_diff, "elapsed_s": elapsed}


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        run_blind_50_micro_benchmark()
    else:
        print("[*] MicroNovaLLM Loaded with 2-Hop Causal Q/K Shift (pass --benchmark to run N=50 blind test).")
# --- END OF FILE: nova_micro_llm.py ---
