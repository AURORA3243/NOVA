# --- START OF FILE: nova_micro_llm.py ---
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

r"""
MicroNovaLLM: A lightweight 4-layer custom Transformer for algorithmic induction.
Demonstrates structural digit processing (\d) bypassing naive bigram memorization.
"""

@dataclass
class MicroNovaConfig:
    vocab_size: int = 48          # Active vocab for Word/Number tokens
    dim: int = 128                # d_model
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 2           # 4:1 GQA Compression
    intermediate_size: int = 384
    max_seq_len: int = 128
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.15         # Anti-memorization dropout for SwiGLU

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
def precompute_rope_cos_sin(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos(), emb.sin()

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int = 0):
    seq_len = q.shape[2]
    c = cos[start_pos : start_pos + seq_len, :].unsqueeze(0).unsqueeze(0)
    s = sin[start_pos : start_pos + seq_len, :].unsqueeze(0).unsqueeze(0)
    q_rot = (q * c) + (rotate_half(q) * s)
    k_rot = (k * c) + (rotate_half(k) * s)
    return q_rot, k_rot

# =====================================================================
# PILLAR 3: GQA with 2-Hop Causal Q/K Shift & KV-Cache
# =====================================================================
class GroupedQueryAttention(nn.Module):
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
        self.k_prev_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.k_prev2_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)

        # GQA Cache Buffers
        self.register_buffer("k_cache", torch.zeros(1, cfg.n_kv_heads, cfg.max_seq_len, self.head_dim), persistent=False)
        self.register_buffer("v_cache", torch.zeros(1, cfg.n_kv_heads, cfg.max_seq_len, self.head_dim), persistent=False)
        
        # Stateful X Buffers for 2-Hop Causal Shift during O(T) Decoding
        self.register_buffer("prev_x1_cache", torch.zeros(1, 1, cfg.dim), persistent=False)
        self.register_buffer("prev_x2_cache", torch.zeros(1, 1, cfg.dim), persistent=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int = 0, use_cache: bool = False):
        bsz, seq_len, _ = x.shape

        if seq_len > 1:
            x_prev1 = F.pad(x[:, :-1, :], (0, 0, 1, 0))
            x_prev2 = F.pad(x[:, :-2, :], (0, 0, 2, 0))
        else:
            x_prev1 = self.prev_x1_cache[:bsz]
            x_prev2 = self.prev_x2_cache[:bsz]

        q = (self.q_proj(x) + self.q_prev_proj(x_prev1)).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = (self.k_proj(x) + self.k_prev_proj(x_prev1) + self.k_prev2_proj(x_prev2)).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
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

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int = 0, use_cache: bool = False):
        x = x + self.attn(self.input_norm(x), cos, sin, start_pos=start_pos, use_cache=use_cache)
        x = x + self.mlp(self.post_attn_norm(x))
        return x

class MicroNovaLLM(nn.Module):
    def __init__(self, cfg: MicroNovaConfig):
        super().__init__()
        self.cfg = cfg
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

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, start_pos: int = 0, use_cache: bool = False):
        x = self.tok_embeddings(input_ids)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin, start_pos=start_pos, use_cache=use_cache)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, self.cfg.vocab_size), shift_labels.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int = 36, use_cache: bool = True) -> list[int]:
        self.eval()
        
        if not use_cache:
            ids = torch.tensor([prompt_ids], dtype=torch.long)
            for _ in range(max_new_tokens):
                logits, _ = self(ids[:, -self.cfg.max_seq_len:], start_pos=0, use_cache=False)
                next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                ids = torch.cat([ids, next_id], dim=1)
            return ids[0].tolist()[len(prompt_ids):]

        self.reset_kv_cache()
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        logits, _ = self(inp, start_pos=0, use_cache=True)
        next_token = int(torch.argmax(logits[0, -1, :]).item())
        
        generated_ids = []
        cur_pos = len(prompt_ids)
        
        for _ in range(max_new_tokens - 1):
            if cur_pos >= self.cfg.max_seq_len - 1:
                break
            generated_ids.append(next_token)
            step_inp = torch.tensor([[next_token]], dtype=torch.long)
            logits, _ = self(step_inp, start_pos=cur_pos, use_cache=True)
            next_token = int(torch.argmax(logits[0, -1, :]).item())
            cur_pos += 1
            
        generated_ids.append(next_token)
        return generated_ids

if __name__ == "__main__":
    print("[*] MicroNovaLLM Loaded with 2-Hop Causal Q/K Shift and Decorrelated Digit Training.")
# --- END OF FILE: nova_micro_llm.py ---
