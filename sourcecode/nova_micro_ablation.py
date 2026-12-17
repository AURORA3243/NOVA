import math
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from nova_micro_llm import (
    MicroNovaConfig,
    MicroTokenizer,
    RMSNorm,
    SwiGLUMLP,
    precompute_rope_cos_sin,
    apply_rope,
    solve_micro_dsl_with_z3,
)


class AblationGQA(nn.Module):
    """Grouped-Query Attention with toggleable 2-Hop Causal Q/K Shift & Attention Map Recording."""

    def __init__(self, cfg: MicroNovaConfig, use_causal_shift: bool = True):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.use_causal_shift = use_causal_shift

        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

        if use_causal_shift:
            self.q_prev_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
            self.k_prev_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
            self.k_prev2_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)

        self.last_attn_probs = None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, record_attn: bool = False) -> torch.Tensor:
        B, T, C = x.shape

        if self.use_causal_shift:
            x_prev1 = torch.cat([torch.zeros(B, 1, C, device=x.device, dtype=x.dtype), x[:, :-1, :]], dim=1)
            if T > 1:
                x_prev2 = torch.cat([torch.zeros(B, 2, C, device=x.device, dtype=x.dtype), x[:, :-2, :]], dim=1)
            else:
                x_prev2 = torch.zeros(B, 1, C, device=x.device, dtype=x.dtype)
            q = (self.q_proj(x) + self.q_prev_proj(x_prev1)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = (self.k_proj(x) + self.k_prev_proj(x_prev1) + self.k_prev2_proj(x_prev2)).view(
                B, T, self.n_kv_heads, self.head_dim
            ).transpose(1, 2)
        else:
            q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin, start_pos=0)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if T > 1:
            mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
            scores = scores + mask

        probs = F.softmax(scores, dim=-1)
        if record_attn:
            self.last_attn_probs = probs.detach().cpu()

        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


class AblationBlock(nn.Module):
    def __init__(self, cfg: MicroNovaConfig, use_causal_shift: bool):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = AblationGQA(cfg, use_causal_shift=use_causal_shift)
        self.norm2 = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)
        self.dropout = nn.Dropout(0.15)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, record_attn: bool = False) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, record_attn=record_attn)
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x


class AblationMicroNova(nn.Module):
    def __init__(self, cfg: MicroNovaConfig, use_causal_shift: bool = True):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([AblationBlock(cfg, use_causal_shift) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_cos_sin(cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx: torch.Tensor, record_attn: bool = False) -> torch.Tensor:
        x = self.tok_emb(idx)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin, record_attn=record_attn)
        return self.lm_head(self.norm_f(x))

    @torch.no_grad()
    def generate(self, tokenizer: MicroTokenizer, prompt_str: str, max_new_tokens: int = 44) -> str:
        self.eval()
        dev = self.tok_emb.weight.device
        ids = tokenizer.encode(prompt_str)
        eos_id = tokenizer.tok_to_id.get("\n", -1)
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        for _ in range(max_new_tokens):
            if x.shape[1] >= self.cfg.max_seq_len:
                break
            logits = self.forward(x)[:, -1, :]
            next_id = int(torch.argmax(logits, dim=-1).item())
            if next_id == eos_id:
                break
            x = torch.cat([x, torch.tensor([[next_id]], dtype=torch.long, device=dev)], dim=1)
        gen_ids = x[0, len(ids):].tolist()
        return tokenizer.decode(gen_ids)


def build_datasets():
    rng = random.Random(42)
    var2_pairs = [("X", "Y"), ("P", "Q"), ("M", "N")]
    var3_triples = [("A", "B", "C"), ("S", "T", "U")]
    mult2_map = [("twice", 2), ("three times", 3), ("four times", 4)]
    mult3_map = [("half", 2), ("one-third", 3)]

    fam2_forbidden_totals = {72, 135}
    fam3_forbidden_totals = {84, 126}
    fam3_forbidden_offsets = {12, 16}

    fam2_2digit = [n for n in range(20, 100) if n not in fam2_forbidden_totals]
    fam2_3digit = [n for n in range(100, 200) if n not in fam2_forbidden_totals]
    fam3_2digit = [n for n in range(20, 100) if n not in fam3_forbidden_totals]
    fam3_3digit = [n for n in range(100, 200) if n not in fam3_forbidden_totals]
    valid_offsets = [n for n in range(10, 40) if n not in fam3_forbidden_offsets]

    train_data = []
    for i in range(240):
        v1, v2 = rng.choice(var2_pairs)
        mw, mn = rng.choice(mult2_map)
        tot = fam2_2digit[i % len(fam2_2digit)] if i % 2 == 0 else fam2_3digit[i % len(fam2_3digit)]
        rk = rng.randint(10, 99)
        p = f"In rack {rk}, Pool {v1} is {mw} Pool {v2}, sum {tot} -> "
        t = f"VARS: {v1}, {v2} | {v1} + {v2} == {tot}; {v1} == {mn} * {v2}\n"
        train_data.append((p, t))

    for i in range(240):
        v1, v2, v3 = rng.choice(var3_triples)
        mw, mn = rng.choice(mult3_map)
        tot = fam3_2digit[i % len(fam3_2digit)] if i % 2 == 0 else fam3_3digit[i % len(fam3_3digit)]
        off = valid_offsets[i % len(valid_offsets)]
        p = f"Queues {v1}, {v2}, {v3} sum {tot}. {v2} is {mw} {v1}, {v3} is {v2} plus {off} -> "
        t = f"VARS: {v1}, {v2}, {v3} | {v1} + {v2} + {v3} == {tot}; {v1} == {mn} * {v2}; {v3} == {v2} + {off}\n"
        train_data.append((p, t))

    rng.shuffle(train_data)
    train_prompts = {p for p, _ in train_data}

    # Build 50 blind held-out test items with guaranteed integer solutions
    rng_test = random.Random(9999)
    blind_50 = []
    while len(blind_50) < 50:
        if len(blind_50) % 2 == 0:
            v1, v2 = rng_test.choice(var2_pairs)
            mw, mn = rng_test.choice(mult2_map)
            rk = rng_test.randint(11, 98)
            v2_val = rng_test.randint(11, 48)
            tot = v2_val * (mn + 1)
            p = f"In rack {rk}, Pool {v1} is {mw} Pool {v2}, sum {tot} -> "
            t = f"VARS: {v1}, {v2} | {v1} + {v2} == {tot}; {v1} == {mn} * {v2}"
            exp = {v1: v2_val * mn, v2: v2_val}
        else:
            v1, v2, v3 = rng_test.choice(var3_triples)
            mw, mn = rng_test.choice(mult3_map)
            v2_val = rng_test.randint(11, 39)
            v1_val = v2_val * mn
            off = rng_test.randint(11, 39)
            v3_val = v2_val + off
            tot = v1_val + v2_val + v3_val
            p = f"Queues {v1}, {v2}, {v3} sum {tot}. {v2} is {mw} {v1}, {v3} is {v2} plus {off} -> "
            t = f"VARS: {v1}, {v2}, {v3} | {v1} + {v2} + {v3} == {tot}; {v1} == {mn} * {v2}; {v3} == {v2} + {off}"
            exp = {v1: v1_val, v2: v2_val, v3: v3_val}
        if p not in train_prompts:
            blind_50.append((p, t, exp))

    return train_data, blind_50


def measure_attention_diagonal_vs_prompt(model: AblationMicroNova, tokenizer: MicroTokenizer) -> dict:
    probe_seq = "In rack 38, Pool X is twice Pool Y, sum 72 -> VARS: X, Y | X + Y == 7"
    ids = tokenizer.encode(probe_seq)
    tokens = [tokenizer.id_to_tok[i] for i in ids]

    prompt_7_idx = tokens.index("7")
    prompt_2_idx = prompt_7_idx + 1
    curr_t = len(tokens) - 1  # The just-emitted '7' after '=='

    dev = model.tok_emb.weight.device
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    model.eval()
    with torch.no_grad():
        _ = model.forward(x, record_attn=True)

    diag_self_weights = []
    prompt_target_weights = []
    for layer_idx in (-2, -1):
        probs = model.layers[layer_idx].attn.last_attn_probs[0]
        diag_self = float(probs[:, curr_t, curr_t].mean().item())
        prompt_target = float((probs[:, curr_t, prompt_7_idx] + probs[:, curr_t, prompt_2_idx]).max().item())
        diag_self_weights.append(diag_self)
        prompt_target_weights.append(prompt_target)

    return {
        "avg_self_diag_attn": round(sum(diag_self_weights) / len(diag_self_weights), 4),
        "max_prompt_induction_attn": round(max(prompt_target_weights), 4),
    }


def run_ablation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(8)
    train_data, blind_50 = build_datasets()
    tokenizer = MicroTokenizer()
    tokenizer.build_vocab([p + t for p, t in train_data])

    encoded_train = []
    for p, t in train_data:
        p_ids = tokenizer.encode(p)
        full_ids = tokenizer.encode(p + t)
        encoded_train.append((p_ids, full_ids))

    configs = [
        ("1. Standard 4-Layer (NO Causal Shift)", 4, False),
        ("2. Deeper 6-Layer (NO Causal Shift)", 6, False),
        ("3. MicroNova 4-Layer (2-Hop Shift ON)", 4, True),
    ]

    print("=" * 96)
    print(f"🔬 MICRONOVA-LLM MECHANISTIC ABLATION ({device}): CAUSAL SHIFT OFF vs. DEEPER 6L vs. 2-HOP SHIFT ON")
    print("=" * 96)

    for label, n_layers, use_shift in configs:
        torch.manual_seed(42)
        random.seed(42)
        cfg = MicroNovaConfig(n_layers=n_layers, max_seq_len=64)
        model = AblationMicroNova(cfg, use_causal_shift=use_shift).to(device)
        n_params = sum(p.numel() for p in model.parameters())

        epochs = 30
        optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

        t0 = time.time()
        model.train()
        for ep in range(1, epochs + 1):
            rng = random.Random(100 + ep)
            shuffled = encoded_train[:]
            rng.shuffle(shuffled)
            total_loss = 0.0
            steps = 0
            for i in range(0, len(shuffled), 16):
                batch = shuffled[i : i + 16]
                max_l = max(len(x[1]) for x in batch)
                inp = torch.zeros((len(batch), max_l - 1), dtype=torch.long)
                tgt = torch.full((len(batch), max_l - 1), -100, dtype=torch.long)
                for b_i, (p_ids, full_ids) in enumerate(batch):
                    L = len(full_ids) - 1
                    inp[b_i, :L] = torch.tensor(full_ids[:-1], dtype=torch.long)
                    t_tensor = torch.tensor(full_ids[1:], dtype=torch.long)
                    t_tensor[: len(p_ids) - 1] = -100
                    tgt[b_i, :L] = t_tensor
                inp = inp.to(device)
                tgt = tgt.to(device)
                optimizer.zero_grad()
                logits = model(inp)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
                steps += 1
            scheduler.step()

        train_sec = round(time.time() - t0, 1)
        final_loss = total_loss / max(1, steps)

        passed = 0
        self_loops = 0
        sample_pred_72 = model.generate(tokenizer, "In rack 38, Pool X is twice Pool Y, sum 72 -> ")
        for p, _, exp_dict in blind_50:
            pred = model.generate(tokenizer, p)
            solved = solve_micro_dsl_with_z3(pred)
            if solved == exp_dict:
                passed += 1
            for m_num in [tok.rstrip(";") for tok in pred.split() if tok.rstrip(";").isdigit() and len(tok.rstrip(";")) >= 2]:
                if m_num[0] == m_num[1] and m_num not in p:
                    self_loops += 1
                    break

        attn_stats = measure_attention_diagonal_vs_prompt(model, tokenizer)
        print(
            f"\n🔹 {label} ({n_params:,} params | {train_sec}s)\n"
            f"   - Final Train Loss              : {final_loss:.5f}\n"
            f"   - Blind N=50 Z3 Exact Accuracy  : {passed}/50 ({100.0*passed/50:.1f}%)\n"
            f"   - Multi-Digit Self-Loop Errors  : {self_loops}/50\n"
            f"   - Sample ('sum 72') Output      : {sample_pred_72}\n"
            f"   - Attention Probe at '== 7'     : Self-Diagonal Attn={attn_stats['avg_self_diag_attn']} | "
            f"Max Prompt Induction Head Attn={attn_stats['max_prompt_induction_attn']}"
        )


if __name__ == "__main__":
    run_ablation()
