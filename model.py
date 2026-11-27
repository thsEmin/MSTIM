"""Part B - Decoder-only Transformer (GPT), attention written by hand."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 1024
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    # Ablation switches (Part E). Defaults = the spec model.
    use_pos_emb: bool = True   # A1: False removes the position embedding
    post_ln: bool = False      # A2: True uses Post-LN blocks


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        T = config.block_size
        self.register_buffer("mask", torch.tril(torch.ones(T, T)).view(1, 1, T, T), persistent=False)

    def forward(self, x, past_kv=None):
        B, T, C = x.shape
        H, hd = self.n_head, self.head_dim
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, H, hd).transpose(1, 2)  # [B, H, T, hd]
        k = k.view(B, T, H, hd).transpose(1, 2)
        v = v.view(B, T, H, hd).transpose(1, 2)

        if past_kv is not None:  # KV cache: glue the old keys/values in front
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present = (k, v)
        T_past = k.size(2) - T  # how many positions came before these T queries

        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)  # [B, H, T, T_past+T]
        mask = self.mask[:, :, T_past:T_past + T, :T_past + T]
        # att = att.masked_fill(mask == 0, float("-inf"))  # EXPERIMENT: mask switched off
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v  # [B, H, T, hd]
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # merge heads
        return self.c_proj(y), present


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.gelu(x, approximate="tanh")
        x = self.c_proj(x)
        return self.drop(x)


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.post_ln = config.post_ln
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, past_kv=None):
        if self.post_ln:  # A2: x = LN(x + Attn(x)), x = LN(x + MLP(x))
            a, present = self.attn(x, past_kv)
            x = self.ln_1(x + a)
            x = self.ln_2(x + self.mlp(x))
        else:  # Pre-LN (the spec): x = x + Attn(LN1(x)), x = x + MLP(LN2(x))
            a, present = self.attn(self.ln_1(x), past_kv)
            x = x + a
            x = x + self.mlp(self.ln_2(x))
        return x, present


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd) if config.use_pos_emb else None
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight  # weight tying

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None, past_kv=None, use_cache=False):
        """Returns (logits, loss). With use_cache=True returns (logits, loss, new_past_kv)."""
        B, T = idx.shape
        T_past = 0 if past_kv is None else past_kv[0][0].size(2)
        if T_past + T > self.config.block_size:
            raise ValueError(f"sequence length {T_past + T} > block_size {self.config.block_size}")

        x = self.wte(idx)
        if self.wpe is not None:
            pos = torch.arange(T_past, T_past + T, device=idx.device)
            x = x + self.wpe(pos)
        x = self.drop(x)

        presents = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, None if past_kv is None else past_kv[i])
            presents.append(present)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        if use_cache:
            return logits, loss, presents
        return logits, loss

    def num_params(self) -> int:
        unique = {id(p): p for p in self.parameters()}  # tied weights counted once
        return sum(p.numel() for p in unique.values())
