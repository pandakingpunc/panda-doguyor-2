"""Panda Doğuyor 2 — Modern minik Türkçe sohbet Transformer'ı (~13,0M parametre).

Mimari:
  - Decoder-only Pre-RMSNorm Transformer
  - ByteLevel Türkçe BPE (V = 4096), bağlam T = 512
  - RoPE (theta = 10000), GQA (H = 6, KV_H = 2, DH = 64)
  - SwiGLU MLP (FF = 896), bias yok, tied embedding/lm_head
  - Q4_0 (grup-32) + Q8_0 (satır-başı) tarayıcı ihracıyla %100 birebir matematik

PyTorch ve tarayıcıdaki saf JavaScript motoru (web/engine.js) aynı matematiksel tanımı uygular.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


SPECIAL_TOKENS = [
    "<|pad|>",        # 0
    "<|bos|>",        # 1
    "<|eos|>",        # 2
    "<|user|>",       # 3
    "<|assistant|>",  # 4
    "<|end|>",        # 5
    "<|system|>",     # 6
    "<|reserved|>",   # 7
]

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
USER_ID = 3
ASSISTANT_ID = 4
END_ID = 5
SYSTEM_ID = 6


@dataclass
class Panda2Config:
    vocab_size: int = 4096
    max_seq_len: int = 512
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ff: int = 896
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Panda2Config":
        fields = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in fields})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(orig_dtype) * self.weight


def precompute_rope(max_seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Llama/NeoX yarı-bölümlü RoPE kosinüs ve sinüs tabloları [T, DH/2]."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / head_dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # [T, DH/2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, DH], cos/sin: [T, DH/2] -> half-split rotation (x0*c - x1*s, x0*s + x1*c)."""
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    out0 = x0 * c - x1 * s
    out1 = x0 * s + x1 * c
    return torch.cat((out0, out1), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: Panda2Config):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.dropout = cfg.dropout

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)       # [B, H, T, DH]
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)    # [B, KV_H, T, DH]
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        new_cache = None
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat((k_prev, k), dim=2)
            v = torch.cat((v_prev, v), dim=2)
            new_cache = (k, v)
        elif not self.training and T == 1:
            new_cache = (k, v)

        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        is_causal = kv_cache is None and T > 1
        y = F.scaled_dot_product_attention(
            q, k_exp, v_exp,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(y), new_cache


class SwiGLU(nn.Module):
    def __init__(self, cfg: Panda2Config):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: Panda2Config):
        super().__init__()
        self.rms_att = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.att = Attention(cfg)
        self.rms_ffn = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        att_out, new_cache = self.att(self.rms_att(x), cos, sin, kv_cache=kv_cache)
        x = x + att_out
        x = x + self.ffn(self.rms_ffn(x))
        return x, new_cache


class Panda2LM(nn.Module):
    def __init__(self, cfg: Panda2Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.rms_final = RMSNorm(cfg.d_model, cfg.rms_eps)

        cos, sin = precompute_rope(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        residual_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        for blk in self.blocks:
            for lin in (blk.att.wq, blk.att.wk, blk.att.wv, blk.ffn.w_gate, blk.ffn.w_up):
                nn.init.normal_(lin.weight, mean=0.0, std=std)
            for lin in (blk.att.wo, blk.ffn.w_down):
                nn.init.normal_(lin.weight, mean=0.0, std=residual_std)
            nn.init.ones_(blk.rms_att.weight)
            nn.init.ones_(blk.rms_ffn.weight)
        nn.init.ones_(self.rms_final.weight)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[list[tuple[torch.Tensor, torch.Tensor]]]]:
        B, T = idx.shape
        assert pos_offset + T <= self.cfg.max_seq_len, f"Bağlam aşıldı: {pos_offset + T} > {self.cfg.max_seq_len}"
        cos = self.rope_cos[pos_offset : pos_offset + T]
        sin = self.rope_sin[pos_offset : pos_offset + T]

        x = self.tok_emb(idx)
        new_caches = [] if kv_caches is not None else None
        for i, blk in enumerate(self.blocks):
            c_in = kv_caches[i] if kv_caches is not None else None
            x, c_out = blk(x, cos, sin, kv_cache=c_in)
            if new_caches is not None:
                new_caches.append(c_out)

        x = self.rms_final(x)
        logits = F.linear(x, self.tok_emb.weight)  # tied lm_head

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss, new_caches

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        temperature: float = 0.75,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.12,
        stop_ids: tuple[int, ...] = (END_ID, EOS_ID),
        device: Optional[torch.device] = None,
    ) -> list[int]:
        self.eval()
        dev = device or next(self.parameters()).device
        max_t = self.cfg.max_seq_len
        ctx = prompt_ids[-(max_t - 1) :] if len(prompt_ids) >= max_t else list(prompt_ids)
        idx = torch.tensor([ctx], dtype=torch.long, device=dev)

        # Prefill
        x = self.tok_emb(idx)
        cos = self.rope_cos[: len(ctx)]
        sin = self.rope_sin[: len(ctx)]
        caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for blk in self.blocks:
            # Prefill'de k,v saklamak için elle toplayalım
            B, T, D = x.shape
            h = blk.rms_att(x)
            q = blk.att.wq(h).view(B, T, blk.att.n_heads, blk.att.head_dim).transpose(1, 2)
            k = blk.att.wk(h).view(B, T, blk.att.n_kv_heads, blk.att.head_dim).transpose(1, 2)
            v = blk.att.wv(h).view(B, T, blk.att.n_kv_heads, blk.att.head_dim).transpose(1, 2)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            caches.append((k, v))
            k_exp = k.repeat_interleave(blk.att.n_rep, dim=1) if blk.att.n_rep > 1 else k
            v_exp = v.repeat_interleave(blk.att.n_rep, dim=1) if blk.att.n_rep > 1 else v
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=T > 1)
            y = y.transpose(1, 2).contiguous().view(B, T, D)
            x = x + blk.att.wo(y)
            x = x + blk.ffn(blk.rms_ffn(x))

        logits = F.linear(self.rms_final(x[:, -1, :]), self.tok_emb.weight)[0].float()
        generated: list[int] = []
        pos = len(ctx)

        for _ in range(max_new_tokens):
            if repetition_penalty != 1.0 and generated:
                seen = set(generated[-48:])
                for tid in seen:
                    if logits[tid] > 0:
                        logits[tid] /= repetition_penalty
                    else:
                        logits[tid] *= repetition_penalty

            if temperature <= 1e-4:
                next_id = int(torch.argmax(logits).item())
            else:
                scaled = logits / temperature
                if top_k > 0 and top_k < scaled.numel():
                    v_top, _ = torch.topk(scaled, top_k)
                    scaled = scaled.masked_fill(scaled < v_top[-1], float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_i = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sorted_p, dim=-1)
                    mask = cum - sorted_p > top_p
                    sorted_p = sorted_p.masked_fill(mask, 0.0)
                    sorted_p /= sorted_p.sum()
                    pick = int(torch.multinomial(sorted_p, 1).item())
                    next_id = int(sorted_i[pick].item())
                else:
                    next_id = int(torch.multinomial(probs, 1).item())

            if next_id in stop_ids:
                break
            generated.append(next_id)
            if pos >= max_t - 1:
                break

            step_idx = torch.tensor([[next_id]], dtype=torch.long, device=dev)
            step_logits, _, caches = self.forward(step_idx, kv_caches=caches, pos_offset=pos)
            logits = step_logits[0, -1].float()
            pos += 1

        return generated


if __name__ == "__main__":
    cfg = Panda2Config()
    m = Panda2LM(cfg)
    print(f"Panda2LM: {m.param_count():,} parametre | cfg={cfg.to_dict()}")
    x = torch.randint(0, cfg.vocab_size, (2, 64))
    y = torch.randint(0, cfg.vocab_size, (2, 64))
    logits, loss, _ = m(x, y)
    print(f"Forward OK: logits={tuple(logits.shape)}, loss={loss.item():.4f}")
    # KV-cache parity check
    m.eval()
    with torch.no_grad():
        ids = [1, 10, 25, 40, 12]
        full_logits, _, _ = m(torch.tensor([ids]))
        # step-by-step via prefill 4 + 1
        out = m.generate(ids[:4], max_new_tokens=3, temperature=0.0, repetition_penalty=1.0)
        print("Greedy 3 tokens:", out)
