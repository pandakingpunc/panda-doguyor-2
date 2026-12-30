"""Panda Doğuyor 2 — RTX 4060 Pretraining + Mid-Training (Annealing) Betiği.

Özellikler:
  - PyTorch bf16 autocast + SDPA Flash/MemEfficient + fused AdamW
  - uint16 memmap veri akışı (sıfır RAM patlaması, tekrar etmeyen sıralı + karıştırılmış bloklar)
  - Aşama 1: FineWeb-2 temiz Türkçe pretraining (cosine LR)
  - Aşama 2 (--midtrain-bin ile): son %12 adımda doğal Türkçe anlatı + diyalog karışımıyla soğutma (annealing)
  - Ara checkpoint, en iyi val_loss kaydı, --resume devam, periyodik canlı Türkçe örneklem
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from model import BOS_ID, EOS_ID, Panda2Config, Panda2LM


class MemmapStream:
    """uint16 token dosyasından deterministik blok örnekleyici."""

    def __init__(self, bin_path: Path, seq_len: int, seed: int = 42):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)
        self.seq_len = seq_len
        self.n_blocks = (self.n_tokens - 1) // seq_len
        assert self.n_blocks > 0, f"Veri çok küçük: {self.n_tokens} < {seq_len + 1}"
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(self.n_blocks)
        self.cursor = 0
        self.epoch = 0

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cursor + batch_size > self.n_blocks:
            self.epoch += 1
            self.order = self.rng.permutation(self.n_blocks)
            self.cursor = 0
        idxs = self.order[self.cursor : self.cursor + batch_size]
        self.cursor += batch_size

        T = self.seq_len
        x = np.empty((batch_size, T), dtype=np.int64)
        y = np.empty((batch_size, T), dtype=np.int64)
        for i, blk in enumerate(idxs):
            s = int(blk) * T
            chunk = self.data[s : s + T + 1]
            x[i] = chunk[:-1]
            y[i] = chunk[1:]
        return torch.from_numpy(x), torch.from_numpy(y)

    def state_dict(self) -> dict:
        return {"cursor": self.cursor, "epoch": self.epoch}

    def load_state_dict(self, st: dict) -> None:
        self.epoch = int(st.get("epoch", 0))
        self.cursor = int(st.get("cursor", 0)) % self.n_blocks


@torch.no_grad()
def evaluate(model: Panda2LM, val_data: np.memmap, seq_len: int, batch_size: int, max_batches: int, device: torch.device) -> float:
    model.eval()
    n_blocks = min((len(val_data) - 1) // seq_len, max_batches * batch_size)
    losses = []
    for start in range(0, n_blocks - batch_size + 1, batch_size):
        x = np.empty((batch_size, seq_len), dtype=np.int64)
        y = np.empty((batch_size, seq_len), dtype=np.int64)
        for i in range(batch_size):
            s = (start + i) * seq_len
            chunk = val_data[s : s + seq_len + 1]
            x[i] = chunk[:-1]
            y[i] = chunk[1:]
        xt = torch.from_numpy(x).to(device, non_blocking=True)
        yt = torch.from_numpy(y).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xt, yt)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def get_lr(step: int, max_steps: int, warmup: int, lr_max: float, lr_min: float) -> float:
    if step < warmup:
        return lr_max * (step + 1) / max(warmup, 1)
    if step >= max_steps:
        return lr_min
    ratio = (step - warmup) / max(max_steps - warmup, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return lr_min + coeff * (lr_max - lr_min)


def make_optimizer(model: Panda2LM, lr: float, wd: float, use_fused: bool) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": wd},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    kwargs = {"lr": lr, "betas": (0.9, 0.95), "eps": 1e-8}
    if use_fused:
        kwargs["fused"] = True
    return torch.optim.AdamW(groups, **kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--midtrain-bin", type=str, default="", help="Son %15 adımda karıştırılacak temiz sohbet/hikâye .bin")
    ap.add_argument("--midtrain-share", type=float, default=0.35)
    ap.add_argument("--out", type=str, default="runs/pretrain")
    ap.add_argument("--steps", type=int, default=8000, help="Toplam optimizasyon adımı")
    ap.add_argument("--bs", type=int, default=32, help="Micro batch size")
    ap.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation (eff batch = bs*grad_accum*512)")
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--lr-min", type=float, default=8e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU gerekli!"

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    cfg = Panda2Config(vocab_size=tok.get_vocab_size())
    model = Panda2LM(cfg).to(device)
    n_params = model.param_count()

    tok_per_step = args.bs * args.grad_accum * cfg.max_seq_len
    total_toks = args.steps * tok_per_step
    print(
        f"Panda Doğuyor 2 Pretrain | {n_params:,} param | GPU={torch.cuda.get_device_name(0)}\n"
        f"  steps={args.steps:,} | micro_bs={args.bs} x accum={args.grad_accum} x T={cfg.max_seq_len} = {tok_per_step:,} tok/adım\n"
        f"  toplam hedef={total_toks/1e6:.1f}M token ({total_toks/n_params:.1f}x Chinchilla)",
        flush=True,
    )

    train_stream = MemmapStream(data_dir / "train_pretrain.bin", cfg.max_seq_len, seed=args.seed)
    val_data = np.memmap(data_dir / "val_pretrain.bin", dtype=np.uint16, mode="r")
    mid_stream = None
    if args.midtrain_bin and Path(args.midtrain_bin).exists():
        mid_stream = MemmapStream(Path(args.midtrain_bin), cfg.max_seq_len, seed=args.seed + 99)
        print(f"Mid-train (soğutma) havuzu aktif: {args.midtrain_bin} ({mid_stream.n_tokens:,} tok)", flush=True)

    opt = make_optimizer(model, lr=args.lr, wd=args.wd, use_fused=True)
    start_step = 0
    best_val = float("inf")

    latest_ckpt = out_dir / "latest.pt"
    if args.resume and latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_val = float(ck.get("best_val", float("inf")))
        if "stream" in ck:
            train_stream.load_state_dict(ck["stream"])
        print(f"Kaldığı yerden devam ediliyor: adım {start_step} (best_val={best_val:.4f})", flush=True)

    log_path = out_dir / "log.jsonl"
    mid_start_step = int(args.steps * 0.85)
    t_start = time.time()
    t_log = time.time()
    loss_acc = 0.0
    loss_n = 0
    tokens_since_log = 0

    prompts = [
        "Türkiye'nin en güzel şehirlerinden biri",
        "Küçük bir panda bir gün ormanda",
        "Yapay zeka teknolojisi günümüzde",
    ]

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        lr = get_lr(step - 1, args.steps, args.warmup, args.lr, args.lr_min)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        use_mid = mid_stream is not None and step >= mid_start_step

        for micro in range(args.grad_accum):
            if use_mid and (micro == args.grad_accum - 1) and (step % 2 == 0 or args.midtrain_share >= 0.5):
                xb, yb = mid_stream.next_batch(args.bs)
            else:
                xb, yb = train_stream.next_batch(args.bs)
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(xb, yb)
                scaled_loss = loss / args.grad_accum
            scaled_loss.backward()
            step_loss += float(loss.item()) / args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        loss_acc += step_loss
        loss_n += 1
        tokens_since_log += tok_per_step

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            now = time.time()
            dt = max(now - t_log, 1e-6)
            tps = tokens_since_log / dt
            avg_loss = loss_acc / max(loss_n, 1)
            elapsed = now - t_start
            eta_s = (args.steps - step) * (tok_per_step / max(tps, 1.0))
            phase = "mid" if use_mid else "pre"
            print(
                f"[{phase}] adım {step:5d}/{args.steps} | loss {avg_loss:.4f} | ppl {math.exp(min(avg_loss, 20)):6.1f} | "
                f"lr {lr:.2e} | gn {grad_norm:.2f} | {tps/1000:5.1f}k tok/s | "
                f"geçen {elapsed/60:4.1f}dk | kalan ~{eta_s/60:4.1f}dk",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "step": step, "phase": phase, "train_loss": round(avg_loss, 5),
                    "lr": lr, "grad_norm": round(grad_norm, 4), "tok_per_sec": round(tps, 1),
                    "elapsed_sec": round(elapsed, 1),
                }) + "\n")
            loss_acc = 0.0
            loss_n = 0
            tokens_since_log = 0
            t_log = now

        if step % args.eval_every == 0 or step == args.steps:
            val_loss = evaluate(model, val_data, cfg.max_seq_len, args.bs, max_batches=40, device=device)
            is_best = val_loss < best_val
            if is_best:
                best_val = val_loss
                torch.save({
                    "cfg": cfg.to_dict(),
                    "model": model.state_dict(),
                    "step": step,
                    "val_loss": val_loss,
                    "train_tokens": step * tok_per_step,
                }, out_dir / "best.pt")
            print(
                f"  >>> VAL adım {step}: val_loss={val_loss:.4f} (ppl={math.exp(min(val_loss, 20)):.2f}) | "
                f"en iyi={best_val:.4f} {'*YENI*' if is_best else ''}",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "val_loss": round(val_loss, 5), "best_val": round(best_val, 5)}) + "\n")

            # Canlı örnek
            for p_txt in prompts[:2]:
                pids = [BOS_ID] + tok.encode(p_txt).ids
                gen = model.generate(pids, max_new_tokens=48, temperature=0.8, top_k=40, top_p=0.9, stop_ids=(EOS_ID,), device=device)
                out_txt = tok.decode(gen).replace("\n", " ")
                print(f"      örnek: {p_txt!r} -> {out_txt!r}", flush=True)
            model.train()

        if step % args.save_every == 0 or step == args.steps:
            torch.save({
                "cfg": cfg.to_dict(),
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "step": step,
                "best_val": best_val,
                "stream": train_stream.state_dict(),
            }, latest_ckpt)

    total_min = (time.time() - t_start) / 60.0
    print(f"PRETRAIN BİTTİ! Toplam süre: {total_min:.2f} dk | En iyi val_loss: {best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
