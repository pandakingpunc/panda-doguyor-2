"""Panda Doğuyor 2 — Temiz Pos=0 Dinamik Padding Chat SFT Betiği.

Kritik tasarım:
  - Sohbetler birbirine yapıştırılmaz (NO PACKING)! Her sohbet daima pos=0'dan <|bos|> ile başlar,
    böylece eğitimdeki pozisyon ve dikkat dağılımı canlı çıkarımla %100 birebir aynıdır.
  - Sadece <|assistant|>...<|end|> yanıt tokenlarında cross-entropy loss hesaplanır (user/pad = -100).
  - Dinamik batch padding: her batch yalnız içindeki en uzun sohbete kadar (8'in katına) doldurulur.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import (
    ASSISTANT_ID,
    BOS_ID,
    END_ID,
    EOS_ID,
    PAD_ID,
    USER_ID,
    Panda2Config,
    Panda2LM,
)


def encode_conversation(messages: list[dict], tok: Tokenizer, max_len: int) -> tuple[list[int], list[int]] | None:
    ids: list[int] = [BOS_ID]
    labels: list[int] = [-100]
    has_asst = False

    for msg in messages:
        role = msg.get("role", "").strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        c_ids = tok.encode(content).ids
        if role == "user":
            turn = [USER_ID] + c_ids + [END_ID]
            ids.extend(turn)
            labels.extend([-100] * len(turn))
        elif role == "assistant":
            has_asst = True
            ids.append(ASSISTANT_ID)
            labels.append(-100)
            ids.extend(c_ids)
            labels.extend(c_ids)
            ids.append(END_ID)
            labels.append(END_ID)

    if not has_asst or len(ids) < 6:
        return None
    if len(ids) > max_len + 1:
        ids = ids[: max_len + 1]
        labels = labels[: max_len + 1]

    x = ids[:-1]
    y = labels[1:]
    if not any(v != -100 for v in y):
        return None
    return x, y


def collate_batch(batch: list[tuple[list[int], list[int]]], max_seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    raw_max = max(len(x) for x, _ in batch)
    # 8'in katına yuvarla (Tensor Core uyumlu), max_seq'i aşma
    pad_len = min(max_seq, ((raw_max + 7) // 8) * 8)
    B = len(batch)
    xt = torch.full((B, pad_len), PAD_ID, dtype=torch.long)
    yt = torch.full((B, pad_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        n = min(len(x), pad_len)
        xt[i, :n] = torch.tensor(x[:n], dtype=torch.long)
        yt[i, :n] = torch.tensor(y[:n], dtype=torch.long)
    return xt, yt


def make_length_grouped_batches(examples: list[tuple[list[int], list[int]]], bs: int, seed: int) -> list[list[tuple[list[int], list[int]]]]:
    """Benzer uzunluktaki sohbetleri aynı batch'te gruplayıp batch sırasını karıştırır (sıfır boşa pad)."""
    rng = random.Random(seed)
    # Küçük gürültüyle uzunluğa göre sırala
    noisy = [(len(x) + rng.randint(-12, 12), idx) for idx, (x, _) in enumerate(examples)]
    noisy.sort(key=lambda t: t[0])
    ordered = [examples[idx] for _, idx in noisy]
    batches = [ordered[i : i + bs] for i in range(0, len(ordered), bs)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def eval_sft(model: Panda2LM, val_ex: list[tuple[list[int], list[int]]], bs: int, max_seq: int, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    for i in range(0, len(val_ex), bs):
        xt, yt = collate_batch(val_ex[i : i + bs], max_seq)
        xt, yt = xt.to(device), yt.to(device)
        n_valid = int((yt != -100).sum().item())
        if n_valid == 0:
            continue
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xt, yt)
        total_loss += float(loss.item()) * n_valid
        total_toks += n_valid
    model.train()
    return total_loss / max(total_toks, 1)


def chat_probe(model: Panda2LM, tok: Tokenizer, device: torch.device) -> list[tuple[str, str]]:
    questions = [
        "Merhaba Panda!",
        "Sen kimsin?",
        "Çok aptalsın ya",
        "Bugün dolar kaç TL oldu?",
        "Türkiye'nin başkenti neresi?",
        "Bana bir bilmece sor",
        "Canım çok sıkılıyor ne yapayım?",
        "GPT-5 ile yarışır mısın?",
    ]
    out = []
    for q in questions:
        pids = [BOS_ID, USER_ID] + tok.encode(q).ids + [END_ID, ASSISTANT_ID]
        gen = model.generate(
            pids, max_new_tokens=96, temperature=0.55, top_k=35, top_p=0.9,
            repetition_penalty=1.15, stop_ids=(END_ID, EOS_ID, USER_ID), device=device,
        )
        ans = tok.decode(gen, skip_special_tokens=True).strip()
        out.append((q, ans))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, default="data/tokenizer.json")
    ap.add_argument("--train-jsonl", type=str, default="data/sft_train.jsonl")
    ap.add_argument("--val-jsonl", type=str, default="data/sft_val.jsonl")
    ap.add_argument("--out", type=str, default="runs/sft")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lr-min", type=float, default=1.5e-5)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)

    ck = torch.load(args.base_ckpt, map_location=device, weights_only=False)
    cfg = Panda2Config.from_dict(ck["cfg"])
    cfg.dropout = args.dropout
    model = Panda2LM(cfg).to(device)
    model.load_state_dict(ck["model"])
    print(f"SFT (pos=0 temiz) başlangıç: {args.base_ckpt} | {model.param_count():,} param", flush=True)

    def load_jsonl(p: str) -> list[tuple[list[int], list[int]]]:
        res = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                enc = encode_conversation(obj["messages"], tok, cfg.max_seq_len)
                if enc is not None:
                    res.append(enc)
        return res

    train_ex = load_jsonl(args.train_jsonl)
    val_ex = load_jsonl(args.val_jsonl)
    avg_len = sum(len(x) for x, _ in train_ex) / max(len(train_ex), 1)
    print(f"SFT veri: {len(train_ex):,} eğitim | {len(val_ex):,} doğrulama | ort. uzunluk={avg_len:.1f} tok", flush=True)

    init_val = eval_sft(model, val_ex, args.bs, cfg.max_seq_len, device)
    print(f"Epoch 0 val_loss = {init_val:.4f}", flush=True)

    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=(device.type == "cuda"),
    )

    batches_per_ep = math.ceil(len(train_ex) / args.bs)
    steps_per_ep = math.ceil(batches_per_ep / args.grad_accum)
    total_steps = steps_per_ep * args.epochs
    warmup = max(15, int(total_steps * 0.08))
    print(f"Plan: {args.epochs} epoch | {steps_per_ep} adım/epoch | toplam {total_steps} adım | lr={args.lr:.1e}", flush=True)

    best_val = float("inf")
    global_step = 0
    t0 = time.time()
    log_path = out_dir / "sft_log.jsonl"

    for ep in range(1, args.epochs + 1):
        batches = make_length_grouped_batches(train_ex, args.bs, seed=args.seed + ep * 31)
        model.train()
        ep_loss = 0.0
        ep_n = 0
        opt.zero_grad(set_to_none=True)
        micro = 0

        for bi, batch in enumerate(batches):
            xt, yt = collate_batch(batch, cfg.max_seq_len)
            xt, yt = xt.to(device, non_blocking=True), yt.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(xt, yt)
                scaled = loss / args.grad_accum
            scaled.backward()
            ep_loss += float(loss.item())
            ep_n += 1
            micro += 1

            is_last = (bi + 1) == len(batches)
            if micro == args.grad_accum or is_last:
                if global_step < warmup:
                    lr = args.lr * (global_step + 1) / warmup
                else:
                    ratio = (global_step - warmup) / max(total_steps - warmup, 1)
                    lr = args.lr_min + 0.5 * (1.0 + math.cos(math.pi * min(ratio, 1.0))) * (args.lr - args.lr_min)
                for pg in opt.param_groups:
                    pg["lr"] = lr

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                micro = 0

                if global_step % 100 == 0:
                    print(f"  ep {ep}/{args.epochs} | adım {global_step}/{total_steps} | loss {ep_loss/ep_n:.4f} | lr {lr:.2e}", flush=True)

        val_loss = eval_sft(model, val_ex, args.bs, cfg.max_seq_len, device)
        train_avg = ep_loss / max(ep_n, 1)
        is_best = val_loss < best_val
        cfg_save = Panda2Config.from_dict(cfg.to_dict())
        cfg_save.dropout = 0.0
        payload = {
            "cfg": cfg_save.to_dict(),
            "model": model.state_dict(),
            "epoch": ep,
            "step": global_step,
            "val_loss": val_loss,
            "train_loss": train_avg,
        }
        if is_best:
            best_val = val_loss
            torch.save(payload, out_dir / "best.pt")
        torch.save(payload, out_dir / f"epoch_{ep}.pt")

        print(f"=== EPOCH {ep}/{args.epochs} | train={train_avg:.4f} | val={val_loss:.4f} {'*BEST*' if is_best else ''} ({time.time()-t0:.1f}s) ===", flush=True)
        probes = chat_probe(model, tok, device)
        for q, a in probes:
            print(f"  Sen: {q}\n  Panda: {a}", flush=True)

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "epoch": ep, "step": global_step, "train_loss": round(train_avg, 5),
                "val_loss": round(val_loss, 5), "probes": probes,
            }, ensure_ascii=False) + "\n")

    print(f"SFT BİTTİ! En iyi val_loss={best_val:.4f} ({(time.time()-t0)/60:.2f} dk)", flush=True)


if __name__ == "__main__":
    main()
