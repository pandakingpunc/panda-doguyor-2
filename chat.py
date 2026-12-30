"""Panda Doğuyor 2 — Komut satırı çok turlu sohbet aracı."""

from __future__ import annotations

import argparse
import time

import torch
from tokenizers import Tokenizer

from model import ASSISTANT_ID, BOS_ID, END_ID, EOS_ID, USER_ID, Panda2Config, Panda2LM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=str, default="model/panda-doguyor-2.pt", nargs="?")
    ap.add_argument("--tokenizer", type=str, default="data/tokenizer.json")
    ap.add_argument("--temp", type=float, default=0.65)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-pen", type=float, default=1.15)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.tokenizer)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = Panda2Config.from_dict(ck["cfg"])
    cfg.dropout = 0.0
    model = Panda2LM(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    print(f"Panda Doğuyor 2 ({model.param_count():,} param, {device}) hazır! Çıkmak için 'çık', sıfırlamak için '/temizle'.\n")
    history: list[tuple[str, str]] = []

    while True:
        try:
            user_txt = input("Sen: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGörüşürüz!")
            break
        if not user_txt:
            continue
        if user_txt.lower() in ("çık", "cik", "exit", "quit"):
            print("Panda: Görüşürüz, sekmeyi kapatma yoksa buhar olurum!")
            break
        if user_txt == "/temizle":
            history.clear()
            print("(Sohbet sıfırlandı)\n")
            continue

        history.append(("user", user_txt))
        # Son turları bağlama sığdır
        turns: list[list[int]] = []
        total = 2
        for role, txt in reversed(history):
            rid = USER_ID if role == "user" else ASSISTANT_ID
            tids = [rid] + tok.encode(txt).ids + [END_ID]
            if turns and total + len(tids) > cfg.max_seq_len - 130:
                break
            turns.insert(0, tids)
            total += len(tids)
        prompt_ids = [BOS_ID] + [i for t in turns for i in t] + [ASSISTANT_ID]

        t0 = time.time()
        gen = model.generate(
            prompt_ids, max_new_tokens=128, temperature=args.temp,
            top_k=args.top_k, top_p=args.top_p, repetition_penalty=args.rep_pen,
            stop_ids=(END_ID, EOS_ID, USER_ID), device=device,
        )
        dt = time.time() - t0
        ans = tok.decode(gen, skip_special_tokens=True).strip()
        history.append(("assistant", ans))
        print(f"Panda: {ans}  [{len(gen)} tok, {len(gen)/max(dt,1e-4):.0f} tok/s]\n")


if __name__ == "__main__":
    main()
