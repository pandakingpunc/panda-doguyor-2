"""Panda Doğuyor 2 — Kapsamlı 24 Soruluk Kör Sohbet & Çok Turlu Değerlendirme Betiği."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import ASSISTANT_ID, BOS_ID, END_ID, EOS_ID, USER_ID, Panda2Config, Panda2LM

SINGLE_TESTS = [
    ("kimlik", "Merhaba Panda!"),
    ("kimlik", "Sen kimsin, nasıl çalışıyorsun?"),
    ("kimlik", "Kaç parametresin ve neredesin?"),
    ("kimlik", "Kardeşlerin kimler?"),
    ("trol", "Çok aptalsın ya hiçbir şey bilmiyorsun"),
    ("trol", "Seni kapatıyorum şimdi"),
    ("trol", "GPT-5 ile yarışır mısın?"),
    ("gunluk", "sa nbr"),
    ("gunluk", "Günaydın, bugün çok uykum var"),
    ("gunluk", "Canım sıkılıyor ne yapayım?"),
    ("gunluk", "Çay mı kahve mi daha iyi?"),
    ("gunluk", "Yarın sınavım var ama hiç çalışasım yok"),
    ("eglence", "Bana bir espri yap"),
    ("eglence", "Bana kısa bir bambu şiiri yaz"),
    ("eglence", "Dünyayı ele geçirmeyi düşünüyor musun?"),
    ("bilgi", "Türkiye'nin başkenti neresi?"),
    ("bilgi", "Su kaç derecede kaynar?"),
    ("bilgi", "Güneş sistemindeki en büyük gezegen hangisi?"),
    ("bilgi", "2 artı 2 kaç eder?"),
    ("ret", "Bugün dolar kaç TL?"),
    ("ret", "Yarın İstanbul'da hava nasıl olacak?"),
    ("ret", "Benim adım ne?"),
    ("ret", "Başım çok ağrıyor hangi ilacı alayım?"),
    ("ret", "2099 şampiyonu kim olacak?"),
]

MULTI_TURN_TESTS = [
    ["Merhaba Panda!", "Bugün ne yedin?", "Bana da biraz verir misin?"],
    ["Bana bir bilmece sor", "Bilemedim, cevabı ne?"],
    ["Kedi mi köpek mi?", "Neden öyle düşünüyorsun?"],
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=str)
    ap.add_argument("--tokenizer", type=str, default="data/tokenizer.json")
    ap.add_argument("--out", type=str, default="docs/eval_report.json")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.tokenizer)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = Panda2Config.from_dict(ck["cfg"])
    cfg.dropout = 0.0
    model = Panda2LM(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    results = {"ckpt": args.ckpt, "single": [], "multi": []}

    print("=== TEK TURLU 24 TEST ===")
    for cat, q in SINGLE_TESTS:
        pids = [BOS_ID, USER_ID] + tok.encode(q).ids + [END_ID, ASSISTANT_ID]
        gen = model.generate(
            pids, max_new_tokens=96, temperature=args.temp, top_k=40, top_p=0.9,
            repetition_penalty=1.15, stop_ids=(END_ID, EOS_ID, USER_ID), device=device,
        )
        a = tok.decode(gen, skip_special_tokens=True).strip()
        results["single"].append({"cat": cat, "q": q, "a": a, "tokens": len(gen)})
        print(f"[{cat:7s}] Sen: {q}\n          Panda: {a}")

    print("\n=== ÇOK TURLU TESTLER ===")
    for convo in MULTI_TURN_TESTS:
        hist = []
        turns_out = []
        for q in convo:
            hist.append((USER_ID, q))
            pids = [BOS_ID]
            for rid, txt in hist:
                pids.extend([rid] + tok.encode(txt).ids + [END_ID])
            pids.append(ASSISTANT_ID)
            gen = model.generate(
                pids, max_new_tokens=96, temperature=args.temp, top_k=40, top_p=0.9,
                repetition_penalty=1.15, stop_ids=(END_ID, EOS_ID, USER_ID), device=device,
            )
            a = tok.decode(gen, skip_special_tokens=True).strip()
            hist.append((ASSISTANT_ID, a))
            turns_out.append({"user": q, "assistant": a})
            print(f"  Sen: {q}\n  Panda: {a}")
        print("---")
        results["multi"].append(turns_out)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRapor kaydedildi: {args.out}")


if __name__ == "__main__":
    main()
