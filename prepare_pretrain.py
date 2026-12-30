"""Panda Doğuyor 2 — Türkçe ByteLevel BPE (V=4096) + FineWeb-2 Pretrain & Mid-train Veri Hazırlayıcı.

Kaynaklar (tamamı MIT-uyumlu / ODC-By 1.0):
  1. HuggingFaceFW/fineweb-2 (tur_Latn, ODC-By 1.0): temizlenmiş gerçek Türkçe web metinleri
  2. İlk Panda Doğuyor el yazması Türkçe anlatı/diyalog korpusu (mid-train soğutma havuzu)

Çıktılar (data/ altında):
  - tokenizer.json          : 4.096 tokenlık ByteLevel Türkçe BPE (0..7 özel chat tokenları)
  - train_pretrain.bin      : uint16 düz token akışı (~280M token)
  - val_pretrain.bin        : uint16 sabit doğrulama (~3M token, BLAKE2b hash ile eğitimden dışlı)
  - midtrain_extra.bin      : uint16 temiz diyalog + hikâye + kısa bilgi metinleri
  - data_meta.json          : kesin istatistikler
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from model import BOS_ID, EOS_ID, SPECIAL_TOKENS

TR_SPECIAL_CHARS = set("çğıöşüÇĞİÖŞÜ")
URL_RE = re.compile(r"https?://|www\.|\.com/|\.org/|\.net/|@gmail\.com", re.IGNORECASE)
MULTI_NL_RE = re.compile(r"\n{3,}")
MULTI_SP_RE = re.compile(r"[ \t]{2,}")
BAD_LINE_RE = re.compile(r"(çerez|cookie|gizlilik politikası|tüm hakları saklıdır|abone ol|sepete ekle|giriş yap|kayıt ol)", re.IGNORECASE)


def clean_turkish_doc(text: str) -> str | None:
    if not text:
        return None
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    n = len(text)
    if n < 180 or n > 12000:
        return None
    if URL_RE.search(text):
        # Çok URL'li/link çöplü metinleri ele
        if len(URL_RE.findall(text)) >= 2:
            return None

    # Satır bazında cookie / footer çöpü temizle
    lines = [ln.strip() for ln in text.split("\n")]
    kept = []
    seen_lines = set()
    for ln in lines:
        if not ln:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        if len(ln) < 3:
            continue
        if BAD_LINE_RE.search(ln) and len(ln) < 160:
            continue
        key = ln.lower()
        if key in seen_lines and len(ln) > 20:
            continue
        seen_lines.add(key)
        kept.append(ln)

    text = "\n".join(kept).strip()
    text = MULTI_NL_RE.sub("\n\n", text)
    text = MULTI_SP_RE.sub(" ", text)
    n = len(text)
    if n < 160:
        return None

    alpha = 0
    tr_cnt = 0
    upper = 0
    digits = 0
    for ch in text:
        if ch.isalpha():
            alpha += 1
            if ch in TR_SPECIAL_CHARS:
                tr_cnt += 1
            if ch.isupper():
                upper += 1
        elif ch.isdigit():
            digits += 1

    if alpha < 120:
        return None
    if alpha / n < 0.65:
        return None
    if digits / n > 0.12:
        return None
    if upper / alpha > 0.30:
        return None
    if tr_cnt / alpha < 0.025:
        return None

    return text


def doc_hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def load_v1_corpus_texts() -> list[str]:
    base = Path(r"C:\Users\Superuser\Desktop\Projeler\limon doğuyor\src\corpus")
    if not base.exists():
        return []
    docs = []
    for p in sorted(base.glob("*.txt")):
        txt = p.read_text(encoding="utf-8").strip()
        for blk in txt.split("\n\n"):
            b = blk.strip()
            if len(b) >= 40:
                docs.append(b)
    return docs


def train_tokenizer(samples: list[str], out_path: Path, vocab_size: int = 4096) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(samples, trainer=trainer)
    tok.save(str(out_path))
    return tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", type=int, default=260_000_000, help="Hedef pretrain token sayısı")
    ap.add_argument("--val-tokens", type=int, default=2_500_000, help="Sabit doğrulama token sayısı")
    ap.add_argument("--tok-docs", type=int, default=35_000, help="Tokenizer eğitimi için temiz belge sayısı")
    ap.add_argument("--out", type=str, default="data")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"

    t0 = time.time()
    v1_docs = load_v1_corpus_texts()
    print(f"İlk Panda Doğuyor korpusundan {len(v1_docs)} belge okundu.", flush=True)

    # 1) Tokenizer eğitimi (yoksa)
    if tok_path.exists():
        print(f"Mevcut tokenizer yükleniyor: {tok_path}", flush=True)
        tok = Tokenizer.from_file(str(tok_path))
    else:
        print(f"FineWeb-2 (tur_Latn) üzerinden tokenizer için {args.tok_docs:,} temiz belge toplanıyor...", flush=True)
        ds_tok = load_dataset("HuggingFaceFW/fineweb-2", name="tur_Latn", split="train", streaming=True)
        tok_samples: list[str] = list(v1_docs)
        raw_seen = 0
        for row in ds_tok:
            raw_seen += 1
            cleaned = clean_turkish_doc(row.get("text", ""))
            if cleaned is None:
                continue
            tok_samples.append(cleaned)
            if len(tok_samples) >= args.tok_docs + len(v1_docs):
                break
            if len(tok_samples) % 10_000 == 0:
                print(f"  tokenizer havuzu: {len(tok_samples):,} belge ({raw_seen:,} ham tarandı, {time.time()-t0:.1f}s)", flush=True)

        print(f"ByteLevel BPE (V=4096) eğitiliyor ({len(tok_samples):,} belge)...", flush=True)
        tok = train_tokenizer(tok_samples, tok_path, vocab_size=4096)
        assert tok.get_vocab_size() == 4096, f"Beklenen 4096, çıkan {tok.get_vocab_size()}"
        for idx, sp in enumerate(SPECIAL_TOKENS):
            assert tok.token_to_id(sp) == idx, f"Özel token ID kaymış: {sp} -> {tok.token_to_id(sp)}"

        # Hızlı roundtrip testi
        test_str = "Merhaba Panda! Çığır açan ğüşıöç ĞÜŞİÖÇ 123 — 4-bit beyin."
        ids = tok.encode(test_str).ids
        dec = tok.decode(ids, skip_special_tokens=False)
        assert dec == test_str, f"Roundtrip hatası: {dec!r} != {test_str!r}"
        print(f"Tokenizer hazır ({time.time()-t0:.1f}s)! Test: {len(test_str)} kar -> {len(ids)} tok ({len(test_str)/len(ids):.2f} kar/tok)", flush=True)
        del tok_samples

    # 2) Val + Train binary token akışı oluşturma
    train_bin = out_dir / "train_pretrain.bin"
    val_bin = out_dir / "val_pretrain.bin"
    meta_path = out_dir / "data_meta.json"

    if train_bin.exists() and val_bin.exists() and meta_path.exists():
        print("Pretrain .bin dosyaları zaten mevcut, atlanıyor.", flush=True)
        return

    print("Sabit doğrulama split'i (FineWeb-2 tur_Latn test) toplanıyor...", flush=True)
    val_hashes: set[bytes] = set()
    val_ids: list[int] = []
    val_docs = 0
    ds_val = load_dataset("HuggingFaceFW/fineweb-2", name="tur_Latn", split="test", streaming=True)
    batch_texts: list[str] = []
    for row in ds_val:
        cleaned = clean_turkish_doc(row.get("text", ""))
        if cleaned is None:
            continue
        h = doc_hash(cleaned)
        if h in val_hashes:
            continue
        val_hashes.add(h)
        batch_texts.append(cleaned)
        if len(batch_texts) >= 256:
            for enc in tok.encode_batch(batch_texts):
                val_ids.append(BOS_ID)
                val_ids.extend(enc.ids)
                val_ids.append(EOS_ID)
                val_docs += 1
            batch_texts.clear()
            if len(val_ids) >= args.val_tokens:
                break
    if batch_texts and len(val_ids) < args.val_tokens:
        for enc in tok.encode_batch(batch_texts):
            val_ids.append(BOS_ID)
            val_ids.extend(enc.ids)
            val_ids.append(EOS_ID)
            val_docs += 1
        batch_texts.clear()

    val_arr = np.asarray(val_ids[: args.val_tokens], dtype=np.uint16)
    val_arr.tofile(val_bin)
    print(f"Doğrulama yazıldı: {len(val_arr):,} token ({val_docs:,} belge, {time.time()-t0:.1f}s)", flush=True)
    del val_ids, val_arr

    print(f"Eğitim verisi (hedef {args.train_tokens:,} token) stream + tokenize ediliyor...", flush=True)
    ds_train = load_dataset("HuggingFaceFW/fineweb-2", name="tur_Latn", split="train", streaming=True)
    total_written = 0
    train_docs = 0
    raw_seen = 0
    dup_val_skipped = 0
    total_chars = 0
    t_stream = time.time()

    with open(train_bin, "wb") as f_out:
        buf: list[int] = []
        batch_texts = []
        for row in ds_train:
            raw_seen += 1
            cleaned = clean_turkish_doc(row.get("text", ""))
            if cleaned is None:
                continue
            h = doc_hash(cleaned)
            if h in val_hashes:
                dup_val_skipped += 1
                continue
            batch_texts.append(cleaned)
            total_chars += len(cleaned)
            if len(batch_texts) >= 512:
                for enc in tok.encode_batch(batch_texts):
                    buf.append(BOS_ID)
                    buf.extend(enc.ids)
                    buf.append(EOS_ID)
                    train_docs += 1
                batch_texts.clear()
                if len(buf) >= 1_000_000:
                    need = args.train_tokens - total_written
                    if len(buf) > need:
                        buf = buf[:need]
                    np.asarray(buf, dtype=np.uint16).tofile(f_out)
                    total_written += len(buf)
                    buf.clear()
                    dt = time.time() - t_stream
                    rate = total_written / max(dt, 1e-3)
                    print(
                        f"  pretrain: {total_written/1e6:6.1f}M / {args.train_tokens/1e6:.0f}M tok | "
                        f"{train_docs:,} belge | {rate/1e6:.2f}M tok/sn | {dt:.0f}s",
                        flush=True,
                    )
                    if total_written >= args.train_tokens:
                        break

        if buf and total_written < args.train_tokens:
            need = args.train_tokens - total_written
            buf = buf[:need]
            np.asarray(buf, dtype=np.uint16).tofile(f_out)
            total_written += len(buf)

    meta = {
        "vocab_size": tok.get_vocab_size(),
        "train_tokens": total_written,
        "train_docs": train_docs,
        "raw_seen": raw_seen,
        "val_tokens": args.val_tokens,
        "val_docs": val_docs,
        "val_overlap_skipped": dup_val_skipped,
        "avg_chars_per_token": round(total_chars / max(total_written, 1), 3),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TAMAM! {json.dumps(meta, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
