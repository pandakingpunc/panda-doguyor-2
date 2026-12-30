"""Panda Doğuyor 2 — Q4_0 / Q8_0 Tarayıcı İhraç ve PyTorch–JS Eşlik Referans Üreteci.

İkili dosya düzeni (web/weights/panda2.q4.bin) — Little-Endian, sıfır kütüphane:
  1. tok_emb [V, D] -> Q8_0 satır-başı symmetric int8:
     - her satır için: float16 scale (2 bayt) + D adet int8 (D bayt)
     - dequant: w[v, d] = int8[v, d] * scale[v]
  2. rms_final [D] -> float32 (4*D bayt)
  3. Her katman l = 0..L-1 için sırayla:
     - rms_att [D] -> float32
     - rms_ffn [D] -> float32
     - wq [D, D], wk [KV_D, D], wv [KV_D, D], wo [D, D],
       w_gate [FF, D], w_up [FF, D], w_down [D, FF] -> Q4_0 grup-32:
       * Her matris [out_features, in_features] satır-major; in_features 32'nin katı!
       * Her 32 elemanlık grup: float16 scale (2 bayt) + 16 bayt paketlenmiş nibble:
         byte[k] = ((q[2*k] + 8) & 0xF) | (((q[2*k+1] + 8) & 0xF) << 4)
         burada q ∈ [-7, +7] (simetrik), dequant: (nibble - 8) * scale

Ayrıca:
  - web/weights/tokenizer.web.json : JS ByteLevel BPE için sıkıştırılmış vocab + merges
  - web/weights/panda2.meta.json   : mimari + dosya haritası + eğitim istatistikleri
  - dev/parity_ref.json            : Q4/Q8 dequantize edilmiş ağırlıklarla PyTorch logit referansı
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from model import ASSISTANT_ID, BOS_ID, END_ID, USER_ID, Panda2Config, Panda2LM


def quantize_q8_rows(w: np.ndarray) -> tuple[bytes, np.ndarray]:
    """[rows, cols] float32 -> satır-başı fp16 scale + int8, ayrıca birebir dequantize float32 döner."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    q = np.clip(np.round(w / scales_f32[:, None]), -127, 127).astype(np.int8)
    deq = q.astype(np.float32) * scales_f32[:, None]

    buf = bytearray(rows * (2 + cols))
    stride = 2 + cols
    scales_u8 = scales.view(np.uint8).reshape(rows, 2)
    q_u8 = q.view(np.uint8)
    for r in range(rows):
        off = r * stride
        buf[off : off + 2] = scales_u8[r].tobytes()
        buf[off + 2 : off + stride] = q_u8[r].tobytes()
    return bytes(buf), deq


def quantize_q4_g32(w: np.ndarray) -> tuple[bytes, np.ndarray]:
    """[out, in] float32 (in % 32 == 0) -> grup-32 simetrik int4 (q ∈ [-7, 7], nibble = q + 8)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    out_f, in_f = w.shape
    assert in_f % 32 == 0, f"Q4_0 için in_features 32'nin katı olmalı, gelen: {in_f}"
    n_groups = (out_f * in_f) // 32
    wg = w.reshape(n_groups, 32)
    max_abs = np.max(np.abs(wg), axis=1)
    scales = np.where(max_abs > 0, max_abs / 7.0, 1.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    q = np.clip(np.round(wg / scales_f32[:, None]), -7, 7).astype(np.int8)
    deq = (q.astype(np.float32) * scales_f32[:, None]).reshape(out_f, in_f)

    # Nibble paketle: low = q[0,2,...]+8, high = q[1,3,...]+8
    u = (q.astype(np.int16) + 8).astype(np.uint8)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)  # [n_groups, 16]
    scales_u8 = scales.view(np.uint8).reshape(n_groups, 2)
    combined = np.concatenate([scales_u8, packed], axis=1)  # [n_groups, 18]
    return combined.tobytes(), deq


def export_tokenizer_web(tok_path: Path, out_path: Path) -> dict:
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab_map: dict[str, int] = raw["model"]["vocab"]
    inv = [None] * len(vocab_map)
    for k, v in vocab_map.items():
        inv[v] = k
    # Özel tokenlar added_tokens içinde de olabilir, sıralama 0..V-1
    for at in raw.get("added_tokens", []):
        idx = at["id"]
        if idx < len(inv):
            inv[idx] = at["content"]
    assert all(x is not None for x in inv), "Vocab'da boş indeks var!"

    merges_raw = raw["model"]["merges"]
    # tokenizers 0.23'te merges [["a","b"], ...] veya ["a b", ...] olabilir
    merges = []
    for m in merges_raw:
        if isinstance(m, list):
            merges.append(f"{m[0]} {m[1]}")
        else:
            merges.append(str(m))

    special = {at["content"]: at["id"] for at in raw.get("added_tokens", [])}
    web_tok = {"vocab": inv, "merges": merges, "special": special}
    out_path.write_text(json.dumps(web_tok, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return web_tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=str, help="SFT veya pretrain .pt dosyası")
    ap.add_argument("--tokenizer", type=str, default="data/tokenizer.json")
    ap.add_argument("--out-dir", type=str, default="web/weights")
    ap.add_argument("--parity-out", type=str, default="dev/parity_ref.json")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.parity_out).parent.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = Panda2Config.from_dict(ck["cfg"])
    cfg.dropout = 0.0
    model = Panda2LM(cfg)
    model.load_state_dict(ck["model"])
    model.eval()

    deq_sd = {}
    blobs: list[bytes] = []
    manifest = []
    offset = 0

    def add_blob(name: str, kind: str, shape: list[int], data: bytes) -> None:
        nonlocal offset
        manifest.append({"name": name, "kind": kind, "shape": shape, "offset": offset, "bytes": len(data)})
        blobs.append(data)
        offset += len(data)

    # 1. tok_emb (Q8_0 per row)
    w_emb = model.tok_emb.weight.detach().float().numpy()
    b_emb, deq_emb = quantize_q8_rows(w_emb)
    add_blob("tok_emb", "q8_row", list(w_emb.shape), b_emb)
    deq_sd["tok_emb.weight"] = torch.from_numpy(deq_emb)

    # 2. rms_final (fp32)
    w_rmsf = model.rms_final.weight.detach().float().numpy()
    add_blob("rms_final", "f32", list(w_rmsf.shape), np.ascontiguousarray(w_rmsf, dtype=np.float32).tobytes())
    deq_sd["rms_final.weight"] = torch.from_numpy(w_rmsf.copy())

    # 3. Layers
    layer_linears = [
        ("att.wq", lambda b: b.att.wq.weight),
        ("att.wk", lambda b: b.att.wk.weight),
        ("att.wv", lambda b: b.att.wv.weight),
        ("att.wo", lambda b: b.att.wo.weight),
        ("ffn.w_gate", lambda b: b.ffn.w_gate.weight),
        ("ffn.w_up", lambda b: b.ffn.w_up.weight),
        ("ffn.w_down", lambda b: b.ffn.w_down.weight),
    ]
    max_q_err = 0.0
    for i, blk in enumerate(model.blocks):
        for rname, rmod in [("rms_att", blk.rms_att), ("rms_ffn", blk.rms_ffn)]:
            wr = rmod.weight.detach().float().numpy()
            add_blob(f"l{i}.{rname}", "f32", list(wr.shape), np.ascontiguousarray(wr, dtype=np.float32).tobytes())
            deq_sd[f"blocks.{i}.{rname}.weight"] = torch.from_numpy(wr.copy())
        for lname, getter in layer_linears:
            wl = getter(blk).detach().float().numpy()
            bl, deq_l = quantize_q4_g32(wl)
            err = float(np.mean(np.abs(wl - deq_l)))
            if err > max_q_err:
                max_q_err = err
            add_blob(f"l{i}.{lname}", "q4_g32", list(wl.shape), bl)
            deq_sd[f"blocks.{i}.{lname}.weight"] = torch.from_numpy(deq_l)

    bin_path = out_dir / "panda2.q4.bin"
    full_bytes = b"".join(blobs)
    bin_path.write_bytes(full_bytes)
    print(f"Ağırlıklar yazıldı: {bin_path} ({len(full_bytes)/1e6:.2f} MB) | max katman ort. Q4 hata={max_q_err:.5f}")

    # Tokenizer ihracı
    tok_web_path = out_dir / "tokenizer.web.json"
    export_tokenizer_web(Path(args.tokenizer), tok_web_path)
    print(f"Web tokenizer yazıldı: {tok_web_path} ({tok_web_path.stat().st_size/1024:.1f} KB)")

    # Meta JSON
    meta = {
        "cfg": cfg.to_dict(),
        "params": model.param_count(),
        "bytes": len(full_bytes),
        "valLoss": ck.get("val_loss"),
        "trainLoss": ck.get("train_loss"),
        "epoch": ck.get("epoch"),
        "step": ck.get("step"),
        "tensors": manifest,
    }
    meta_path = out_dir / "panda2.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Dequantize edilmiş model ile PyTorch eşlik referansı + Q4 kalite testi
    tok = Tokenizer.from_file(args.tokenizer)
    q_model = Panda2LM(cfg)
    q_model.load_state_dict(deq_sd)
    q_model.eval()

    test_texts = [
        "Merhaba Panda! Nasılsın?",
        "Çığır açan ğüşıöç ĞÜŞİÖÇ 4-bit beyin testi: 12345.",
        "Sen kimsin, nereden geldin?",
    ]
    tok_cases = [{"text": t, "ids": tok.encode(t).ids} for t in test_texts]

    prompt_text = "Merhaba Panda!"
    prompt_ids = [BOS_ID, USER_ID] + tok.encode(prompt_text).ids + [END_ID, ASSISTANT_ID]
    with torch.no_grad():
        logits_fp, _, _ = model(torch.tensor([prompt_ids]))
        logits_q, _, _ = q_model(torch.tensor([prompt_ids]))
        fp_last = logits_fp[0, -1].float()
        q_last = logits_q[0, -1].float()
        cos_sim = float(torch.nn.functional.cosine_similarity(fp_last.unsqueeze(0), q_last.unsqueeze(0)).item())
        top5_fp = torch.topk(fp_last, 5).indices.tolist()
        top5_q = torch.topk(q_last, 5).indices.tolist()
        # Q4 greedy 16 token referans
        q_greedy = q_model.generate(prompt_ids, max_new_tokens=16, temperature=0.0, repetition_penalty=1.0)

    print(f"FP32 vs Q4/Q8 son-token kosinüs benzerliği: {cos_sim:.6f} | top5 fp={top5_fp} vs q4={top5_q}")
    print(f"Q4 greedy 16 tok: {tok.decode(q_greedy)!r}")

    parity_ref = {
        "tok_cases": tok_cases,
        "prompt_ids": prompt_ids,
        "q4_last_logits": [round(float(v), 6) for v in q_last.tolist()],
        "q4_greedy_ids": q_greedy,
        "fp_vs_q4_cosine": cos_sim,
    }
    Path(args.parity_out).write_text(json.dumps(parity_ref, ensure_ascii=False), encoding="utf-8")
    print(f"Eşlik referansı yazıldı: {args.parity_out}")


if __name__ == "__main__":
    main()
