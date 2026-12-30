"""Panda Doğuyor 2 — Temiz İki Aşamalı Chat SFT Veri Derleyici.

Neden iki aşamalı?
  - Aşama 1 (Genel Türkçe sohbet akıcılığı): panda_kaos (2x) + panda_v1_dialogue (2.833) + temiz aya_tr (800) + edistilasyon (54)
  - Aşama 2 (Komik Panda cilalama): panda_kaos (1.440) + seçme günlük panda_v1_dialogue (500)
  - Doğrulama split'i (sft_val.jsonl & sft_kaos_val.jsonl) tekrar çarpanından ÖNCE kesin ayrılır (0 sızıntı).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

BAD_PATTERNS = re.compile(
    r"(yapay zeka dil modeli|openai|chatgpt|claude|gemini|anthropic|qwen|mustilico|```|http://|https://|www\.|\*\*|###)",
    re.IGNORECASE,
)
TR_CHARS = set("çğıöşüÇĞİÖŞÜ")


def norm_text(s: str) -> str:
    s = str(s).replace("\r\n", "\n").replace("\r", "\n").strip()
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def is_clean_turkish_short(q: str, a: str, max_q: int = 180, max_a: int = 240) -> bool:
    if not q or not a:
        return False
    if len(q) < 4 or len(q) > max_q or len(a) < 10 or len(a) > max_a:
        return False
    if BAD_PATTERNS.search(a) or BAD_PATTERNS.search(q):
        return False
    if a.count("\n-") >= 1 or (a.count("1.") >= 1 and a.count("2.") >= 1):
        return False
    alpha = sum(c.isalpha() for c in a)
    if alpha < 8 or alpha / len(a) < 0.62:
        return False
    if not any(c in TR_CHARS for c in (q + a)):
        return False
    return True


def conv_key(messages: list[dict]) -> str:
    u0 = messages[0]["content"].lower().strip() if messages else ""
    a0 = messages[1]["content"].lower().strip() if len(messages) > 1 else ""
    return hashlib.blake2b(f"{u0}||{a0}".encode("utf-8"), digest_size=8).hexdigest()


def load_panda_kaos_parts(parts_dir: Path) -> list[dict]:
    items = []
    for p in sorted(parts_dir.glob("*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                msgs = obj.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    continue
                clean_msgs = []
                ok = True
                for m in msgs:
                    r = str(m.get("role", "")).strip().lower()
                    c = norm_text(m.get("content", ""))
                    if r not in ("user", "assistant") or not c:
                        ok = False
                        break
                    clean_msgs.append({"role": r, "content": c})
                if ok and clean_msgs[0]["role"] == "user" and clean_msgs[-1]["role"] == "assistant":
                    items.append({"source": p.stem, "messages": clean_msgs})
    return items


def load_v1_dialogues() -> list[dict]:
    base = Path(r"C:\Users\Superuser\Desktop\Projeler\limon doğuyor\src\corpus")
    dialogues = []
    if not base.exists():
        return dialogues
    for p in sorted(base.glob("d*.txt")):
        txt = p.read_text(encoding="utf-8").strip()
        for blk in txt.split("\n\n"):
            msgs = []
            for ln in blk.strip().split("\n"):
                ln = ln.strip()
                if ln.startswith("Sen:"):
                    msgs.append({"role": "user", "content": ln[4:].strip()})
                elif ln.startswith("Panda:"):
                    msgs.append({"role": "assistant", "content": ln[6:].strip()})
            if len(msgs) >= 2 and msgs[0]["role"] == "user" and msgs[-1]["role"] == "assistant":
                if all(msgs[i]["role"] != msgs[i + 1]["role"] for i in range(len(msgs) - 1)):
                    dialogues.append({"source": "panda_v1_dialogue", "messages": msgs})
    return dialogues


def load_edistilasyon() -> list[dict]:
    base = Path(r"C:\Users\Superuser\Desktop\Projeler\edistilasyon\veri_seti")
    if not base.exists():
        return []
    out = []
    for p in sorted(base.glob("batch_*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                msgs = obj.get("messages") or []
                clean = []
                ok = True
                for m in msgs:
                    r = str(m.get("role", "")).lower()
                    if r == "system":
                        continue
                    if r not in ("user", "assistant"):
                        ok = False
                        break
                    c = norm_text(m.get("content", ""))
                    if not c or BAD_PATTERNS.search(c) or len(c) > 280:
                        ok = False
                        break
                    clean.append({"role": r, "content": c})
                if ok and len(clean) >= 2 and clean[0]["role"] == "user" and clean[-1]["role"] == "assistant":
                    joined = " ".join(m["content"] for m in clean)
                    if any(ch in TR_CHARS for ch in joined):
                        out.append({"source": "edistilasyon_mit", "messages": clean})
    return out


def load_hf_aya_tr(limit: int = 800) -> list[dict]:
    out = []
    try:
        ds = load_dataset("CohereForAI/aya_dataset", split="train", streaming=True)
        for row in ds:
            if row.get("language_code") != "tur":
                continue
            q = norm_text(row.get("inputs", ""))
            a = norm_text(row.get("targets", ""))
            if is_clean_turkish_short(q, a, max_q=160, max_a=220):
                out.append({"source": "aya_tr_apache2", "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
                if len(out) >= limit:
                    break
    except Exception as e:
        print(f"UYARI: aya_dataset okunamadı: {e}", flush=True)
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts-dir", type=str, default="data/sft_parts")
    ap.add_argument("--out-dir", type=str, default="data")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)

    kaos = load_panda_kaos_parts(Path(args.parts_dir))
    v1_d = load_v1_dialogues()
    edist = load_edistilasyon()
    aya = load_hf_aya_tr(limit=800)

    seen: set[str] = set()
    def dedup(items: list[dict]) -> list[dict]:
        res = []
        for it in items:
            k = conv_key(it["messages"])
            if k in seen:
                continue
            seen.add(k)
            res.append(it)
        return res

    kaos = dedup(kaos)
    v1_d = dedup(v1_d)
    edist = dedup(edist)
    aya = dedup(aya)

    def split_pool(items: list[dict], n_val: int) -> tuple[list[dict], list[dict]]:
        arr = list(items)
        rng.shuffle(arr)
        nv = min(n_val, max(0, len(arr) // 10))
        return arr[nv:], arr[:nv]

    kaos_tr, kaos_va = split_pool(kaos, 100)
    v1_tr, v1_va = split_pool(v1_d, 100)
    ed_tr, ed_va = split_pool(edist, 5)
    aya_tr, aya_va = split_pool(aya, 40)

    # Aşama 1: Geniş temiz sohbet + Panda çekirdek (kaos 2x ağırlıklı)
    stage1_train = (kaos_tr * 2) + v1_tr + aya_tr + ed_tr
    stage1_val = kaos_va + v1_va + aya_va + ed_va
    rng.shuffle(stage1_train)
    rng.shuffle(stage1_val)

    # Aşama 2: Saf Komik Panda Kaosu cilalama (kaos 2x + rastgele 450 v1 günlük sohbet)
    v1_sample = list(v1_tr)
    rng.shuffle(v1_sample)
    stage2_train = (kaos_tr * 2) + v1_sample[:450]
    stage2_val = kaos_va
    rng.shuffle(stage2_train)

    write_jsonl(out_dir / "sft_train.jsonl", stage1_train)
    write_jsonl(out_dir / "sft_val.jsonl", stage1_val)
    write_jsonl(out_dir / "sft_polish_train.jsonl", stage2_train)
    write_jsonl(out_dir / "sft_polish_val.jsonl", stage2_val)

    meta = {
        "unique": {"panda_kaos": len(kaos), "panda_v1_d": len(v1_d), "aya_tr": len(aya), "edist_mit": len(edist)},
        "stage1_train": len(stage1_train),
        "stage1_val": len(stage1_val),
        "stage2_train": len(stage2_train),
        "stage2_val": len(stage2_val),
    }
    (out_dir / "sft_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("TEMİZ SFT DERLENDİ:", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
