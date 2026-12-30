# Panda Doğuyor 2

**Dünyanın en aptal ama en sevimli 4-bit Türkçe sohbet botu — tamamen tarayıcında, çevrimdışı, tek dosya `index.html`.**

[Panda doğuyor](https://github.com/pandakingpunc/panda-doguyor) (1,82M karakter modeli), [Panda Çiziyor](https://github.com/pandakingpunc/panda-ciziyor) (görsel), [Panda Çekiyor](https://github.com/pandakingpunc/panda-cekiyor) (video) ve [Panda Çalıyor](https://github.com/pandakingpunc/panda-caliyor)'un (müzik) yeni nesil sohbet kardeşi.

👉 **Dene:** https://pandakingpunc.github.io/panda-doguyor-2/ (ya da `index.html`'i indirip çift tıkla, internet gerekmez)

`index.html`'i indirip çift tıkla (ya da GitHub Pages'ten aç): internet yok, sunucu yok, hazır yapay zekâ kütüphanesi yok, Three.js yok. **12,98 milyon parametreli** sıfırdan eğitilmiş Türkçe sohbet Transformer'ı, **4-bit (Q4_0) sıkıştırılmış ağırlıkları** ve **ham WebGL2 3B beyni** doğrudan senin işlemcinde çalışır.

![Panda Doğuyor 2 tarayıcı ekran görüntüsü: 3B WebGL2 beyin, canlı Top-5 token olasılıkları ve çok turlu sohbet](docs/ekran-goruntusu.png)

## Panda Doğuyor 1'den ne farkı var?

| Özellik | Panda Doğuyor 1 | Panda Doğuyor 2 |
| --- | --- | --- |
| **Parametre** | 1,82M | **12,98M** (~7,1×) |
| **Mimari** | GPT-2 tarzı (4 katman, `D=192`, mutlak pos) | **8 katman, `D=384`, RoPE, RMSNorm, GQA (6Q/2KV), SwiGLU (`FF=896`)** |
| **Sözlük (Tokenizer)** | 83 karakter (harf harf) | **4.096 token ByteLevel Türkçe BPE** (`3,35` kar/tok) |
| **Bağlam hafızası** | 128 karakter (~18 kelime) | **512 token (~1.714 karakter, ~13,4× uzun)** |
| **Eğitim biçimi** | Tek aşama WebGL2 (1 MB korpus + kural üreteci) | **3 aşamalı RTX 4060 CUDA (`bf16`): 203M token FineWeb-2 Pretrain → Mid-train soğutma → Assistant-Only Chat SFT** |
| **Ağırlık sıkıştırma** | Float16 (`7,28 MB`) | **Q4_0 grup-32 lineer + Q8_0 satır-başı embedding (`8,02 MB`)** |
| **Tarayıcı hızı (saf JS)** | ~45 harf/sn | **~96 token/sn** (`~10,4 ms/tok`, ~320 kar/sn) |
| **Tek dosya `index.html`** | `6,30 MB` | **`10,86 MB`** |

## Örnek canlı çıktılar (gerçek modelden, `temp=0,55`)

- **Sen:** `Sen kimsin?`  
  **Panda 2:** `Ben Panda Doğuyor 2! 13 milyon parametreli, 4-bit sıkıştırılmış, tarayıcı sekmende tamamen çevrimdışı çalışan minik bir Türkçe sohbet modeliyim.`
- **Sen:** `Çok aptalsın ya hiçbir şey bilmiyorsun`  
  **Panda 2:** `Benim 13 milyon parametrem var, yarısı bambu hayali kuruyor, kalan yarısıyla sana cevap yetiştiriyorum. İdare et artık!`
- **Sen:** `GPT-5 ile yarışır mısın?`  
  **Panda 2:** `GPT-5 ile yarışmam ama çay içme ve kendiyle dalga geçme olimpiyatı açılırsa altın madalyayı kimseye bırakmam.`
- **Sen:** `Bugün dolar kaç TL?`  
  **Panda 2:** `İnternetim yok ki aga, canlı kur ekranım karanlık. Güncel fiyat için tarayıcıdan yeni sekme açıp bakman en sağlıklısı.`
- **Sen:** `Türkiye'nin başkenti neresi?`  
  **Panda 2:** `Ankara! İstanbul çok kalabalık olduğu için bazen karıştırılır ama resmi başkent kesinlikle Ankara'dır.`
- **Sen:** `Bana bir bilmece sor` → `Kapağını açarsın dünyayı gezersin, kapatırsın rafta bekler. Nedir?`  
  **Sen:** `Bilemedim, cevabı ne?` → `Kitap! İnternetsiz en iyi bilgi kaynağı, bana da biraz benziyor.`

> **Dürüst uyarı:** Bu sadece 13 milyon parametreli eğlencelik bir tarayıcı modelidir; ciddi işlerde kullanma, bazen `2+2`'ye espriyle karışık saçma sayı da verebilir!

## Sonuçlar ve Doğrulama

- **Pretrain + Mid-train:** RTX 4060 (8 GB, `bf16` + SDPA FlashAttention), `6.200` adım (`bs=32 × accum=2 × T=512 = 32.768` tok/adım), toplam **`203,2M` token** (`HuggingFaceFW/fineweb-2`, `tur_Latn`, ODC-By 1.0 + son %15'te `909K` token sohbet/hikâye soğutması), **`37,87 dakika`** (`~91k tok/sn`). Sabit doğrulama kaybı `8,39` → **`3,0761`** (`PPL 21,67`).
- **Chat SFT:** Yalnızca `<|assistant|>...<|end|>` tokenlarında kayıp hesaplanan, her sohbetin `pos=0`'dan başladığı (çapraz dikkat kirliliği olmayan) dinamik padding ince ayarı: **1.560** özgün komik Panda sohbeti + ilk Panda Doğuyor el yazması diyalogları + çok-varyasyonlu temel bilgi/bilmece/ret sohbetleri + temiz `CohereForAI/aya_dataset` (`tur`, Apache-2.0). Son model `sft_rich` + düşük-LR `sft_polish` 50/50 model soup (`val_loss = 2,7765`).
- **PyTorch ↔ Saf JS Eşliği (`node dev/parity.mjs`):**
  - ByteLevel BPE tokenizer: **`3/3` (%100 birebir)**
  - Q4_0 / Q8_0 ileri geçiş logit farkı: en çok **`5,41 × 10⁻⁶`**, ortalama **`1,29 × 10⁻⁶`**
  - Greedy 16-token üretimi: **%100 birebir**
  - FP32 vs Q4/Q8 son-token kosinüs benzerliği: **`0,9764`**
  - Saf JS CPU hızı (Node, sıfır kütüphane): **`10,4 ms/token` (`96,4 tok/sn`)**

## Yeniden Üretmek (Windows / RTX 4060)

Python 3.12 + CUDA PyTorch ve Node 18+ yeter (`npm install` yok).

```powershell
# 1) Türkçe BPE tokenizer (V=4096) + FineWeb-2 (tur_Latn) pretrain tokenları
python prepare_pretrain.py --train-tokens 260000000 --val-tokens 2500000

# 2) Pretrain + son %15 soğutma (~38 dk, RTX 4060)
python train_pretrain.py --steps 6200 --bs 32 --grad-accum 2 --midtrain-bin data/midtrain_extra.bin

# 3) Komik Panda Chat SFT (~2,5 dk, RTX 4060)
python generate_rich_sft.py
python train_sft.py --base-ckpt runs/pretrain/best.pt --train-jsonl data/sft_rich_train.jsonl --val-jsonl data/sft_rich_val.jsonl --out runs/sft_rich --epochs 4 --bs 32 --lr 2.5e-4

# 4) Q4/Q8 ihracı, PyTorch-JS eşlik testi ve tek index.html derlemesi
python export.py model/panda-doguyor-2.pt
node dev/parity.mjs
node build.mjs
```

Komut satırından sohbet için:

```powershell
python chat.py model/panda-doguyor-2.pt
```

## Dosyalar

| Dosya | Ne yapar |
| --- | --- |
| `model.py` | 12,98M parametreli modern Transformer (RoPE, RMSNorm, GQA, SwiGLU, KV-cache) |
| `prepare_pretrain.py` | FineWeb-2 `tur_Latn` temizleyici + 4.096 ByteLevel Türkçe BPE + `uint16` paketleyici |
| `generate_rich_sft.py`, `prepare_sft.py` | Çok kaynaklı komik Panda Chat SFT veri derleyicileri |
| `train_pretrain.py` | RTX 4060 `bf16` Pretrain + son %15 Mid-train soğutma betiği |
| `train_sft.py` | `pos=0` dinamik padding, assistant-only loss Chat SFT betiği |
| `eval_chat.py`, `chat.py` | 24 tek-turlu + 3 çok-turlu değerlendirme ve terminal sohbet aracı |
| `export.py` | Q4_0 grup-32 + Q8_0 satır-başı ağırlık ve web tokenizer ihracı |
| `web/engine.js` | Sıfır kütüphaneli saf JS ByteLevel BPE + Q4/Q8 Transformer motoru |
| `web/brain3d.js` | Ham WebGL2 3B Beyin (8 katman, gerçek Q4 sinapslar, canlı dikkat yayları) |
| `web/app.js`, `web/style.css`, `web/template.html` | Çok turlu sohbet arayüzü, canlı Top-5 token olasılık barları, sıcaklık ayarı |
| `build.mjs` | Tüm motor, 3B beyin ve Q4 ağırlıkları tek `index.html` dosyasına gömer |
| `dev/parity.mjs` | PyTorch ↔ JS tokenizer, Q4 logit, greedy çıktı ve hız eşlik testi |

## Lisans

**MIT License** ([`LICENSE`](LICENSE)). Kod, eğitilmiş ağırlıklar ve `index.html` içindeki gömülü model dahil tamamı MIT lisanslıdır. Pretraining verisi `HuggingFaceFW/fineweb-2` (`tur_Latn`, ODC-By 1.0) ve yardımcı SFT parçaları `CohereForAI/aya_dataset` (Apache-2.0) ile ilk Panda Doğuyor el yazması diyaloglarıdır. Telif: **Mustafa Karatüm (2026)**.
