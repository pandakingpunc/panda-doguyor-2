# Panda Doğuyor 2 — X (Twitter) Tanıtım Paylaşımı

## Eklenecek Görseller (sırayla 2 görsel)
1. **Kapak görseli:** `docs/tanitim-x.jpg` (ince belli çaylı & bambulu Panda Doğuyor 2 tanıtım görseli)
2. **Canlı ekran görüntüsü:** `docs/ekran-goruntusu.png` (tarayıcıda canlı çalışan 3B WebGL2 beyin + Top-5 token olasılıkları + sohbet)

---

## Ana Tweet (kopyala-yapıştır tek parça)

Dünyanın en aptal ama en sevimli 4-bit Türkçe sohbet botu çıktı: Panda Doğuyor 2! 🐼

İnternet yok, sunucu yok, hazır kütüphane yok. Tek bir 10,8 MB index.html dosyasının içinde sıfırdan eğitilmiş 13M parametreli Türkçe Transformer + ham WebGL2 3B beyin doğrudan tarayıcında çalışıyor.

- RTX 4060'ta sıfırdan 203M token Türkçe pretrain + komik Panda Chat SFT (~40 dk)
- 8 katman RoPE/GQA/SwiGLU + 4.096 Türkçe BPE (512 token hafıza)
- 4-bit (Q4_0) saf JS çıkarım motoru: tarayıcıda 3B beyinle canlı ~56 tok/sn
- Konuşurken nöron aktivasyonlarını, dikkat yaylarını ve sonraki token olasılıklarını canlı izle

Ciddi iş yapmaz ama muhabbeti bol: "Bugün dolar kaç TL?" diyorsun, "İnternetim yok ki kral, tahmin etsem ekonomi çöker" diyor.

Hemen tarayıcıda dene (tamamen MIT):
https://pandakingpunc.github.io/panda-doguyor-2/

Kod & ağırlıklar:
https://github.com/pandakingpunc/panda-doguyor-2
