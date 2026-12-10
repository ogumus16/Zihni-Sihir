# zihni-sihir

Zekânın doğada ortaya çıkışını en basit kurallarına indirgeyen bir model (`proje_paketi/belgeler/zeka_modeli.md`) ve bu modelin yapay yaşam simülasyonlarıyla, önceden kaydedilmiş deneylerle sınanması.

Ad bir ironi: zihin sihir gibi görünür, ama doğada sihir yoktur; yalnızca bilimin henüz yanıtlayamadığı sorular vardır.

## Düzen

Yollar Claude projesindeki proje bilgisiyle birebir aynıdır; kataloglardaki ve günlükteki göndermeler burada da geçerlidir.

| Yol | İçerik |
|---|---|
| `proje_paketi/02_GUNCEL_DURUM.md` | Güncel durum ve sıradaki adım |
| `proje_paketi/katalog_ortak.md`, `katalog_1b.md` | Belge ve kod katalogları |
| `proje_paketi/KOD_LISTESI.md` | Kod sürümleri ve SHA-256 özetleri |
| `proje_paketi/belgeler/` | Model, dayanak ağı, günlük (`gunluk/24_NN.md`), dayanak notları (`notlar/`), risk notları |
| `proje_paketi/kod/ortam_E/` | 1b motoru (o6_jax_e.py), aşama C, tanılar ve sınamaları |
| `proje_paketi/kod/kademe1/` | Kademe 1 kodları (kilitli) |
| `proje_paketi/gemini/` | Bağımsız inceleme paketleri ve yanıtları |
| `o6_deney_tasarimi.md` | Günlük cilt 1 (§1–§24.38; değiştirilmez) |

Ham sonuçlar depoda yoktur (`.gitignore`); diskte ve Drive'da durur.

## Kurallar

- Kod özetlerinin kaydı `KOD_LISTESI.md`'dir; git geçmişi buna ek bir izdir, onun yerine geçmez.
- Kilitli dosyalar (Kademe 1, cilt 1, o6_deney_tasarimi_2.md, dayanak_agi_notlar.md) değiştirilmez.
- Proje kuralları `proje_paketi/01_PROJE_TALIMATLARI.md`'dedir (talimatların yedeği).
