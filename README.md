# zihni-sihir

## English summary

**What this is.** An independent research project testing a literature-based model of how intelligence emerges in nature (`proje_paketi/belgeler/zeka_modeli.md`, in Turkish) with artificial-life simulations written in JAX. The current experiment ("1b-memory") asks under which environmental conditions an internal memory state gives an evolutionary advantage. It compares evolved neural controllers with and without memory along an environmental-noise axis (λ), using a fitness-difference measure (ΔF), invasion fitness and competition series.

**How it is run.**
- Predictions and reading rules are written before data and time-stamped.
- Diagnostic runs stay blinded until their analysis rules are locked.
- Primary-data code is red-teamed and independently reviewed.
- A dependency network (`proje_paketi/belgeler/dayanak_agi.md`) tracks every assumption, open issue and accepted limitation.
- Code versions are identified by SHA-256 in `proje_paketi/KOD_LISTESI.md`.
- Runs record GPU type, library versions and XLA settings.

**Where to start.**

| Path | Content |
|---|---|
| `proje_paketi/02_GUNCEL_DURUM.md` | Current status and next step |
| `proje_paketi/katalog_ortak.md`, `proje_paketi/katalog_1b.md` | Catalogues of all documents and code |
| `proje_paketi/belgeler/gunluk/` | Design log, one section per file (§24.40 onward; earlier sections in `o6_deney_tasarimi.md` and `proje_paketi/belgeler/o6_deney_tasarimi_2.md`) |
| `proje_paketi/kod/ortam_E/` | Simulation engine (`o6_jax_e.py`), analyses, diagnostics and tests |

**Language.** Documents are in Turkish; code identifiers are mostly Turkish.

**Not included.** Raw results are not in the repository.

**Safety.** The project's long-term aim is a roadmap toward machine implementation. Risk notes are kept in `proje_paketi/belgeler/risk_notlari.md`, and an independent safety audit is required before any application. The current work is limited to small simulated agents.

**License.** Code (`*.py`, `*.ipynb`, `*.sh`): MIT, see `LICENSE`. Documents (`*.md`): Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.

---

## Türkçe

Zekânın doğada ortaya çıkışını en basit kurallarına indirgeyen bir model (`proje_paketi/belgeler/zeka_modeli.md`) ve bu modelin yapay yaşam simülasyonlarıyla, önceden kaydedilmiş deneylerle sınanması.

Ad bir ironi: zihin sihir gibi görünür, ama doğada sihir yoktur; yalnızca bilimin henüz yanıtlayamadığı sorular vardır.

## Düzen

Belgelerin yolları Claude projesindeki proje bilgisiyle birebir aynıdır (kod yalnızca bu depodadır); kataloglardaki ve günlükteki göndermeler burada da geçerlidir.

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
